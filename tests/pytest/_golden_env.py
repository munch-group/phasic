"""Launcher for golden-fixture generators and their test subprocesses
(refactor phase 1, §4.0 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

Every generator and every fixture-comparison subprocess calls ``launch()``
FIRST, before anything imports phasic or jax. It:

1. removes every environment variable of the plan's fact 8 that changes a
   value or a route, except those the cell sets on purpose (``keep``);
2. points ``PHASIC_CACHE_DIR`` and ``JAX_COMPILATION_CACHE_DIR`` at fresh
   directories, sets ``OMP_NUM_THREADS`` and ``JAX_PLATFORMS=cpu``;
3. sets ``XLA_FLAGS`` to ``CANONICAL_XLA_FLAGS`` (no intra-op cap flag
   exists in the installed jaxlib that was found; none is guessed, since an
   unknown flag aborts XLA);
4. pins the process to one CPU where the OS allows it
   (``os.sched_setaffinity``; Linux only). Measured in Batch 0 (job
   13006266): XLA's ``llvm-worker`` threads drop from 3 to 1 under the pin,
   while ``--xla_cpu_multi_thread_eigen=false`` alone changes nothing.
   The pin is kept for the whole process;
5. installs ``CompilationConfig(parallel_compile=False)`` as phasic's
   default (so activation does not append
   ``--xla_cpu_multi_thread_eigen=true``) and calls
   ``phasic._ensure_jax_active()``. The plan wanted phasic's own activation
   path to run (not its ``sys.modules`` short cut), but ``import phasic``
   already imports jax (OI-164), so the short cut always runs and
   ``CompilationConfig.apply()`` is not called: the flags set here are the
   effective ones (measured: XLA_FLAGS after activation equals
   CANONICAL_XLA_FLAGS). The config is still installed so a later fix of
   OI-164 cannot append ``--xla_cpu_multi_thread_eigen=true``; the recorded
   flags would then change and the fixture test says so.

It returns a record of the resulting ``XLA_FLAGS`` and device count (the
compared, host-independent part) and thread counts (provenance only).

``is_reference_host()`` classifies the host: the reference is a cluster
gen5 node, recognised by ``SLURM_CLUSTER_NAME`` (set in jobs, Batch 0
job 13006266) AND the CPU model. The classifier is separate from the
compared reference fields.

MPFR: ``PHASIC_FORCE_MPFR`` cannot be set in the shell (OI-163: ``1``
makes ``import phasic`` raise, any other value is removed at import), so
a cell that forces MPFR passes ``force_mpfr=True``, which calls
``phasic.configure(high_precision_mode='always')`` after import.
"""
from __future__ import annotations

import os
import platform
import re
import socket
import sys
import tempfile
import time

REFERENCE_HOST = {"cluster": "genomedk",
                  "cpu": "AMD EPYC 9654 96-Core Processor"}

# fact 8: environment variables read in src/ that change a value or a route
ROUTE_VARS = (
    "PHASIC_DYN_ORDERING", "PHASIC_HIERAR_ELIMINATION",
    "PHASIC_MAX_PARALLEL_SCCS", "PHASIC_FORCE_MPFR",
    "PHASIC_CONDITION_THRESHOLD", "PHASIC_MPFR_BITS",
    "PHASIC_USE_MPFR_LEGACY", "PHASIC_SOJOURN_FORWARD",
    "PHASIC_REWARD_COMPUTE_CACHE", "PHASIC_CACHE_DIR",
    "PHASIC_MIN_SCC_SIZE_TO_CACHE", "PHASIC_PCG_DISABLE_MMAP",
    "PHASIC_DISABLE_CACHE", "PHASIC_DISABLE_GRAPH_CACHE",
    "PHASIC_COMPILATION_CACHE_DIR", "PHASIC_MODEL_MEMORY_CACHE_SIZE",
    "PHASIC_SOURCE_DIR", "XLA_FLAGS", "PTDALG_CPUS",
    "JAX_COMPILATION_CACHE_DIR", "JAX_PLATFORMS", "OMP_NUM_THREADS",
)
# SLURM_CPUS_PER_TASK / SLURM_CPUS_ON_NODE also feed thread detection; they
# are left and recorded (§4.0), and OMP_NUM_THREADS is set explicitly so
# detection does not run.

CANONICAL_XLA_FLAGS = ("--xla_force_host_platform_device_count=1 "
                       "--xla_cpu_multi_thread_eigen=false")

_launched = None


def cluster_name() -> str | None:
    return os.environ.get("SLURM_CLUSTER_NAME") or None


def cpu_model() -> str | None:
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    if sys.platform == "darwin":
        import subprocess
        try:
            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                                  capture_output=True, text=True).stdout.strip() or None
        except OSError:
            return None
    return platform.processor() or None


def is_reference_host(cluster: str | None = None, cpu: str | None = None) -> bool:
    """True on the reference host: cluster name AND CPU model equal the
    recorded ones. Arguments override the detected values (unit tests)."""
    cluster = cluster_name() if cluster is None else cluster
    cpu = cpu_model() if cpu is None else cpu
    return cluster == REFERENCE_HOST["cluster"] and cpu == REFERENCE_HOST["cpu"]


def thread_counts() -> dict[str, int]:
    """Threads of this process by name (Linux /proc; {} elsewhere)."""
    out: dict[str, int] = {}
    base = "/proc/self/task"
    if not os.path.isdir(base):
        return out
    for tid in os.listdir(base):
        try:
            with open(f"{base}/{tid}/comm") as f:
                name = re.sub(r"[0-9]+$", "", f.read().strip()) or "?"
        except OSError:
            continue
        out[name] = out.get(name, 0) + 1
    return out


def launch(omp_threads: int, keep: dict[str, str] | None = None,
           pin: bool = True, force_mpfr: bool = False) -> dict:
    """Fix the environment, then import and activate phasic and jax.

    keep: route variables the cell sets on purpose, name -> value
    (e.g. {"PHASIC_HIERAR_ELIMINATION": "1"}); PHASIC_FORCE_MPFR is
    refused here (OI-163), use force_mpfr=True.
    """
    global _launched
    if _launched is not None:
        raise RuntimeError("_golden_env.launch() called twice in one process")
    loaded = sorted(m for m in ("phasic", "jax", "jaxlib") if m in sys.modules)
    if loaded:
        raise RuntimeError(f"_golden_env.launch() must run before importing {loaded}")
    keep = dict(keep or {})
    if "PHASIC_FORCE_MPFR" in keep:
        raise ValueError("PHASIC_FORCE_MPFR cannot be set at launch (OI-163); "
                         "pass force_mpfr=True")
    unknown = sorted(set(keep) - set(ROUTE_VARS))
    if unknown:
        raise ValueError(f"keep names variables outside fact 8: {unknown}")
    for v in ROUTE_VARS:
        os.environ.pop(v, None)
    # review findings F3, F11: nothing that changes a compile or a JAX
    # behaviour is inherited. CPPIMPORT_* (e.g. a release mode that skips
    # cppimport's checksum, so a stale fixture module would load) and every
    # JAX_* variable (JAX_DISABLE_JIT, JAX_TRACEBACK_FILTERING, which changes
    # the messages the refusal records parse, ...) are cleared; the JAX
    # variables the launcher needs are set below.
    for v in [k for k in os.environ if k.startswith(("CPPIMPORT_", "JAX_"))]:
        os.environ.pop(v, None)
    os.environ.update(keep)
    fresh = tempfile.mkdtemp(prefix="phasic_golden_")
    os.environ["PHASIC_CACHE_DIR"] = os.path.join(fresh, "phasic_cache")
    jax_cache = os.path.join(fresh, "jax_cache")
    os.environ["JAX_COMPILATION_CACHE_DIR"] = jax_cache
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OMP_NUM_THREADS"] = str(int(omp_threads))
    os.environ["XLA_FLAGS"] = CANONICAL_XLA_FLAGS
    pinned = None
    if pin and hasattr(os, "sched_setaffinity"):
        cpu = min(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cpu})
        pinned = cpu

    from phasic.jax_config import CompilationConfig, set_default_config
    set_default_config(CompilationConfig(cache_dir=jax_cache, parallel_compile=False))
    import phasic
    phasic._ensure_jax_active()
    if force_mpfr:
        phasic.configure(high_precision_mode="always")
    import jax
    jax.numpy.zeros(1).block_until_ready()  # create the backend (sizes XLA's pool)

    _launched = {
        "xla_flags": os.environ.get("XLA_FLAGS"),
        "device_count": jax.device_count(),
        "omp_num_threads": os.environ["OMP_NUM_THREADS"],
        "kept": keep,
        "force_mpfr": force_mpfr,
        "provenance": {
            "host": socket.gethostname(), "cluster": cluster_name(),
            "cpu": cpu_model(), "reference_host": is_reference_host(),
            "pinned_cpu": pinned, "threads": thread_counts(),
            "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_CPUS")},
            "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    }
    return _launched


def launched() -> dict | None:
    return _launched
