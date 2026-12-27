#!/usr/bin/env python3
"""``pmf_from_cpp`` baseline (refactor phase 1, §4.11 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

Model: the two-deme model of ``tests/pytest/_cpp_two_deme.py``
(parameterized C++ file), ``--size`` lineages: 44 gives 1,035 vertices,
199 gives 20,100, 345 gives 60,031.

  cpp_latency.py --size N [--discrete] [--calls 5] [--out FILE] [--tag T]

One process = one measurement (the JIT keeps no library between processes,
so every process compiles cold): ``compile_s`` (``Graph.pmf_from_cpp``,
which writes the wrapper, compiles phasic's JIT sources and the model, and
loads the library), ``first_call_s`` (the first forward through JAX, which
traces the callback), and ``calls_s`` (``--calls`` further forwards; their
median is the steady per-call time). Every forward rebuilds the graph in
C++ (``build_model``) and evaluates the read-out at fixed points:
continuous ``pdf`` at TIMES, discrete ``dph_pmf`` at JUMPS. The
continuous cost grows with the largest rate times t (uniformization,
granularity 2 * max rate), so TIMES are short. Run repetitions as separate
processes under scripts/gate/runcap.py (protocol §4.9).
"""
import argparse
import json
import os
import socket
import statistics
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench  # noqa: E402

THETA = {False: [0.7, 1.3], True: [0.6, 0.8]}
TIMES = [0.001, 0.01]
JUMPS = [1, 10, 100]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--discrete", action="store_true")
    p.add_argument("--calls", type=int, default=5)
    p.add_argument("--out")
    p.add_argument("--tag", default="")
    a = p.parse_args(argv)

    sys.path.insert(0, os.path.join(bench.REPO, "tests", "pytest"))
    import _cpp_two_deme as T
    import jax.numpy as jnp
    import numpy as np
    import phasic
    from phasic import Graph

    d = tempfile.mkdtemp(prefix="cpplat_")
    path = os.path.join(d, f"two_deme_{a.size}_{int(a.discrete)}.cpp")
    with open(path, "w") as f:
        f.write(T.cpp_source(a.size, a.discrete, constant=False))

    t = time.perf_counter()
    model = Graph.pmf_from_cpp(path, discrete=a.discrete)
    compile_s = time.perf_counter() - t

    theta = jnp.asarray(THETA[a.discrete], dtype=jnp.float64)
    x = jnp.asarray(JUMPS, dtype=jnp.int64) if a.discrete else jnp.asarray(TIMES, dtype=jnp.float64)
    t = time.perf_counter()
    v = np.asarray(model(theta, x))
    first_s = time.perf_counter() - t
    calls = []
    for _ in range(a.calls):
        t = time.perf_counter()
        w = np.asarray(model(theta, x))
        calls.append(time.perf_counter() - t)
    if not np.array_equal(v, w):
        raise SystemExit("forward not reproducible within the process")

    rec = {"model": "cpp_two_deme", "size": a.size, "vertices": T.n_vertices(a.size),
           "discrete": a.discrete, "points": JUMPS if a.discrete else TIMES,
           "theta": THETA[a.discrete], "compile_s": compile_s, "first_call_s": first_s,
           "calls_s": calls, "median_s": statistics.median(calls),
           "value": [float(z).hex() for z in v],
           "peak_rss_mb": round(bench._peak_rss_mb(), 1), "tag": a.tag,
           "tree": bench.REPO, "commit": bench._commit(bench.REPO),
           "phasic_file": phasic.__file__, "node": socket.gethostname(),
           "cpu": bench._cpu_model(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
           "cpus": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
           "time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    line = json.dumps(rec)
    if a.out:
        with open(a.out, "a") as f:
            f.write(line + "\n")
    print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
