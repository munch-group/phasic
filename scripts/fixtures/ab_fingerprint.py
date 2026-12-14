#!/usr/bin/env python3
"""Environment fingerprint of the installed phasic (refactor phase 1, §4.0
and §4.12 of plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

usage: PY ab_fingerprint.py                 -> JSON on stdout
       PY ab_fingerprint.py --compare A B   -> exit 1 if A and B differ in an
                                               environment field

Fields: OS, libc, CPU model and architecture, Python, numpy, jax, jaxlib,
the C/C++ compilers on PATH and their versions (the JIT uses them), and the
build options of the installed extension that are environment, not code
(MPFR found, OpenMP found, XLA FFI compiled), read from the installed
package where it exposes them, and a SHA-256 of the installed distribution
list (name==version, sorted).

--compare checks the environment fields only. build_options depend on the
ref as well (CMake linkage, symbol names), so a refactor may change them;
they are printed when they differ but do not fail. The commit of each ref is
recorded by the workflow (commit_a.txt, commit_b.txt); the build flags are
the workflow's (CFLAGS/CXXFLAGS -g, install.strip=false) and equal for both.
"""
import json
import os
import platform
import subprocess
import sys

SKIP = {"commit", "flags", "phasic_file"}
REPORT_ONLY = {"build_options"}


def _run(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        lines = (r.stdout or r.stderr or "").strip().splitlines()
        return lines[0] if lines else None
    except (OSError, subprocess.SubprocessError):
        return None


def _run_all(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return r.stdout.splitlines()
    except (OSError, subprocess.SubprocessError):
        return []


def _cpu():
    if sys.platform.startswith("linux"):
        try:
            for line in open("/proc/cpuinfo"):
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    return _run(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()


def fingerprint():
    import numpy
    fp = {"os": platform.platform(), "libc": " ".join(platform.libc_ver()),
          "machine": platform.machine(), "cpu": _cpu(),
          "python": platform.python_version(), "numpy": numpy.__version__}
    try:
        import jax
        import jaxlib
        fp["jax"], fp["jaxlib"] = jax.__version__, jaxlib.__version__
    except Exception as e:  # noqa: BLE001
        fp["jax"] = f"unavailable: {e}"
    for name in ("cc", "c++", "g++", "clang"):
        fp[f"compiler_{name}"] = _run([name, "--version"])
    import hashlib
    from importlib import metadata
    dists = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions()
                   if d.metadata["Name"] and d.metadata["Name"].lower() != "phasic")
    fp["packages_sha256"] = hashlib.sha256("\n".join(dists).encode()).hexdigest()
    fp["packages_count"] = len(dists)
    import phasic
    fp["phasic_file"] = phasic.__file__
    opts = {}
    try:
        av = phasic.get_available_options()
        opts["mpfr"] = bool(av.get("mpfr"))
    except Exception as e:  # noqa: BLE001
        opts["mpfr"] = f"unknown: {e}"
    try:
        from phasic import phasic_pybind as pb
        opts["xla_ffi"] = hasattr(getattr(pb, "parameterized", None), "get_compute_pmf_ffi_capsule")
        so = pb.__file__
        deps = _run_all(["ldd", so]) if sys.platform.startswith("linux") else _run_all(["otool", "-L", so])
        opts["openmp"] = sorted({w for line in deps for w in ("libgomp", "libomp", "libiomp5") if w in line})
    except Exception as e:  # noqa: BLE001
        opts["pybind"] = f"import failed: {e}"
    fp["build_options"] = opts
    return fp


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "--compare":
        a, b = json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
        diff = sorted(k for k in set(a) | set(b) if k not in SKIP | REPORT_ONLY and a.get(k) != b.get(k))
        for k in sorted(REPORT_ONLY):
            if a.get(k) != b.get(k):
                print(f"note (ref-dependent, not compared): {k}: {a.get(k)!r} vs {b.get(k)!r}")
        for k in diff:
            print(f"fingerprint differs: {k}: {a.get(k)!r} vs {b.get(k)!r}")
        print("fingerprints", "equal (environment fields)" if not diff else "DIFFER")
        return 1 if diff else 0
    json.dump(fingerprint(), sys.stdout, indent=1, sort_keys=True)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
