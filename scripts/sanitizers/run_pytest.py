#!/usr/bin/env python3
"""Run pytest for a sanitizer job (refactor phase 1, §4.12).

  run_pytest.py --omp N [--no-pin] -- PYTEST_ARGS...

Calls the golden launcher (tests/pytest/_golden_env.py) FIRST, before
anything imports phasic or jax: route variables cleared, fresh caches,
OMP_NUM_THREADS=N, the canonical XLA_FLAGS, CompilationConfig with
parallel_compile=False, and the process pinned to one CPU (Linux), which
holds XLA to one llvm-worker thread (Batch 0 job 13006266). OpenMP still
runs N threads (on one CPU; ThreadSanitizer's detection is by
happens-before, not by timing). Prints the launch record (XLA flags, device
count, thread counts by name) on a line starting "SANITIZER_LAUNCH ", then
runs pytest in this process and exits with its code.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("usage: run_pytest.py --omp N [--no-pin] -- PYTEST_ARGS...")
    i = argv.index("--")
    p = argparse.ArgumentParser()
    p.add_argument("--omp", type=int, required=True)
    p.add_argument("--no-pin", action="store_true")
    a = p.parse_args(argv[:i])
    sys.path.insert(0, os.path.join(REPO, "tests", "pytest"))
    import _golden_env
    rec = _golden_env.launch(omp_threads=a.omp, pin=not a.no_pin)
    print("SANITIZER_LAUNCH " + json.dumps(rec, default=str), flush=True)
    import pytest
    rc = pytest.main(argv[i + 1:])
    rec2 = _golden_env.thread_counts()
    print("SANITIZER_THREADS_AT_END " + json.dumps(rec2), flush=True)
    return int(rc)


if __name__ == "__main__":
    sys.exit(main())
