#!/usr/bin/env python3
"""Run the sanitizer positive control (refactor phase 1, §4.12, OI-180).

  positive_control.py --omp N --job asan|tsan LIBRARY

Calls the golden launcher first, as run_pytest.py does (same OpenMP thread
count, XLA flags and CPU pin), imports phasic (so the extension and its
OpenMP runtime are loaded as in the tests), then loads LIBRARY (built from
positive_control.c with the job's flags) and calls the control functions.
The reports go wherever the job's *SAN_OPTIONS log_path points.
"""
import argparse
import ctypes
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--omp", type=int, required=True)
    p.add_argument("--job", choices=("asan", "tsan"), required=True)
    p.add_argument("library")
    a = p.parse_args()
    sys.path.insert(0, os.path.join(REPO, "tests", "pytest"))
    import _golden_env
    _golden_env.launch(omp_threads=a.omp, pin=True)
    import phasic  # noqa: F401  (the extension and its runtimes, as in the tests)
    lib = ctypes.CDLL(os.path.abspath(a.library))
    if a.job == "tsan":
        print("race:", lib.phasic_sanctl_race(1000), flush=True)
    else:
        print("overflow:", lib.phasic_sanctl_overflow(1), flush=True)
        print("uaf:", lib.phasic_sanctl_uaf(), flush=True)
    from run_pytest import mapped_libs
    print("CONTROL_LIBS " + json.dumps(mapped_libs()), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
