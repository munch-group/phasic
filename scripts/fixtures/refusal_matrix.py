#!/usr/bin/env python3
"""The full refusal matrix (refactor phase 1, §4.3 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

usage: PY scripts/fixtures/refusal_matrix.py --compare [--groups G ...]
       PY scripts/fixtures/refusal_matrix.py --write

--compare reruns every group of tests/pytest/_golden_refusal.py (one process
per (site group, kind, mode), JIT groups included) and compares each cell's
outcomes exactly with tests/pytest/data/refusal_matrix.json (one record for
all platforms). Exit 1 on any change, listing it. A named step of every phase
gate from phase 2 on; run it as a cluster job (2 CPUs, ~8 GB, ~3 min).

--write regenerates the record (reference host only; a deliberate commit
naming the cause, each changed outcome listed for the user).
"""
import argparse
import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TESTS = os.path.join(REPO, "tests", "pytest")
sys.path.insert(0, TESTS)


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--compare", action="store_true")
    g.add_argument("--write", action="store_true")
    p.add_argument("--groups", nargs="*")
    a = p.parse_args()
    module = os.path.join(TESTS, "_golden_refusal.py")
    if a.write:
        return subprocess.call([sys.executable, "-E", "-s", module, "--out",
                                os.path.join(TESTS, "data", "refusal_matrix.json")], cwd=REPO)
    import _golden_common as gc
    try:
        rep = gc.check_fixture(module, os.path.join(TESTS, "data", "refusal_matrix.json"),
                               omp=2, perturb=0, groups=a.groups, platform_independent=True)
    except AssertionError as e:
        print(f"refusal matrix CHANGED:\n{e}")
        return 1
    print(f"refusal matrix unchanged ({rep['mode']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
