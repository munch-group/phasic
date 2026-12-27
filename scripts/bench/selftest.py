#!/usr/bin/env python3
"""Self-test of bench.py + compare.py (refactor phase 1, §4.9).

usage: selftest.py TREE OUTDIR

Runs `bench.py pair` with TREE on both sides on a small coalescent model:
once as A/A (compare.py must NOT flag it at a 50% threshold, a sanity
bound only) and once with side B slowed by BENCH_SLEEP_S inside its timed
section (compare.py must flag it at 5%). Run as a job, not in a session.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    tree, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    os.makedirs(out, exist_ok=True)
    bench = [sys.executable, os.path.join(HERE, "bench.py"), "pair", "--a", tree,
             "--b", tree, "--model", "coal", "--size", "12", "--n", "2",
             "--reps", "3", "--mb", "4000", "--timeout", "600"]
    cmp_ = [sys.executable, os.path.join(HERE, "compare.py")]
    fails = 0
    aa = os.path.join(out, "selftest_aa.jsonl")
    slow = os.path.join(out, "selftest_slow.jsonl")
    for f in (aa, slow):
        if os.path.exists(f):
            os.remove(f)
    if subprocess.run(bench + ["--out", aa, "--tag", "aa"]).returncode:
        print("FAIL: A/A pair did not run"); return 1
    if subprocess.run(bench + ["--out", slow, "--tag", "slow", "--sleep-b", "0.2"]).returncode:
        print("FAIL: slowed pair did not run"); return 1
    r = subprocess.run(cmp_ + [aa, "--threshold", "0.5"])
    if r.returncode != 0:
        print("FAIL: A/A flagged at 50%"); fails += 1
    r = subprocess.run(cmp_ + [slow])
    if r.returncode != 1:
        print("FAIL: slowed side not flagged"); fails += 1
    print("SELFTEST", "PASS" if not fails else f"FAIL ({fails})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
