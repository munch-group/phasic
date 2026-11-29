#!/usr/bin/env python3
"""Seeding checks for the test suite (phase 0a, plan §2.4).

usage: list_sample_sites.py            # the checks below; exit 1 on a problem
       list_sample_sites.py --test-files   # test files that call a C sampler

Checks:
1. No unseeded numpy generator anywhere under tests/: a call to
   np.random.default_rng(), RandomState() or Generator(...) without an
   argument is a problem (global-RNG draws are covered by the seeding hooks).
2. The hand-kept list of sample sites on reward-transformed graphs,
   scripts/gate/reward_sample_sites.txt ("0b-dependent"), exists; its entries
   are printed.

--test-files lists every git-tracked tests/pytest test_*.py that calls one of
the six samplers that reseed C rand() (sample, sample_path,
sample_path_conditioned, sample_discrete, sample_multivariate,
sample_multivariate_discrete). Static matching cannot tell a graph's
.sample( from a prior's, so the list is a superset; it is the authoritative
subset for the seeding-switch gate.
"""
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLERS = re.compile(r"\.(sample|sample_path|sample_path_conditioned|sample_discrete|"
                      r"sample_multivariate|sample_multivariate_discrete)\(")
UNSEEDED = re.compile(r"(default_rng|RandomState|Generator)\(\s*\)")


def tracked(pathspec):
    out = subprocess.run(["git", "-C", ROOT, "ls-files", "--", pathspec],
                         capture_output=True, text=True, check=True).stdout
    return sorted(l for l in out.splitlines() if l)


def strip_comment(line):
    return line.split("#", 1)[0]


def main():
    if "--test-files" in sys.argv[1:]:
        for f in tracked(":(glob)tests/pytest/**/test_*.py"):
            with open(os.path.join(ROOT, f), errors="replace") as fh:
                if any(SAMPLERS.search(strip_comment(l)) for l in fh):
                    print(f)
        return
    problems = 0
    for f in tracked(":(glob)tests/**/*.py"):
        with open(os.path.join(ROOT, f), errors="replace") as fh:
            for i, line in enumerate(fh, 1):
                if UNSEEDED.search(strip_comment(line)):
                    print(f"unseeded generator: {f}:{i}: {line.strip()}")
                    problems += 1
    lst = os.path.join(ROOT, "scripts", "gate", "reward_sample_sites.txt")
    if not os.path.exists(lst):
        print("missing: scripts/gate/reward_sample_sites.txt")
        problems += 1
    else:
        with open(lst) as fh:
            entries = [l.strip() for l in fh if l.strip() and not l.startswith("#")]
        print(f"0b-dependent sample sites (hand-kept): {len(entries)}")
        for e in entries:
            print(f"  {e}")
    print(f"summary: {problems} problem(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
