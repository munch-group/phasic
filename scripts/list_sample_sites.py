#!/usr/bin/env python3
"""Seeding checks for the test suite (phase 0a, plan §2.4).

usage: list_sample_sites.py            # the checks below; exit 1 on a problem
       list_sample_sites.py --test-files   # test files that call a C sampler

Checks:
1. No unseeded numpy generator anywhere under tests/: a call to
   default_rng, RandomState, SeedSequence or a bit generator (PCG64, MT19937,
   Philox, SFC64) whose seed is missing or a literal None is a problem; this
   covers Generator(PCG64()) through its argument. Found by walking each file's
   syntax tree, so multi-line calls and keyword seeds count (phase 0a review,
   m9). Global-RNG draws are covered by the seeding hooks.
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
import ast
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLERS = re.compile(r"\.(sample|sample_path|sample_path_conditioned|sample_discrete|"
                      r"sample_multivariate|sample_multivariate_discrete)\(")
SEEDED_CTORS = {"default_rng", "RandomState", "SeedSequence",
                "PCG64", "PCG64DXSM", "MT19937", "Philox", "SFC64"}


def _is_none(node):
    return isinstance(node, ast.Constant) and node.value is None


def unseeded_calls(source):
    """(line, name) of every generator construction without a seed."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call):
            continue
        f = node.func
        name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
        if name not in SEEDED_CTORS:
            continue
        if any(isinstance(a, ast.Starred) for a in node.args) or any(k.arg is None for k in node.keywords):
            continue  # *args / **kwargs: cannot tell statically
        seed = node.args[0] if node.args else next(
            (k.value for k in node.keywords if k.arg in ("seed", "entropy")), None)
        if seed is None or _is_none(seed):
            found.append((node.lineno, name))
    return sorted(found)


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
            src = fh.read()
        try:
            calls = unseeded_calls(src)
        except SyntaxError as e:
            print(f"unparsable: {f}: {e}")
            problems += 1
            continue
        lines = src.splitlines()
        for i, name in calls:
            print(f"unseeded generator ({name}): {f}:{i}: {lines[i - 1].strip()}")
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
