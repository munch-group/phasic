#!/usr/bin/env python3
"""Regenerate a registered golden fixture (refactor phase 1, §4.0 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

usage: PY scripts/fixtures/golden.py NAME [--out FILE] [--omp N] [--perturb K]
       PY scripts/fixtures/golden.py --list

NAME is an entry of tests/pytest/_golden_registry.py; the reference file is
tests/pytest/data/NAME.json. Writing it is refused off the reference host
(_golden_common.write_doc). Run as a cluster job (--constraint gen5,
--cpus-per-task 4), never in the session; regenerating is a deliberate
commit naming the cause, and a value that changes is listed for the user.
"""
import ast
import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TESTS = os.path.join(REPO, "tests", "pytest")


def registry():
    with open(os.path.join(TESTS, "_golden_registry.py")) as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "GENERATORS"
                                                for t in node.targets):
            return {n: (m, a) for n, m, a in ast.literal_eval(node.value)}
    raise SystemExit("no GENERATORS in the registry")


def main(argv):
    reg = registry()
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 2
    if argv[0] == "--list":
        for n, (m, a) in reg.items():
            print(f"{n}: {m} {' '.join(a)}")
        return 0
    name, rest = argv[0], argv[1:]
    if name not in reg:
        raise SystemExit(f"unknown generator {name}; --list shows them")
    module, args = reg[name]
    if "--out" not in rest:
        rest = rest + ["--out", os.path.join(TESTS, "data", f"{name}.json")]
    cmd = [sys.executable, "-E", "-s", os.path.join(TESTS, f"{module}.py"), *args, *rest]
    return subprocess.call(cmd, cwd=REPO)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
