#!/usr/bin/env python3
"""Run one ref's fixture generators for the golden A/B job (refactor phase
1, §4.12 of plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

usage: ab_run.py --checkout DIR --python PY --out OUT [--mb 6000] [--timeout 3600]

DIR is a checkout of the ref; PY the interpreter of the environment the
ref was just installed into. The ref's generator registry is
DIR/tests/pytest/_golden_registry.py, a module defining
GENERATORS = [(name, module, args), ...]: each entry is run as
  PY -E -s DIR/tests/pytest/<module>.py <args...> --out OUT/<name>.json
  (-E -s rather than -I: the script directory stays on sys.path, so a
  generator can import the launcher _golden_env and its helpers)
under scripts/gate/runcap.py (from THIS tools checkout), with cwd DIR.
A ref without the registry runs nothing and says so in OUT/status.json.
A generator that fails is recorded (rc, tail of output) and makes the
exit status 1: the job then fails (§4.12 "a generator raising on either
ref fails").
"""
import argparse
import ast
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
RUNCAP = os.path.join(os.path.dirname(HERE), "gate", "runcap.py")


def read_registry(path):
    """Parse GENERATORS from the registry without importing it (the tools
    process must not import the ref's code)."""
    with open(path) as f:
        tree = ast.parse(f.read(), path)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "GENERATORS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise SystemExit(f"{path}: no GENERATORS list")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkout", required=True)
    p.add_argument("--python", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mb", type=int, default=6000)
    p.add_argument("--timeout", type=int, default=3600)
    a = p.parse_args()
    co, out = os.path.abspath(a.checkout), os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    reg = os.path.join(co, "tests", "pytest", "_golden_registry.py")
    status = {"registry": os.path.exists(reg), "generators": {}}
    rc_all = 0
    if not status["registry"]:
        print("no generator registry in this ref: none run")
    else:
        for name, module, args in read_registry(reg):
            dst = os.path.join(out, f"{name}.json")
            cmd = [sys.executable, RUNCAP, "--mb", str(a.mb), "--timeout", str(a.timeout),
                   "--", a.python, "-E", "-s", os.path.join(co, "tests", "pytest", f"{module}.py"),
                   *args, "--out", dst]
            r = subprocess.run(cmd, cwd=co, capture_output=True, text=True)
            status["generators"][name] = {"rc": r.returncode,
                                          "tail": (r.stdout + r.stderr)[-2000:]}
            print(f"generator {name}: rc={r.returncode}")
            if r.returncode != 0:
                rc_all = 1
    with open(os.path.join(out, "status.json"), "w") as f:
        json.dump(status, f, indent=1, sort_keys=True)
    return rc_all


if __name__ == "__main__":
    sys.exit(main())
