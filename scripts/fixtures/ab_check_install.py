#!/usr/bin/env python3
"""Check that the installed phasic is the given checkout (refactor phase 1,
§4.12): every .py file under the installed phasic/ tree, subpackages
included, has the same SHA-256 as its counterpart under CHECKOUT/src/phasic/,
and no source file of the checkout is missing from the install.

usage: PY ab_check_install.py CHECKOUT      (PY = the environment's python)
"""
import hashlib
import os
import sys


def tree(root):
    out = {}
    for d, _, files in os.walk(root):
        for f in files:
            if f.endswith(".py"):
                p = os.path.join(d, f)
                with open(p, "rb") as fh:
                    out[os.path.relpath(p, root)] = hashlib.sha256(fh.read()).hexdigest()
    return out


def main():
    co = os.path.abspath(sys.argv[1])
    import phasic
    inst = tree(os.path.dirname(phasic.__file__))
    src = tree(os.path.join(co, "src", "phasic"))
    bad = [k for k in src if inst.get(k) != src[k]]
    for k in bad[:20]:
        print("MISMATCH", k, "installed" if k in inst else "missing")
    print(f"install check: {len(src)} sources, {len(bad)} mismatches ({phasic.__file__})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
