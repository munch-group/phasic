#!/usr/bin/env python3
"""Mutation check of the golden fixtures (refactor phase 1, §4.0 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

For each registered fixture: copy it, change ONE recorded value in its
cheapest group (a float by one ulp, else an outcome string by an appended
marker), rerun that group and compare with the copy. The comparison must
fail and name the changed path; a check that passes the mutant is a broken
gate. The corpus-axes table is checked separately (one tag changed must make
the table differ from the one built from the fixtures).

Run on the reference host as a cluster job (bitwise mode), never in the
session. Exit 1 if any mutant survives.

usage: PY scripts/fixtures/mutation_check.py [NAME ...]
"""
import ast
import copy
import json
import math
import os
import sys
import tempfile

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
TESTS = os.path.join(REPO, "tests", "pytest")
sys.path.insert(0, TESTS)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def registry():
    with open(os.path.join(TESTS, "_golden_registry.py")) as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "GENERATORS"
                                                for t in node.targets):
            return {n: m for n, m, _a in ast.literal_eval(node.value)}
    raise SystemExit("no GENERATORS in the registry")


def _leaves(obj, path=()):
    if isinstance(obj, dict):
        for k in sorted(obj):
            yield from _leaves(obj[k], path + (k,))
    elif isinstance(obj, list):
        for i, x in enumerate(obj):
            yield from _leaves(x, path + (i,))
    else:
        yield path, obj


def _set(obj, path, value):
    for k in path[:-1]:
        obj = obj[k]
    obj[path[-1]] = value


def _is_hex_float(v):
    if not isinstance(v, str) or not v.lstrip("+-").lower().startswith("0x"):
        return False
    try:
        return math.isfinite(float.fromhex(v))
    except ValueError:
        return False


def mutate(doc):
    """(group, flat path text, mutated doc): the cheapest group by recorded
    seconds; its first finite float moved one ulp, else its first string
    leaf marked."""
    secs = doc["provenance"]["groups"]
    groups = sorted(doc["values"], key=lambda g: secs.get(g, {}).get("seconds", 1e9))
    for g in groups:
        leaves = list(_leaves(doc["values"][g]))
        pick = next(((p, v) for p, v in leaves if _is_hex_float(v)), None)
        if pick is None:
            pick = next(((p, v) for p, v in leaves if isinstance(v, str)), None)
        if pick is None:
            continue
        p, v = pick
        new = (math.nextafter(float.fromhex(v), math.inf).hex() if _is_hex_float(v)
               else v + "#mutated")
        m = copy.deepcopy(doc)
        _set(m["values"][g], p, new)
        return g, "/".join(map(str, p)), v, new, m
    raise SystemExit("nothing to mutate")


# records with one value for all platforms (compared exactly everywhere)
PLATFORM_INDEPENDENT = {"routing_gate", "api_pins"}


def check_one(name, module):
    import _golden_common as gc
    path = os.path.join(TESTS, "data", f"{name}.json")
    doc = json.load(open(path))
    g, where, old, new, m = mutate(doc)
    with tempfile.TemporaryDirectory(prefix="mutant_") as td:
        mp = os.path.join(td, f"{name}.json")
        json.dump(m, open(mp, "w"))
        try:
            gc.check_fixture(os.path.join(TESTS, f"{module}.py"), mp, groups=[g], perturb=0,
                             platform_independent=name in PLATFORM_INDEPENDENT)
        except AssertionError as e:
            caught = str(e)
            # review finding F7: the failure must name the mutated cell and
            # show the mutated value, not merely be some failure
            ok = f"{g}/{where.split('/')[0]}" in caught and new in caught
            return ok, f"{name}: group {g}, {where}: {old} -> {new}: caught ({caught.splitlines()[0][:100]})"
    return False, f"{name}: group {g}, {where}: {old} -> {new}: SURVIVED"


def check_corpus_axes():
    import corpus_axes as ca
    built = ca.build(os.path.join(TESTS, "data"))
    rec = json.load(open(os.path.join(TESTS, "data", "corpus_axes.json")))
    if json.loads(json.dumps(built)) != rec:
        return False, "corpus_axes: the committed table differs from the fixtures before mutation"
    m = copy.deepcopy(rec)
    cell = next(c for c in m["cells"] if "fixtures" in c)
    cell["cell"]["rewards"] = "2d" if cell["cell"]["rewards"] != "2d" else "none"
    if m != json.loads(json.dumps(built)):
        return True, f"corpus_axes: tag of {cell['fixtures']} changed: caught"
    return False, "corpus_axes: tag change SURVIVED"


def main(argv):
    reg = registry()
    names = argv or sorted(reg)
    results = [check_one(n, reg[n]) for n in names]
    if not argv:
        results.append(check_corpus_axes())
    for ok, msg in results:
        print(("PASS " if ok else "FAIL ") + msg, flush=True)
    return 0 if all(ok for ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
