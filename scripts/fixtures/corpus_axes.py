"""Build tests/pytest/data/corpus_axes.json (refactor phase 1, §4.7 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md, OI-065).

The corpus: weight mode {linear, log, formula, callback} x graph kind
{continuous, native_dph, was_dph, joint, epoch} x rewards {none, 1d, 2d} x
exposure {no, yes} x route {plain, scc} = 240 cells. Each cell names the
registered fixtures whose recorded axis tags (meta.<group>.<cell>.axes,
written by the generators from the variables that build the cell) contain
it, or carries a waiver from WAIVERS below: "n/a" when a rule makes the
cell unreachable (the rule is named), "gap" when nothing in phase 1 covers
it. The waiver list goes to the user at Batch 1's gate (D-9).

usage: python scripts/fixtures/corpus_axes.py [--fixtures DIR] [--out FILE] [--summary]
"""
import argparse
import ast
import itertools
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "tests", "pytest", "data")
AXES = {
    "weight_mode": ["linear", "log", "formula", "callback"],
    "kind": ["continuous", "native_dph", "was_dph", "joint", "epoch"],
    "rewards": ["none", "1d", "2d"],
    "exposure": ["no", "yes"],
    "route": ["plain", "scc"],
}
ROUTE_ALIASES = {"hierarchical": "scc"}

# (predicate over the cell dict, category, reason); first match wins
WAIVERS = [
    (lambda c: c["weight_mode"] == "callback" and c["kind"] == "epoch", "n/a",
     "svgd rule R21: callback is rejected under epoch_starts"),
    (lambda c: c["kind"] == "epoch" and c["rewards"] != "none", "n/a",
     "svgd rule R3: rewards are rejected on joint_prob graphs, and epochs require one"),
    (lambda c: c["kind"] == "joint" and c["rewards"] != "none", "gap",
     "rewards are rejected on joint_prob graphs (svgd rule R3, which checks graph_kind "
     "'joint_prob' only) but accepted on joint_stop_prob graphs (routing_gate records "
     "validate 'ok'); no value fixture covers them"),
    (lambda c: c["kind"] == "joint" and c["exposure"] == "yes", "n/a",
     "svgd rule R9: exposure on a joint-probability graph requires epoch_starts (the epoch kind)"),
    (lambda c: c["route"] == "scc" and c["kind"] in ("joint", "epoch"), "gap",
     "SCC route on joint/epoch graphs: no phase-1 fixture (the SCC cells are the elimination grid)"),
    (lambda c: c["route"] == "scc" and c["exposure"] == "yes", "gap",
     "SCC route with exposure: exposure is an inference-layer input; the SCC cells record "
     "elimination read-outs, which have no exposure"),
    (lambda c: c["route"] == "scc", "gap",
     "SCC route: recorded for the elimination read-outs (continuous / native DPH, linear / log "
     "/ formula, rewards none / 1-D); not for was_dph, callback or 2-D rewards"),
    (lambda c: c["exposure"] == "yes", "gap",
     "exposure: recorded only as svgd routing (routing_gate) and the epoch refusal (dc_exp); "
     "no value fixture for this kind/mode"),
    (lambda c: c["kind"] in ("joint", "epoch") and c["weight_mode"] != "linear", "gap",
     "joint/epoch graphs with a non-linear weight mode: routing recorded only for linear "
     "joint graphs"),
    (lambda c: True, "gap", "no phase-1 fixture covers this cell"),
]

# OI-065's July gaps -> where phase 1 covers them (or the waiver)
OI065 = {
    "ctypes-JIT paths": "refusal_matrix (moments_from_graph and pmf_from_cpp groups, mfg_*/cpp_*); "
                        "golden_p4 (moments_from_graph, the constant pmf_from_graph route)",
    "multivariate PMF": "golden_p4 (pmf_and_moments_from_graph_multivariate, 2-D rewards); "
                        "refusal_matrix (multivariate|2d site)",
    "discrete and cyclic cross-path": "golden_p4 (the same read-outs per route on cyclic two_island, "
                                      "native DPH and was_dph); golden_elimination (cyclic, DPH). "
                                      "Each path is pinned; equality ACROSS paths is not asserted "
                                      "(phase gates compare)",
    "CDF/sojourn/Laplace with no cross-path gate": "sojourn: golden_elimination; CDF at 0: "
                                                   "refusal_matrix (cdf_zero|1d). Laplace: WAIVER "
                                                   "(gap): no phase 2-4 input reads it",
    "SCC numeric equivalence": "golden_elimination scc group (values recorded; they differ from "
                               "the plain route in all 24 cells, a Batch 1 finding)",
    "graph sizes above 7 vertices": "golden_elimination (21 to 1166 vertices), golden_p4 "
                                    "(up to 22 vertices)",
    "gradient equivalence across paths": "WAIVER (gap): gradients are not a phase 2-4 input; "
                                         "the exact/FD gradient record is the B3 atlas and Plan A's "
                                         "fd_domain_steps fixture",
}


def registry():
    src = open(os.path.join(ROOT, "tests", "pytest", "_golden_registry.py")).read()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "GENERATORS"
                                                for t in node.targets):
            return [e[0] for e in ast.literal_eval(node.value)]
    raise SystemExit("GENERATORS not found")


def as_list(v):
    return v if isinstance(v, list) else [v]


def cell_tags(meta_axes):
    """The corpus cells one fixture cell's tags contain (none if untagged)."""
    if not meta_axes or "weight_mode" not in meta_axes:
        return []
    vals = []
    for k in AXES:
        v = [ROUTE_ALIASES.get(x, x) for x in as_list(meta_axes.get(k, "plain" if k == "route" else None))]
        vals.append(v)
    return [dict(zip(AXES, t)) for t in itertools.product(*vals)]


def key(c):
    return tuple(c[k] for k in AXES)


def coverage(fixtures_dir, names):
    cov = {}
    missing = []
    for name in names:
        path = os.path.join(fixtures_dir, f"{name}.json")
        if not os.path.exists(path):
            missing.append(name)
            continue
        doc = json.load(open(path))
        for cells in doc.get("meta", {}).values():
            for m in cells.values():
                for c in cell_tags(m.get("axes")):
                    cov.setdefault(key(c), set()).add(name)
    return cov, missing


def build(fixtures_dir):
    names = registry()
    cov, missing = coverage(fixtures_dir, names)
    cells = []
    for t in itertools.product(*AXES.values()):
        c = dict(zip(AXES, t))
        if key(c) in cov:
            cells.append({"cell": c, "fixtures": sorted(cov[key(c)])})
        else:
            cat, reason = next((cat, r) for p, cat, r in WAIVERS if p(c))
            cells.append({"cell": c, "waiver": {"category": cat, "reason": reason}})
    return {"axes": AXES, "fixtures_read": [n for n in names if n not in missing],
            "fixtures_missing": missing, "cells": cells, "oi065": OI065}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixtures", default=DATA)
    ap.add_argument("--out", default=os.path.join(DATA, "corpus_axes.json"))
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args(argv)
    doc = build(a.fixtures)
    if doc["fixtures_missing"]:
        print("fixtures missing:", doc["fixtures_missing"], file=sys.stderr)
    from collections import Counter
    cnt = Counter("covered" if "fixtures" in c else c["waiver"]["category"] for c in doc["cells"])
    print(f"{len(doc['cells'])} cells: {dict(cnt)}")
    if a.summary:
        by = Counter(c["waiver"]["reason"] for c in doc["cells"] if "waiver" in c)
        for r, n in by.most_common():
            print(f"  {n:3d}  {r}")
        return 0
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write("\n")
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
