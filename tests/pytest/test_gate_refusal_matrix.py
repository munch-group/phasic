"""Refusal-matrix gate (refactor phase 1, §4.3 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

- ``test_cheap_subset``: the groups without a JIT site (every group but
  ``mfg_*`` and ``cpp_*``) recomputed in this process and compared exactly
  with ``data/refusal_matrix.json``.
- ``test_agreement_with_plan_a``: every cell of Plan A's g1/g2 grids
  (``data/plan_a/``) maps to a matrix cell (site/rewards table below); its
  refuse/accept outcome at the probes and at 0 must agree, after the
  differences listed with their cause in ``data/plan_a_known_diffs.json``.
  Plan A's hand-written ``pred_refuse`` against the matrix's
  ``model_refuses`` is reported, not asserted (§4.3).
- ``test_mutation_*``: one changed outcome in a copy of the fixture fails
  the comparison.

The FULL matrix (JIT groups included) is ``scripts/fixtures/refusal_matrix.py
--compare``, a cluster job and a named step of every phase gate from phase 2.
"""
import copy
import json
import os

import pytest

import _golden_common as gc
import _golden_refusal as R

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "data", "refusal_matrix.json")
PLAN_A = os.path.join(HERE, "data", "plan_a")
KNOWN = os.path.join(HERE, "data", "plan_a_known_diffs.json")

# Plan A site -> (matrix site, rewards)
PLAN_A_SITES = {
    "pfg": ("pfg", "none"), "pam_pybind": ("pam_pybind", "none"),
    "pam_ffi": ("pam_ffi", "none"), "pam_pybind_rw1d": ("pam_pybind", "1d"),
    "multivar_rw2d": ("multivariate", "2d"), "cdf_zero": ("cdf_zero", "1d"),
    "rvp": ("rvp", "1d"), "moments_from_graph": ("moments_from_graph", "none"),
    "pmf_from_cpp": ("pmf_from_cpp", "none"),
    "jix_fd": ("jix_fd", "none"), "jix_hostfwd": ("jix_hostfwd", "none"),
    "dc_noexp": ("dc_noexp", "none"), "dc_exp": ("dc_exp", "none"),
    "dc_efg": ("dc_efg", "none"), "dc_gran": ("dc_gran", "none"), "dcjp": ("dcjp", "none"),
}
# Plan A column -> matrix probe label
PLAN_A_COLUMNS = {"N-1e-12": "-1e-12", "N-1e-9": "-1e-9", "N-5e-8": "-5e-8",
                  "N-1e-7": "-1e-7", "P0": "0"}

CHEAP = [g for g in R.GROUPS if g.name not in R.JIT_GROUPS]


def _fixture():
    with open(FIXTURE) as f:
        return json.load(f)


def _index(doc):
    return {c: v for grp in doc["values"].values() for c, v in grp.items()}


@pytest.mark.parametrize("group", CHEAP, ids=[g.name for g in CHEAP])
def test_cheap_subset(group):
    import phasic  # noqa: F401  (x64 before any jnp array)
    want = _fixture()["values"][group.name]
    got = {c.name: gc.encode(c.fn()) for c in group.cells()}
    assert sorted(got) == sorted(want), "cells differ"
    diffs = [f"{c}: {want[c]} -> {got[c]}" for c in sorted(got) if got[c] != want[c]]
    assert not diffs, f"{len(diffs)} refusal change(s):\n" + "\n".join(diffs[:30])


def _refuses(v):
    if v is None:
        return None
    if v.startswith(("RAISE", "raise:")):
        return True
    if v.startswith("ok"):
        return False
    return None  # memory-bound: neither


def plan_a_disagreements(doc):
    """[(cell, column, plan_a, matrix)] for every mapped Plan A cell."""
    cells = _index(doc)
    with open(KNOWN) as f:
        known = {(e["grid"], e["kind"], e["mode"], e["site"], e["slot"], e["column"]): e["new"]
                 for e in json.load(f)["entries"]}
    out, findings, seen = [], [], 0
    for grid, fn in (("g1", "g1_refusal_grid.jsonl"), ("g2", "g2_refusal_joint.jsonl")):
        with open(os.path.join(PLAN_A, fn)) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        for r in rows:
            if r["site"] == "(build graph)":
                # the graph itself could not be built: every matrix cell of
                # that (kind, mode) records the build's refusal
                name = R._name("pfg", "none", r["kind"], r["mode"], 1)
                seen += 1
                if name not in cells or not cells[name]["build"].startswith("raise:"):
                    out.append((name, "build", r.get("build"), cells.get(name, {}).get("build")))
                continue
            if r["site"] not in PLAN_A_SITES:
                continue
            site, rw = PLAN_A_SITES[r["site"]]
            name = R._name(site, rw, r["kind"], r["mode"], r["slot"])
            if name not in cells:
                out.append((name, "cell", "present in Plan A", "missing in the matrix"))
                continue
            m = cells[name]
            seen += 1
            if r.get("build", "ok") != "ok" or m["build"] != "ok":
                if (r.get("build", "ok") == "ok") != (m["build"] == "ok"):
                    out.append((name, "build", r.get("build"), m["build"]))
                continue
            for col, lab in PLAN_A_COLUMNS.items():
                if col not in r:
                    continue
                a = known.get((grid, r["kind"], r["mode"], r["site"], r["slot"], col), r[col])
                b = m["probes"][lab]
                ra, rb = _refuses(a), _refuses(b)
                if ra is None or rb is None or ra != rb:
                    out.append((name, col, a, b))
            if "pred_refuse" in r and m["predicted"] is not None \
                    and bool(r["pred_refuse"]) != m["predicted"]:
                findings.append((name, r["pred_refuse"], m["predicted"]))
    return out, findings, seen


def test_agreement_with_plan_a():
    out, findings, seen = plan_a_disagreements(_fixture())
    for f in findings:
        print(f"finding (not a failure): pred_refuse {f[1]} vs model_refuses {f[2]}: {f[0]}")
    assert seen == 141, f"{seen} of Plan A's 141 rows mapped"
    assert not out, f"{len(out)} disagreement(s) with Plan A:\n" + "\n".join(map(str, out[:30]))


def test_mutation_changed_outcome_fails():
    doc = _fixture()
    mut = copy.deepcopy(doc)
    grp = next(iter(mut["values"]))
    cell = next(c for c, v in mut["values"][grp].items() if v["probes"])
    lab = next(iter(mut["values"][grp][cell]["probes"]))
    old = mut["values"][grp][cell]["probes"][lab]
    mut["values"][grp][cell]["probes"][lab] = "ok-finite" if old != "ok-finite" else "raise:X:y"
    fails, _ = gc.compare_docs(doc, mut, "bitwise")
    assert len(fails) == 1


def test_mutation_plan_a_agreement_detects_a_flip():
    doc = copy.deepcopy(_fixture())
    cells = _index(doc)
    name = R._name("pfg", "none", "cont", "linear", 1)
    lab = "-1e-12"
    cells[name]["probes"][lab] = "ok-finite" if cells[name]["probes"][lab].startswith("raise") \
        else "raise:ValueError:x"
    out, _, _ = plan_a_disagreements(doc)
    assert any(o[0] == name for o in out)
