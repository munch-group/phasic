"""Corpus axes (refactor phase 1, §4.7 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md, OI-065).

``data/corpus_axes.json`` lists the 240 cells of weight mode x graph kind x
rewards x exposure x route; each names the fixtures covering it or a
waiver. Checks: the table has every cell exactly once; every cell that
names a fixture is found among that fixture's recorded axis tags (so a
fixture that claims a cell without containing it fails); every waiver has
a category and a reason. Limitation: the tags are written by the
generators, so this is a consistency check between the table and the
fixtures, not a proof that a tag is accurate. Pure JSON, no phasic import.
Regenerate with ``scripts/fixtures/corpus_axes.py`` after regenerating a
fixture.
"""
import importlib.util
import itertools
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TABLE = os.path.join(HERE, "data", "corpus_axes.json")


def _builder():
    spec = importlib.util.spec_from_file_location(
        "corpus_axes", os.path.join(ROOT, "scripts", "fixtures", "corpus_axes.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_every_cell_once():
    b = _builder()
    doc = json.load(open(TABLE))
    assert doc["axes"] == b.AXES
    want = [b.key(dict(zip(b.AXES, t))) for t in itertools.product(*b.AXES.values())]
    got = [b.key(c["cell"]) for c in doc["cells"]]
    assert sorted(got) == sorted(want) and len(got) == len(set(got))


def test_named_fixtures_contain_their_cells():
    b = _builder()
    doc = json.load(open(TABLE))
    assert not doc["fixtures_missing"], doc["fixtures_missing"]
    cov, missing = b.coverage(os.path.join(HERE, "data"), b.registry())
    assert not missing, missing
    bad = []
    for c in doc["cells"]:
        for f in c.get("fixtures", []):
            if f not in cov.get(b.key(c["cell"]), set()):
                bad.append((c["cell"], f))
    assert not bad, f"cells claimed by fixtures that do not contain them: {bad[:10]}"


def test_table_matches_fixtures():
    """The committed table is what the builder makes from the committed
    fixtures (no stale claims, no stale waivers)."""
    b = _builder()
    doc = json.load(open(TABLE))
    fresh = b.build(os.path.join(HERE, "data"))
    assert fresh["cells"] == doc["cells"], "regenerate data/corpus_axes.json"


def test_waivers_have_reasons():
    doc = json.load(open(TABLE))
    for c in doc["cells"]:
        if "waiver" in c:
            w = c["waiver"]
            assert w["category"] in ("n/a", "gap") and w["reason"].strip(), c
        else:
            assert c["fixtures"], c
