"""Gate: Python ``Graph.discretize`` matches its record
(tests/pytest/data/discretize_pins.json, group ``python``). Structure,
coefficients, weights, distribution values, error types and key phrases, the
serialize round trip, the add_epoch output and the callback argument are all
compared, every field, under the §4.0 fixture rules: bitwise on the reference
host, at the class tolerance elsewhere (refactor phase 1, decision D-7 (a) of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md; this closed OI-128's
macOS-only bitwise record and its Linux xfails).

Generator: tests/pytest/_golden_discretize.py; regenerate on the reference
host only, for an intended change, saying so in the commit.
"""
import json
import os

import pytest

import _discretize_pins as pins
import _golden_common as gc

HERE = os.path.dirname(os.path.abspath(__file__))
GENERATOR = os.path.join(HERE, "_golden_discretize.py")

with open(pins.RECORDS) as _f:
    REC = json.load(_f)


def test_python_group_matches_record():
    gc.check_fixture(GENERATOR, pins.RECORDS, groups=["python"])


def test_record_covers_every_case():
    cells = set(REC["values"]["python"])
    want = ({f"case:{n}" for n in pins.CASES} | {f"inplace:{n}" for n in pins.INPLACE_CASES}
            | {"errors", "roundtrip:param_fixed", "roundtrip:constant_fixed",
               "epoch_output", "callback_arg"})
    assert cells == want
    assert set(REC["values"]["python"]["errors"]) == set(pins.ERRORS)


def test_record_errors_show_their_error():
    """Every error case of the record raises, with its key phrase."""
    for name, rec in REC["values"]["python"]["errors"].items():
        assert rec["type"] is not None and rec["phrase_in_message"], name
    for name, (etype, _phrase) in pins.EXPECTED_ERRORS.items():
        assert REC["values"]["python"][f"case:{name}"] == \
            {"type": etype, "phrase_in_message": True}, name


def test_skip_existing_on_a_discretize_result_keeps_the_stored_weights():
    """Re-discretizing a discretize() result with skip_existing normalises
    per vertex: its stored edges equal the first discretize's (formerly an
    EXPECTED_CHANGES entry of param_skip_existing)."""
    build, call, theta = pins.CASES["param_skip_existing"]
    b2, c2, t2 = pins.CASES["param_fixed"]
    assert pins.snapshot(call(build()), theta)["edges"] == pins.snapshot(c2(b2()), t2)["edges"]


@pytest.mark.parametrize("name,builder", [("param_fixed", pins.coal_param),
                                          ("constant_fixed", pins.coal_constant)])
def test_roundtrip_keeps_the_aux_flags(name, builder):
    """serialize() carries is_aux: the round trip has the discretize
    output's own flags, and some are set."""
    d = builder().discretize(0.1)
    got = pins.serialize_roundtrip(d)
    assert got["is_aux"] == [bool(v.is_aux()) for v in d.vertices()]
    assert any(got["is_aux"])


@pytest.mark.parametrize("builder", [pins.coal_param, pins.coal_constant])
def test_skip_existing_on_discretize_result_returns_the_same_graph(builder):
    """Re-discretizing a discretize() result with skip_existing adds nothing
    and leaves every stored weight as it was (per-vertex normalisation)."""
    d = builder().discretize(0.1)
    d2 = d.discretize(0.1, skip_existing=True)
    edges = lambda g: [pins._edges(v) for v in g.vertices()]
    assert edges(d2) == edges(d)
    assert list(d2.rewards) == list(d.rewards)


def test_native_dph_input_is_refused_but_discretize_result_is_not():
    with pytest.raises(ValueError, match="native discrete \\(DPH\\) graph"):
        pins.native_dph().discretize(0.1)
    d = pins.coal_param().discretize(0.1)
    assert d.is_discrete and d.get_was_dph()
    d.discretize(0.1, skip_existing=True)          # allowed
