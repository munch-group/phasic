"""Gate: the C++ discretize (phasic::Graph::discretize, bound as
_discretize) reproduces Python discretize (phase 3 of
discretize-cpp-ssot-plan.md).

Every pinned case, the error table and the callback argument are re-run with
Graph.discretize replaced by _discretize_pins.cpp_shim, a thin shim that only
marshals arguments and calls C++. Python-only attributes
(_discretize_pins.PYTHON_SIDE) are the wrapper's job (phase 4) and are not
compared. Under refactor phase 1 (decision D-7 (a)) the shim's values are the
record's ``cpp`` group, compared by the §4.0 rules, and the committed ``cpp``
cells must equal the ``python`` cells on every field they share; since D-7
that includes param_skip_existing's edges (formerly skipped as an
EXPECTED_CHANGES entry).
"""

import pytest

from phasic import Graph
import _discretize_pins as pins
import _golden_common as gc
from test_gate_discretize_pins import GENERATOR, REC


def test_cpp_group_matches_record():
    gc.check_fixture(GENERATOR, pins.RECORDS, groups=["cpp"])


def test_record_cpp_equals_python():
    py, cpp = REC["values"]["python"], REC["values"]["cpp"]
    assert set(cpp) == {c for c in py if c.startswith("case:")} | {"errors", "callback_arg"}
    for cell, v in cpp.items():
        want = py[cell]
        if isinstance(v, dict) and cell.startswith("case:") and "type" not in v:
            want = {k: x for k, x in want.items() if k not in pins.PYTHON_SIDE}
        assert v == want, f"{cell}: C++ differs from Python"


@pytest.mark.parametrize("name", sorted(pins.CASES))
def test_theta_layout_through_cpp_matches_python(name, monkeypatch):
    """C++ records the same 'discretization' block (or none) as the current
    Python discretize, incl. skip_existing with nothing new and epoch graphs."""
    build, call, _ = pins.CASES[name]
    if name in pins.EXPECTED_ERRORS:
        pytest.skip("refused input (see EXPECTED_ERRORS)")
    want = call(build()).theta_layout
    monkeypatch.setattr(Graph, "discretize", pins.cpp_shim)
    assert call(build()).theta_layout == want
