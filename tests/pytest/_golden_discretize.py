"""Generator of tests/pytest/data/discretize_pins.json (refactor phase 1,
decision D-7 (a) of plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

The record used to be written by _discretize_pins.build_records() on macOS
and compared by float.hex with strict Linux xfails (OI-128), with intended
changes skipped field by field (EXPECTED_CHANGES, ROUNDTRIP_EXPECTED_CHANGES).
Since D-7 it holds TODAY's values on the reference host, every field is
compared, and the §4.0 rules apply (bitwise on the reference host, at the
class tolerance elsewhere).

Groups:
- ``python``: Graph.discretize. A cell per case of _discretize_pins.CASES
  (``case:<name>``; native_dph_input is an intended refusal and records the
  error; its old darwin output is history in git, compared on no host), per
  INPLACE_CASES (``inplace:<name>``, computed from today's discretize, which
  replaced the deleted _discretize_inplace), the error table, the serialize
  round trips, the add_epoch output and the callback argument.
- ``cpp``: the same cases, error table and callback argument with
  Graph.discretize replaced by _discretize_pins.cpp_shim (argument
  marshalling only, then C++), Python-side fields left out.
  test_gate_discretize_cpp.py also checks that the committed cpp cells equal
  the python cells on every field they share.

usage: python -E -s tests/pytest/_golden_discretize.py --out FILE [--omp N] [--perturb K]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _golden_common import Cell, Group, run_generator  # noqa: E402

GENERATOR = "discretize_pins"
CLASSES = {}
# _discretize_pins imports phasic at module level, so it is imported only in
# the cell lists (after the launcher).
ELIM = {"*": "elim"}
EXACT = "exact"


def _axes(**kw):
    return {"route": "plain", **kw}


def python_cells():
    import _discretize_pins as pins
    out = []
    for name in sorted(pins.CASES):
        build, call, theta = pins.CASES[name]
        if name in pins.EXPECTED_ERRORS:
            etype, phrase = pins.EXPECTED_ERRORS[name]
            fn = (lambda call=call, build=build, phrase=phrase:
                  pins.error_record(lambda: call(build()), phrase))
            out.append(Cell(f"case:{name}", EXACT, _axes(kind="refusal"), fn))
            continue
        out.append(Cell(f"case:{name}", ELIM, _axes(),
                        lambda build=build, call=call, theta=theta:
                        pins.snapshot(call(build()), theta)))
    for name in sorted(pins.INPLACE_CASES):
        out.append(Cell(f"inplace:{name}", ELIM, _axes(), lambda name=name: pins.inplace_record(name)))
    out.append(Cell("errors", EXACT, _axes(kind="refusal"),
                    lambda: {n: pins.error_record(c, p) for n, (c, p) in sorted(pins.ERRORS.items())}))
    for name, builder in (("param_fixed", pins.coal_param), ("constant_fixed", pins.coal_constant)):
        out.append(Cell(f"roundtrip:{name}", ELIM, _axes(),
                        lambda builder=builder: pins.serialize_roundtrip(builder().discretize(0.1))))
    out.append(Cell("epoch_output", ELIM, _axes(), lambda: pins.snapshot_graph(pins.epoch_graph())))
    out.append(Cell("callback_arg", EXACT, _axes(), pins.callback_arg_record))
    return out


def cpp_cells():
    import _discretize_pins as pins
    from phasic import Graph

    def via_cpp(fn):
        def run():
            orig = Graph.discretize
            Graph.discretize = pins.cpp_shim
            try:
                return fn()
            finally:
                Graph.discretize = orig
        return run

    out = []
    for name in sorted(pins.CASES):
        build, call, theta = pins.CASES[name]
        if name in pins.EXPECTED_ERRORS:
            etype, phrase = pins.EXPECTED_ERRORS[name]
            fn = (lambda call=call, build=build, phrase=phrase:
                  pins.error_record(lambda: call(build()), phrase))
            out.append(Cell(f"case:{name}", EXACT, _axes(kind="refusal"), via_cpp(fn)))
            continue

        def snap(build=build, call=call, theta=theta):
            rec = pins.snapshot(call(build()), theta)
            return {k: v for k, v in rec.items() if k not in pins.PYTHON_SIDE}
        out.append(Cell(f"case:{name}", ELIM, _axes(), via_cpp(snap)))
    out.append(Cell("errors", EXACT, _axes(kind="refusal"), via_cpp(
        lambda: {n: pins.error_record(c, p) for n, (c, p) in sorted(pins.ERRORS.items())})))
    out.append(Cell("callback_arg", EXACT, _axes(), via_cpp(pins.callback_arg_record)))
    return out


GROUPS = [Group("python", python_cells), Group("cpp", cpp_cells)]

if __name__ == "__main__":
    sys.exit(run_generator(__file__))
