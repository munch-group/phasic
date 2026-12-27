"""Generator of tests/pytest/data/fd_domain_steps_golden.json (refactor phase 1,
decision D-7 (a) of plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

Ported from experiments/fd_domain_steps/batch1/capture_golden.py (the record
used to be captured on darwin-arm64 from master f5afcaf2 plus phase 0b's
re-captured reward-transform cells; that history is in git). Since D-7 the
record holds TODAY's values on the reference host and is compared by the §4.0
rules: bitwise on the reference host, at class "fd" elsewhere.

One group per cell of _fd_golden_cells.CELLS name (one subprocess each, as
the old capture ran one process per cell); a cell per (theta, mode) holds the
gradient of the cell's loss as float.hex values (vmap: two rows).

usage: python -E -s tests/pytest/_golden_fd.py --out FILE [--omp N] [--perturb K]
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _golden_common import Cell, Group, run_generator  # noqa: E402

GENERATOR = "fd_domain_steps_golden"
CLASSES = {}


def _names():
    # _fd_golden_cells imports only numpy at module level (phasic lazily)
    import _fd_golden_cells as C
    seen = []
    for name, _ in C.CELLS:
        if name not in seen:
            seen.append(name)
    return seen


def _cells(name):
    def make():
        import _fd_golden_cells as C
        out = []
        for cname, theta in C.CELLS:
            if cname != name:
                continue
            for mode in C.modes_for(name):
                def fn(theta=theta, mode=mode):
                    import numpy as np
                    g = np.asarray(C.grad_in_mode(name, list(theta), mode), dtype=np.float64)
                    if not np.all(np.isfinite(g)):
                        raise SystemExit(f"{name} {theta} {mode}: non-finite gradient {g}")
                    return {"theta": [float(x) for x in theta], "shape": list(g.shape),
                            "grad": [float(x) for x in g.ravel()]}
                tag = ",".join(repr(float(x)) for x in theta)
                out.append(Cell(f"{tag}|{mode}", {"theta": "exact", "shape": "exact", "*": "fd"},
                                {"model": name, "route": "plain"}, fn))
        return out
    return make


GROUPS = [Group(name, _cells(name)) for name in _names()]

if __name__ == "__main__":
    sys.exit(run_generator(__file__))
