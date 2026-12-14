"""Frozen phase-3 fixture, construction: the four pybind builders,
Graph(callback, ipv) / Graph.extend over them, and phasic::Graph::from_callback
/ extend through _cpp_p3_fixture.cpp (refactor phase 1, §4.6 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

Reruns ``_golden_p3.py`` (one subprocess per launch group, fresh environment,
``OMP_NUM_THREADS=2``, one heap-perturbed round per cell) and compares with
``data/golden_p3.json``: bitwise on the reference host, at each value's
tolerance class elsewhere (§4.0). Regenerate on the reference host with
``scripts/fixtures/golden.py golden_p3`` (a cluster job).
"""
import os

import _golden_common as gc

HERE = os.path.dirname(os.path.abspath(__file__))


def test_golden_p3():
    gc.check_fixture(os.path.join(HERE, "_golden_p3.py"),
                     os.path.join(HERE, "data", "golden_p3.json"))
