"""Frozen phase-2 fixture, trace deletion: the public names it removes and the D17 oracle (record_elimination_trace -> evaluate_trace / instantiate_from_trace) (refactor phase 1, §4.6 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

Reruns ``_golden_p2.py`` (one subprocess per launch group, fresh
environment, ``OMP_NUM_THREADS=2``, one heap-perturbed round per cell) and
compares with ``data/golden_p2.json``: bitwise on the reference host, at
each value's tolerance class elsewhere (§4.0). Regenerate on the reference
host with ``scripts/fixtures/golden.py golden_p2`` (a cluster job).
"""
import os

import _golden_common as gc

HERE = os.path.dirname(os.path.abspath(__file__))


def test_golden_p2():
    gc.check_fixture(os.path.join(HERE, "_golden_p2.py"),
                     os.path.join(HERE, "data", "golden_p2.json"))
