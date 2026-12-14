"""Frozen elimination fixture: the cyclic and formula cells (refactor phase 1,
§4.5 of plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

Reruns ``_golden_elimination.py`` (one subprocess per launch group, fresh
environment, ``OMP_NUM_THREADS=2``, one heap-perturbed round per cell) and
compares with ``data/golden_elimination.json``: bitwise on the reference
host, at each value's tolerance class elsewhere (§4.0). Regenerate on the
reference host with ``scripts/fixtures/golden.py golden_elimination`` (a cluster job).
"""
import os

import _golden_common as gc

HERE = os.path.dirname(os.path.abspath(__file__))


def test_golden_elimination():
    gc.check_fixture(os.path.join(HERE, "_golden_elimination.py"),
                     os.path.join(HERE, "data", "golden_elimination.json"))
