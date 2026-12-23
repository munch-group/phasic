"""Routing-gate baseline (refactor phase 1, §4.4 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

Reruns ``_golden_routing.py`` and compares with ``data/routing_gate.json``:
graph kind, ``from_svgd_call`` fields, the classmethod and routing
arguments ``method_of_moments`` reaches, ``probability_matching``'s refusal
or its ``compute_sojourn_times_ffi`` call, and the ``DataPrior`` branch, per
graph of the corpus and its ``Graph(g)`` wrap. Every value is exact on
every host.
"""
import os

import _golden_common as gc

HERE = os.path.dirname(os.path.abspath(__file__))


def test_routing_gate():
    # routes are platform-independent: one record, compared exactly everywhere
    # (review finding F9: no "regenerate" on a reference-environment change)
    gc.check_fixture(os.path.join(HERE, "_golden_routing.py"),
                     os.path.join(HERE, "data", "routing_gate.json"), platform_independent=True)
