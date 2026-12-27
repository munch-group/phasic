"""Registry of golden-fixture generators (refactor phase 1, §4.12 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

scripts/fixtures/ab_run.py reads GENERATORS from this file with ast (it does
not import it) and runs each entry as
    PY -E -s tests/pytest/<module>.py <args...> --out OUT/<name>.json
Entries: (name, module, [args]). The reference fixture of an entry is
tests/pytest/data/<name>.json; scripts/fixtures/golden.py NAME regenerates it.
"""
GENERATORS = [
    ("golden_elimination", "_golden_elimination", []),
    ("routing_gate", "_golden_routing", []),
    ("golden_p2", "_golden_p2", []),
    ("golden_p3", "_golden_p3", []),
    ("golden_p3_exceptions", "_golden_p3_exceptions", []),
    ("golden_p4", "_golden_p4", []),
    ("refusal_matrix", "_golden_refusal", []),
    ("api_pins", "_golden_api_pins", []),
    ("fd_domain_steps_golden", "_golden_fd", []),
    ("discretize_pins", "_golden_discretize", []),
]
