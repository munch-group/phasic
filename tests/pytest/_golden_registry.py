"""Registry of golden-fixture generators (refactor phase 1, §4.12 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

scripts/fixtures/ab_run.py reads GENERATORS from this file with ast (it does
not import it) and runs each entry as
    PY -E -s tests/pytest/<module>.py <args...> --out OUT/<name>.json
Entries: (name, module, [args]). Phase 1 Batch 1 fills it; empty until then.
"""
GENERATORS = []
