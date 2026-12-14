"""nbscan patterns for refactor phase 1 (inventory, gates, baselines). Used with
  pixi run python scripts/nbscan.py --src /home/kmt/phasic \
      --patterns scripts/nbscan_patterns/core_ssot_p1.py
All labels are listed per notebook.
- P1: the two docs cppimport modules (decision D-2: they get
  -ffp-contract=off, so their arm64 results can change in the last digits).
- P2: cells that print elimination read-outs (D15 changes the last digits of
  these on arm64; a notebook re-executed on the laptop may print different
  last digits). The scan matches calls, not printed outputs.
Limitation: P2 lists every call of the read-out methods, printed or not.
"""
PATS = {
    'P1 docs cppimport modules': r'cppimport|cpp_state_spaces|cpp_callback_construction',
    'P2 elimination read-outs': r'\.(expectation|expected_waiting_time|moments|variance|covariance|expected_sojourn_time|pdf|pmf|cdf|stop_probability|accumulated_visiting_time)\(',
}
LIST_PREFIXES = ('P1', 'P2')
