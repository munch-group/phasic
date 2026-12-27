# Plan A's refusal grids, frozen for the phase-1 refusal matrix

Copied unchanged from `experiments/fd_domain_steps/batch0/` (refactor
phase 1, §4.3 of `plans-and-findings/core-ssot-p1-inventory-gates-plan.md`):

- `g1_refusal_grid.jsonl`, `g2_refusal_joint.jsonl`: Plan A Batch 0's grids,
  committed in `21adec0a` (run on macOS); the agreement test of
  `test_gate_refusal_matrix.py` compares the matrix's outcomes with them,
  after the differences listed in `../plan_a_known_diffs.json`.
- `m_cpp.cpp`: the `pmf_from_cpp` model of those grids (a chain with rates
  theta[0], theta[1]).

Source commit of the copies: master `6c998e6e`.
