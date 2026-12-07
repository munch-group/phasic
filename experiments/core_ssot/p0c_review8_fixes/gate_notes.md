# Phase 0c review 8 fixes: probes, controls and gates

User decision 2026-12-07: fix both review 8 majors (`../p0c_review8/REPORT.md`),
with tests and a check against master, correct the records, then run the
final local suite and Linux CI.

All runs under `scripts/gate/runcap.py`, one at a time, `PHASIC_SOURCE_DIR`
unset, after `pixi run install-dev` (`/Users/kmt/phasic/.gate_p0c_r8_install1.log`).

## M1: operand batch sizes (wrappers and handlers)

- `probe_zero_and_mismatch_batches.py CASE` (one case per process; a case
  may segfault), driven by `run_zero_mismatch.sh WORKTREE OUTLOG [CASES]`.
  Wrapper cases call `phasic.ffi_wrappers`; `raw_*` cases call
  `jax.ffi.ffi_call` directly, declaring the result for the largest batch,
  so only the handler's rule can refuse.
- `probe_zero_and_mismatch_batches_tip_before.log`: the tip before the fix
  (wrapper cases only; the crashing cases' names were not printed, only
  `exit -11`, in case order: pmf 0/3, pmf 3/0, pam 0/3, pam 3/0, bw 0/3,
  sp 0/seed 3, sp 3/0). `sp_theta2_tv3` returned (3, 8) from 2 theta rows.
- `probe_zero_and_mismatch_batches_base_d13ec650.log`: the base worktree
  (master before phase 0c), `raw_*` cases: 9 exit -11, `raw_sp_theta2_tv3`
  returns (3, 8), the three cases with two sizes above 1 already refused,
  the two broadcast-of-1 cases work.
- `probe_zero_and_mismatch_batches_tip_after.log`: every mismatch refused
  (wrappers: `ValueError` naming the wrapper; handlers: `INVALID_ARGUMENT
  <handler>: batch sizes must match: ...`), all-empty batches return empty
  results, broadcasts of 1 work. No exit -11.
- Multivariate wrapper cases are refused earlier by the wrapper's own 2-D
  times check (unchanged); the handler is covered by `raw_mv_*`.

## M2: per-row operands in host callbacks

- `probe_forward_vmap_all_axes.py`: forward of `pmf_and_moments_from_graph`
  under `jax.vmap` over each of the 7 combinations of (theta, times,
  rewards), both routes, against per-row calls.
  `_tip_before.log`: FFI route 7 of 7 match; pybind route: theta only
  matches, theta+times, theta+rewards, theta+times+rewards DIFF (silent),
  times, rewards, times+rewards RAISE. `_tip_after.log`: 14 of 14 match.
- `../p0c_review8/probe_grad_vmap_rewards.py ROUTE MODE`: before
  (`../p0c_review8/probe_grad_vmap_rewards_{tip,base}.log`) rows 1-2 wrong
  for ffi-exact, pybind-exact and pybind-fd, rewards-only raises on three
  routes; after (`probe_grad_vmap_rewards_tip_after.log`) all four routes
  equal the per-row gradients, rewards-only included.
- Scope note: the times half of the forward fix (the pybind forward read
  times row 0 too) was found while fixing M2 and goes beyond the approved
  wording (rewards). Same mechanism, same helper; flagged to the user.

## Tests and positive control

- `tests/pytest/test_ffi_explicit_batch.py`: 46 new tests (102 in the file,
  all pass on the tip).
- `positive_control_prefix_python.log`: the new wrapper and per-row tests on
  the pre-fix Python (HEAD `48a8a7e9` `__init__.py` and `ffi_wrappers.py` in
  a copy of the installed package, on `PYTHONPATH`): 22 fail; the 10 that
  pass are the cases that were already right (FFI forward 7, theta-only
  pybind forward 1, FFI finite differences 2). The handler tests' control is
  the base probe (the pre-fix handlers segfault, which would kill a test
  process).

## Not fixed (recorded)

- OI-152: the daisy-chain handlers keep the old rule (sizes above 1 only);
  read from source (`graph_builder_ffi.cpp:1994-2000`), not probed.
- OI-153: `from_serialized` missing only `vertex_indices` raises `KeyError`.

## Final gates

(filled in after the runs)
