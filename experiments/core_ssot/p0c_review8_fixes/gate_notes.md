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

## The case left untested in the M2 report (checked 2026-12-07, after the gates)

`probe_direct_2d_theta_2d_times.py`: the default model called directly
(no vmap) with a 2-D theta and a 2-D times (equal and unequal row counts,
with and without rewards; control: 2-D theta with 1-D times). All six cases
raise on the pre-fix code (`_prefix.log`, HEAD `48a8a7e9` Python) and on
the tip (`_tip.log`): the model declares unbatched output shapes, so JAX
refuses the per-row results. Only the error text differs in two cases
(theta 2 rows with times 3 rows now gets the batch-size message). No call
that worked before fails or changes value. Recorded as OI-154. Code
unchanged since the gates (records only).

## Not fixed (recorded)

- OI-152: the daisy-chain handlers keep the old rule (sizes above 1 only);
  read from source (`graph_builder_ffi.cpp:1994-2000`), not probed.
- OI-153: `from_serialized` missing only `vertex_indices` raises `KeyError`.

## Final gates (commit `354283d9`, installed hash 40fbfed5d5fed845)

No commit was made while a gate ran. All three gates pass.

- **Local suite, macOS** (`run_suite.sh --out /Users/kmt/phasic/.gate_p0c_b4`,
  `PHASIC_SOURCE_DIR` unset, tree clean), compared with the base
  (`.gate_p0c_base`, `d13ec650`) by `compare.py` with six `--new-file`
  entries (the five earlier ones plus `test_serialize_unknown_keys.py`) and
  `../p0c_batch2/expect_change_local.tsv`: **GATE PASS**. Expected changes
  that happened: 36 of 36; no other outcome change. Passed 3399 -> 3612, 0
  failed/error; skipped 85 -> 49; xfailed 28 -> 37; 186 new tests. Test time
  65.2 -> 63.7 min. `suite_compare_base_vs_r8.txt`, `suite_status_r8.tsv`.
- **Linux CI** run 47786844402 (`354283d9`, mode=suite): every job green,
  including the FFI-vs-pybind equivalence gates. Shards merged with
  `../p0c_batch1/merge_shards.py` (5 shards, 215 files), compared with
  master run 47556603186 (`/Users/kmt/phasic/.ci_p0c_b1/base`) and
  `../p0c_batch2/expect_change_linux.tsv`: **GATE PASS**. Expected changes
  that happened: 47 of 47; no other outcome change. Passed 3271 -> 3495, 0
  failed/error; skipped 161 -> 125; xfailed 80 -> 78; 186 new tests. Test
  time 82.1 -> 96.9 min (earlier runs of this branch: 94.6, 102.2).
  `ci_compare_base_vs_r8.txt`.
- **Plan A refusal grid** (`scripts/gate/plan_a_grid.py --source-dir none`
  into `/Users/kmt/phasic/.gate_p0c_r8_grid`): 25 cells, 0 exited non-zero.
  `../p0c_batch1/compare_grid.py` against review 7's grid
  (`.gate_p0c_r7_grid`, `f89b6163`, also unset): 1816 cells compared, 0
  changed. `grid_compare_r7_vs_r8.txt`, `grid_provenance_r8.txt`.

## Verdict

On macOS and Linux no outcome changed beyond the changes the plan and the
user's decisions approve, and the refusal grid is unchanged. The review 8
fixes change values and refusals only in calls the suite did not exercise
before (mismatched or zero batches, vmap with mapped times or rewards on
the default route and the exact gradient); their new tests cover them.
