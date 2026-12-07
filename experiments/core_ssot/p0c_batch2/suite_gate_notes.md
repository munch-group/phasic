# Batch 2 gate (JIT source set, source rule, key and library names)

Candidate: b38a9ed2 on refactor/p0c-core-fixes. Plan:
plans-and-findings/core-ssot-p0c-core-fixes-plan.md v8 (branch
plan/p0c-core-fixes, 81658b41), sections 4, 5, 7 (Batch 2) and 12
(review 6: M1, m1, m2).

## Positive controls for the new tests (outside the suite, under runcap)

tests/pytest/test_jit_source_rule.py, 10 tests.

- On the Batch 0 de-risk prototype (35a63d2e): exactly the two review 6
  tests fail, the long model-file stem ("File name too long") and the
  concurrent builders of one key (FileNotFoundError on the shared
  `<lib>.tmp`); the other 8 pass.
  jit_tests_positive_control_derisk_prototype.log.
- On master (p0c-base, d13ec650): 8 failed and 2 errors.
  jit_tests_positive_control_base.log.
- On the tip: 10 passed (local suite and Linux CI below).

## Local suite (macOS, PHASIC_SOURCE_DIR unset)

- Baseline: /Users/kmt/phasic/.gate_p0c_base (master d13ec650, clean).
- Candidate: /Users/kmt/phasic/.gate_p0c_b2 (b38a9ed2, clean, unchanged
  from start to end; installed package sha256:5c470b1b0826bb8e).
- compare.py with five --new-file entries (the four from Batch 1 plus
  test_jit_source_rule.py) and expect_change_local.tsv (36 rows: the
  D-7 table, 27 skipped -> passed and 9 skipped -> xfailed):
  GATE PASS. Expected changes that happened: 36 of 36; no other outcome
  change. 3399 -> 3523 passed, 0 failed/error, 85 -> 49 skipped,
  28 -> 37 xfailed, 97 new tests. Test time 65.2 -> 63.0 min.
  suite_compare_base_vs_b2.txt, suite_status_b2.tsv.

## Linux (CI), per test against master run 47556603186

- Run 47661898016 (b38a9ed2, mode=suite): every job green, including
  CTest + gcov and the FFI-vs-pybind equivalence gates. Shards merged
  with ../p0c_batch1/merge_shards.py (5 shards, 214 files); baseline is
  the merged master run as Batch 1 used it.
- compare.py with the same five --new-file entries and
  expect_change_linux.tsv (47 rows: the 36 above plus the 11
  test_fd_domain_steps xfailed -> passed that the OI-127 fix brings on
  Linux): GATE PASS. Expected changes that happened: 47 of 47; no other
  outcome change. 3271 -> 3406 passed, 0 failed/error, 161 -> 125
  skipped, 80 -> 78 xfailed, 97 new tests. test_jit_source_rule.py:
  10 passed in 98 s. Test time 82.1 -> 94.6 min (Batch 1's tip runs:
  96.6 and 89.1 min; runner variance).
  suite_compare_linux_base_vs_b2.txt, suite_status_linux_b2.tsv.

## Plan A refusal grid, PHASIC_SOURCE_DIR unset

- pixi run install-dev on the tip immediately before (same installed
  hash as the suite run, sha256:5c470b1b0826bb8e), then
  scripts/gate/plan_a_grid.py --source-dir none into
  /Users/kmt/phasic/.gate_p0c_b2_grid: 25 cells, 0 exited non-zero.
  The installed JIT tree is present; the cells ran with the variable
  removed (grid_provenance_b2.txt).
- compare_grid.py against Batch 1's grid (/Users/kmt/phasic/.gate_p0c_b1_grid,
  442b25de, which ran with PHASIC_SOURCE_DIR set to the worktree because
  it had no installed JIT tree): 1816 cells compared, 0 changed.
  grid_compare_b1_vs_b2.txt. So the installed tree gives the same values
  and refusals as the repo sources did.

## Verdict

No value or refusal changed beyond the changes the plan approves, on
macOS or Linux. Batch 2 passes its gate.
