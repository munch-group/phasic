# Review 7 fixes gate (phase 0c Batches 1-2, before merge)

Candidate: f89b6163 on refactor/p0c-core-fixes. It fixes four findings
from implementation review 7 (../p0c_review7/REPORT.md); the user chose
"fix 4, re-gate, merge" on 2026-12-06. m3 (a stale PHASIC_SOURCE_DIR
overrides silently) and m4 (stale records) go to Batch 4.

## What changed (read from the diff a665e23a..f89b6163)

- M1, vmap over rewards alone returned rows of zeros
  (src/cpp/parameterized/graph_builder_ffi.cpp, ComputePmfAndMomentsFfiImpl):
  - the batch is now the largest of the theta, times and rewards
    batches, and every batch above 1 must equal it ("batch sizes must
    match");
  - new ptd_ffi_check_result_size_exact refuses a pmf or moments buffer
    of any size other than the one the call writes. The old check
    refused only a smaller one, which is why the unwritten rows passed.
- M1, the related wrapper change (src/phasic/ffi_wrappers.py,
  compute_pmf_and_moments_ffi): a direct call with 2-D rewards is now
  refused with a ValueError that names jax.vmap over 1-D vectors and
  pmf_and_moments_from_graph_multivariate.
  - This is a new refusal. On master the same call form fails with a
    length error, or returns all zeros when the feature count equals the
    vertex count (probe_direct_2d_rewards_base.log; fixed:
    probe_direct_2d_rewards_fixed.log).
  - With rewards in the batch rule and no refusal, the zeros case would
    instead have returned wrong values silently.
  - The wrapper's own comment marked this form "not currently used".
  - pmf_and_moments_from_graph_multivariate loops over 1-D slices in
    Python and is not affected.
- M2, planted header (src/phasic/__init__.py, _compile_wrapper_library):
  the wrapper .cpp is written into _secure_artifact_dir() (0700, per
  process), so a phasiccpp.h in the shared temp directory can no longer
  be picked up by the quoted include.
- m1, gradient with a 2-D times (__init__.py, the
  pmf_and_moments_from_graph model_bwd): the moments cotangent is summed
  over leading rows before the exact Jacobian product.
  - times (1,n): the exact gradient [-1.059614521163446,
    -0.45478952477106444] is bit-identical to master
    (probe_d11_leading1_fixed.log line 10 vs
    ../p0c_review7/probe_d11_leading1_base.log line 11).
  - times (2,n): equals the sum of per-row gradients, exact on and off
    (probe_d11_times_batch_grad_fixed.log).
- m2, key computed twice (__init__.py, pmf_from_cpp): the library cache
  is keyed on the library path _compile_wrapper_library returns, so
  _jit_key runs once per call.
- Known limitation, not fixed: if the model file or a source file
  changes during compilation, the library is named for the bytes read
  before the compile. The artifact directory is per process.

## New tests and positive controls (outside the suite, under runcap)

There are 14 new test cases in 9 functions, all appended:

- test_ffi_explicit_batch.py has 12 cases: vmap over rewards only
  (cont, disc); vmap over theta and rewards; the public model with
  use_ffi=True over rewards only; direct 2-D rewards refused (two,
  n_vertices); the handler refuses an oversized result; the handler
  refuses mismatched batches; and the gradient with a 2-D times
  (B 1 and 2, exact on and off).
- test_jit_source_rule.py has 2 cases: a planted header in the temp
  directory is not compiled; pmf_from_cpp computes the key once.

Controls:

- On the pre-fix tip (b38a9ed2 installed), these 14 plus the existing
  2-D-rewards-with-batched-theta test: 11 failed, 4 passed. The 4 that
  pass cover cases that were already right: the existing test, theta
  and rewards together, and the exact-off gradients.
  positive_control_prefix_tip_b38a9ed2.log, and
  positive_control_prefix_tip_planted_header.log for the header test:
  the planted #error header was compiled.
- On master (p0c-base, d13ec650), one process per test because master
  crashes on some of these calls (positive_control_master_d13ec650.log):
  - failed: the rewards-only vmap tests, direct 2-D rewards, oversized
    and mismatched results, and the key-once test (master has no
    _jit_key);
  - segfaulted: the B=2 gradient tests and the existing batched-theta
    2-D rewards test;
  - passed: theta and rewards together, and the B=1 gradients, which are
    right on master;
  - the planted-header test fails on master only for lack of sources
    (master needs PHASIC_SOURCE_DIR, which the test removes), so the
    pre-fix tip is the real control for it.
- On the fix: test_ffi_explicit_batch.py has 56 passed and
  test_jit_source_rule.py has 12 passed
  (fixed_test_ffi_explicit_batch.py.log, fixed_test_jit_source_rule.py.log).
  The reviewer's probes give the right answers
  (probe_*_fixed.log).

## Local suite (macOS, PHASIC_SOURCE_DIR unset)

- Baseline: /Users/kmt/phasic/.gate_p0c_base (master d13ec650, clean).
- Candidate: /Users/kmt/phasic/.gate_p0c_r7 (f89b6163, clean, unchanged
  from start to end; installed package sha256:c21924f0d76cbe73).
- compare.py was run with the same five --new-file entries and
  ../p0c_batch2/expect_change_local.tsv (36 rows, unchanged from Batch 2).
- Result: GATE PASS. Expected changes that happened: 36 of 36; no other
  outcome change.
  - Passed: 3399 -> 3537, with 0 failed/error.
  - Skipped: 85 -> 49. Xfailed: 28 -> 37.
  - New tests: 111 (Batch 2's 97 plus the 14 above).
  - Test time: 65.2 -> 62.5 min.
- Records: suite_compare_base_vs_r7.txt, suite_status_r7.tsv.

## Linux (CI), per test against master run 47556603186

- Run 47718724070 (f89b6163, mode=suite): every job green, including
  CTest + gcov and the FFI-vs-pybind equivalence gates. The shards were
  merged with ../p0c_batch1/merge_shards.py (5 shards, 214 files).
- compare.py was run with the same five --new-file entries and
  ../p0c_batch2/expect_change_linux.tsv (47 rows).
- Result: GATE PASS. Expected changes that happened: 47 of 47; no other
  outcome change.
  - Passed: 3271 -> 3420, with 0 failed/error.
  - Skipped: 161 -> 125. Xfailed: 80 -> 78.
  - New tests: 111.
- Test time: 82.1 -> 102.2 min (Batch 2: 94.6). Per file, the rise is
  runner variance:
  - Files these fixes do not touch rose: test_svgd_exposure 331 -> 636 s,
    test_mcmc_accuracy 270 -> 435 s.
  - Others fell: test_svgd_exact_moment_grad_rewards 259 -> 35 s,
    test_svgd_correctness 344 -> 229 s.
  - test_jit_source_rule rose 98 -> 158 s because its two new tests
    each compile a library.
  - The slowest test (572 s, baseline 573 s) is test_svgd_exposure's
    exposure-shift test, as on master.
- Records: suite_compare_linux_base_vs_r7.txt, suite_status_linux_r7.tsv.

## Plan A refusal grid, PHASIC_SOURCE_DIR unset

- pixi run install-dev was run on the tip immediately before. The
  installed hash matched the suite run (c21924f0d76cbe73).
- scripts/gate/plan_a_grid.py --source-dir none was run into
  /Users/kmt/phasic/.gate_p0c_r7_grid: 25 cells, 0 exited non-zero
  (grid_provenance_r7.txt).
- compare_grid.py against Batch 2's grid (/Users/kmt/phasic/.gate_p0c_b2_grid,
  b38a9ed2, also unset): 1816 cells compared, 0 changed.
  grid_compare_b2_vs_r7.txt.

## Verdict

On macOS and Linux, no value or refusal changed beyond the changes the
plan approves. Two changes come from the review 7 fixes, which the user
approved: the new refusals, and the rewards-only vmap now giving the
right rows. The direct 2-D rewards refusal is the one call form whose
behaviour changes on purpose. On master it already failed, or returned
zeros. The fixes pass their gate.
