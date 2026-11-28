# Refactor phase 0a: findings

Plan: [core-ssot-p0a-prerequisites-plan.md](core-ssot-p0a-prerequisites-plan.md).

## Batch 0, item 1: post-Plan-A master baseline (2026-11-27)

**Purpose.** This run is the comparison point for phase 0a and the
post-Plan-A baseline for later phases. It also checks Plan A on the merged
master. The last full gate of Plan A ran on `b0b501d3`; the review fixes and
amendment A-124 that followed were gated by three test files only. Plan A's
own raw gate directories were lost with their worktree on 2026-11-27 (they
were git-ignored, so `git worktree remove` deleted them); the verdicts are
recorded in [fd-domain-steps-findings.md](fd-domain-steps-findings.md).

**Run.**
- Master `323e9b7f` (Plan A merge `fb4ba8b4` + register close-out), in a
  clean detached worktree with its own pixi environment, so the main
  checkout's `pyproject.toml` / `pixi.lock` were untouched. The installed
  copy was verified to be that worktree's own and to include Plan A.
- Tool: `gate2.sh` (one memory-capped pytest process per file, 8 GB,
  `-m "not slow"`).
- Results: `/Users/kmt/phasic/.gate_master_p0a/`, kept OUTSIDE any worktree.

**Result: 206 files; 3331 passed, 4 failed, 112 skipped or xfailed;
64.8 min.**
- The only failing file is `inference/test_plot_ci.py`: 4 failures, the
  known OI-060 tests.
- `test_mcmc.py`, `test_svgd.py` and `test_trace_recording.py` collect no
  tests (exit 5), as before.

**Comparison with the older pre-Plan-A baseline** (`.gate_baseline`, which
predates the November bug series): `gate_compare.py`, with the 7 test files
added since declared new (Plan A's two, plus five from bug fixes 1-5).
**GATE PASS.**
- No regressions, no disappeared tests; all 618 new tests pass.
- Outcome changes:
  - `test_daisy_fd_correct_at_mixed_scale`: skipped → passed. Plan A
    removed the strict xfail (OI-043).
  - `test_mcmc_accuracy::...::test_two_param_recovery` and
    `test_svgd_correctness::test_basic_convergence`: failed → passed. Both
    are OI-061 flaky tests; this is unseeded data varying between runs, not
    a fix.
- Failing on both sides: the 4 OI-060 tests.
- Suite time: 58.3 min (old baseline, 199 files) against 64.8 min.

**Consequence for phase 0a.** Batches 1-4 compare against
`.gate_master_p0a`.

## Batch 0, item 2: seeding effect and seed sweeps (2026-11-28/29)

**Setup.**
- Branch `refactor/p0a-prerequisites`, worktree `.claude/worktrees/p0a`,
  from master `2ca7e7b2`, with its own pixi environment. The installed
  phasic was verified to be the worktree's copy and to include Plan A.
- Built FIRST and still uncommitted, per plan §5 Batch 0.2 (they are
  committed and gated in Batch 1):
  - `scripts/gate/runcap.py`;
  - `scripts/gate/run_suite.sh` (plus `suite_files.py`);
  - `scripts/gate/sweep.py`;
  - the seeding plugin `tests/pytest/_seeding_plugin.py`, registered
    globally from `tests/pytest/conftest.py`, default off.
- Smoke checks before the run:
  - runcap kills a new-session grandchild over its cap (rc 137), kills an
    orphaned allocator as a leftover, preserves an exit code of 3 with an
    orphan present, leaves no stray processes, and prints
    `rlimit not applied` on this Mac;
  - `run_suite.sh` reproduces `gate2.sh`'s status lines on 3 files, apart
    from timings, and refuses an `--out` inside the linked worktree;
  - the plugin registers (`--trace-config`).

**Full suite with seeding ON** (`PHASIC_TEST_SEEDING=1`;
`/Users/kmt/phasic/.gate_p0a_b0_seed1/`), compared with `.gate_master_p0a`:
**GATE PASS, zero outcome changes.**
- 3331 passed, 4 failed (the OI-060 plot tests, the same on both sides),
  112 skipped or xfailed, 206 files.
- The 10 files whose seeding behaviour changes (2 import-time seeders,
  8 module-fixture seeders, plan §1) changed no outcome.
- Seeding was confirmed ACTIVE through the runner chain (runcap → pixi →
  pytest). A throwaway test drew identical values in a module fixture and
  in the test body on two seeded runs, and different values on two
  unseeded runs. The throwaway file was deleted afterwards.

**Seed sweeps** (offsets 0..19, macOS; `/Users/kmt/phasic/.sweep_p0a_b0/`):

| Test | Passes / 20 | Plan bar (19/20) |
|---|---|---|
| `inference/test_mcmc_accuracy.py::TestErlang2Posterior::test_two_param_recovery` | 16 | below |
| `inference/test_svgd_correctness.py::test_basic_convergence` | 18 | below |
| `inference/test_svgd_correctness.py::test_positive_constraint` | 20 | meets |
| `test_reward_validation.py::test_svgd_runs_silently_on_partial_coverage_with_introspection` | 19 | meets |
| `inference/test_log_prob_unified_bit_identity.py::test_log_prob_unified_bit_identity_zi[theta0]` (OI-121) | 20 | meets |
| `inference/test_svgd_api_parity.py::test_graph_svgd_and_direct_svgd_agree` | 20 | (not informative, see below) |

**Reading.**
- **`test_basic_convergence` (18/20) is a real SVGD convergence defect,
  not a loose tolerance.** On both failing seeds the DATA are typical:
  the exact conjugate posterior means are 4.736 and 5.172, for a true
  θ = 5. The SVGD posterior, however, is 7-13× too wide: its sd is 4.31
  and 2.27, against exact sds of 0.33 and 0.36, and its mean is off by
  1.646 and 0.858 (tolerance 0.75). On passing seeds SVGD matches the
  exact posterior (e.g. sd 0.273 against 0.315). A minority of particles
  fails to converge on some data sets. A wider tolerance would hide this,
  so under plan §2.4 it is REPORTED, not fixed, and registered as
  **OI-125**. With seeding, the suite's fixed draw (offset 0) passes
  deterministically.
- **`test_two_param_recovery` (16/20) fails on R-hat of 1.2 to 5.5**
  across its 4 chains. The test fits an Erlang-2 with rates [1, 3]; the
  distribution is symmetric under swapping the two rates, and the
  docstring itself notes they are "partially exchangeable". So chains
  settling on mirror-image modes would give exactly these R-hat values.
  **Hypothesis, not verified:** the test does not print the chains'
  estimates. The MCMC chain-freezing defect (OI-010) is the alternative.
  To be settled in Batch 3 before any change; registered as **OI-126**.
- **OI-121** passes 20/20 once its module fixture is seeded. This
  supports round 2's reading that its earlier last-bit failure depended on
  unseeded data. Determinism (5 file runs and 5 isolated runs) is still to
  be measured in Batch 3.
- **The parity test** calls `random.seed(0)` itself (Plan A Batch 2), after
  the body seed, so the offset does not vary its data; 20/20 is one draw
  repeated.
- **The reward-coverage test** meets the bar (19/20). Its one failure is
  theta_mean 11.61 against a true 10.0 (tolerance 1.5); OI-061 noted a
  ~5% upward bias there.

**Consequences for Batches 1-4.**
- Batch 1 proceeds as planned. The suite-level seeding switch gate expects
  NO outcome change in either direction (measured here).
- Batch 3: `test_basic_convergence` and `test_two_param_recovery` are
  decisions for the user (OI-125, OI-126), not silent tolerance changes.
  The OI-121 determinism measurement follows.
- `scripts/gate/sweep_tests.txt` (for Batch 2's Linux sweep) starts with
  the 6 tests above.
