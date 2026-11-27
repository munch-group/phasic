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
