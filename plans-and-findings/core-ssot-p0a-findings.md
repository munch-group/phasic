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

## Batch 1: tooling, seeding code (opt-in), notebook tools (2026-11-29)

**Built** (plan §2.1-2.6, §5 Batch 1, §11), on `refactor/p0a-prerequisites`:
- `scripts/gate/`:
  - runners: `run_suite.sh`, `rerun.sh`, `suite_files.py`, `runcap.py`,
    `sweep.py`;
  - comparison: `compare.py` (`--subset`, `--allow-change`);
  - CI pieces: `ci_matrix.py`, `aggregate.py`, `collect_files.py`;
  - durations: `make_durations.py` and `durations.json` (provisional, from
    `.gate_master_p0a` junit times, 206 files);
  - lists: `exit5_allow.txt`, `sweep_tests.txt` (the 6 Batch 0 tests),
    `file_timeouts.txt` (empty), `reward_sample_sites.txt` (empty, search
    recorded);
  - checks: `check_collection.py`, `invocations_gate.py`,
    `selftest_tools.py`.
- `scripts/`: `check_md_links.py`, `list_sample_sites.py`, `nbscan.py`
  with `nbscan_patterns/core_ssot.py`, `nbsmoke.py` with `nbsmoke_exec.py`,
  `nbsmoke_skip.txt` and `nbsmoke_selftest.py`, and `README.md` (new).
- Tests: `tests/pytest/_seeding_plugin.py` (DEFAULT "0", seeding off), the
  global registration in `conftest.py`, and `test_seeding_design.py`.
  `CLAUDE.md` ("Tests") points to the gate tools.

**Gates.** All PASS.

- **Tool self-test** (`selftest_tools.py --old-compare <gate_compare.py>`):
  0 failed checks.
  - `compare.py` on synthetic directories: regression, disappeared test,
    undeclared or declared new file, unusable on one side or both (with and
    without `--ack-unusable`), exit-5 file, missing DONE. Every case gives
    the expected verdict and output line-for-line IDENTICAL to the old
    `gate_compare.py`, apart from the renamed hint text. `--subset` and
    `--allow-change` behave as specified.
  - `aggregate.py`: each reason (killed, a self-SIGKILL as unusable, rc 1
    with no failure, rc 0 with failures, module-skipped,
    exit5-not-allowed, failed) appears exactly once for its file, in
    precedence order. Also checked: allow-listed files; the collection
    mismatch; missing DONE and missing shard; a file in two shards or in
    none; `derisk` and `sweep` record without failing; empty and unknown
    modes fail closed; an all-green suite passes. The two former CI cycles
    are covered too: a plain failing test, and a new file absent from
    durations, which is still assigned.
  - `ci_matrix.py`: an empty mode resolves to `suite` (seeded shards
    only); `derisk` gives 2N jobs; `sweep` one job per listed test, and no
    job for an empty list; `rerun` one job; an unknown mode exits 2.
  - Shards: disjoint, and their union equals the git list for
    N ∈ {1, 3, 4, 7}. The git list count equals `find`'s (207).
  - runcap:
    - kills a new-session over-cap grandchild and an orphan;
    - preserves exit code 3 with an orphan present;
    - terminates while its child keeps forking, leaving nothing behind;
    - prints "rlimit not applied" on macOS.
- **`run_suite.sh` vs `gate2.sh`** on 5 files: status lines identical apart
  from timings.
- **Collection cross-check** on the clean tree: git 207 = 204 collected +
  3 allow-listed; no module skips, no collection errors.
- **Invocations:** `pytest tests`, `pytest tests/pytest`, a single file and
  bare `pytest` each collect and pass both seeding sentinels (node-id body
  stream, session fixture) with seeding on.
- **Seeding design** (`test_seeding_design.py`): 9/9 pass with seeding on,
  including the cross-run check (whole file vs isolated, two processes). All
  skip with seeding off (the committed default).
- **Seeding switch:**
  - with seeding OFF, the 29 sampling files (`list_sample_sites.py
    --test-files`) give exactly the baseline outcomes (`compare.py
    --subset`: 483 passed, the same 4 OI-060 failures, no flips);
  - with seeding ON, the full Batch 0 run (same plugin code) shows no
    outcome change.
- **nbscan** reproduces `experiments/core_ssot/review5/nbscan.py`'s output
  exactly on the committed notebooks.
- **nbsmoke self-test:** 14/14 checks pass. Covered:
  - a passing notebook reading a sibling file;
  - a candidate-only failure reported as NEW;
  - a failure on both sides reported as also with the baseline, with the
    unverified count;
  - a per-cell timeout;
  - a kernel over the memory cap killed;
  - `skip-execution` honoured;
  - the network skip list;
  - the docs-root copy rule;
  - source-hash keys for a notebook without ids;
  - an inserted cell reported as new;
  - `~/.phasic_cache` untouched;
  - nothing written under `--src`.
- **Link checker:** exactly the 37 known broken links (22 atlas, 10
  OPEN-ITEMS, 5 PROJECT-OVERVIEW); the atlas renders 22 links.
- **Sample sites:** no unseeded numpy generator under `tests/`; the 0b
  list is present (empty). `--test-files` lists 29 files: `test_mcmc.py`
  is rightly excluded, because its sampler calls are all commented out.

**Problems found by the gates and fixed:**
- `aggregate.py` counted an allow-listed exit-5 file that is not in the git
  list as a collection mismatch. The rule now flags only git-listed files
  that are not covered, and covered files that are not git-listed.
- A bug in the design test itself: pytest's progress dots shared a line
  with the reported value.

**Not part of Batch 1:**
- the CI workflow (Batch 2);
- the link fixes and branch archiving (Batch 4);
- switching seeding on by default (Batch 3).

## Batch 2: Linux de-risk (2026-11-29)

**Runs** (dispatched by the user on branch `refactor/p0a-prerequisites`
at `8af0c9b5`, read by the assistant with read-only `gh`):

| Run | Mode | Result |
|---|---|---|
| 46309140849 | derisk | 19/19 jobs completed: setup, linux-probes, 12 shards (seeding {0,1} × 6), aggregate |
| 46309161316 | sweep | 12/12 jobs completed: setup, 6 sweep jobs, aggregate |

Artifacts are in `/Users/kmt/phasic/.ci_p0a_derisk/` and `.ci_p0a_sweep/`.

**Mechanics confirmed.**
- Dispatch inputs on a branch work (no HTTP 422), so the master-commit
  fallback is not needed.
- The dispatch-aware concurrency key works: the two runs ran side by side.
- `fail-fast: false`, uniquely named uploads and the aggregate work: every
  shard has DONE; no union, duplicate or collection mismatch.
- **Linux probes passed:** the full tool self-test on Linux, including
  runcap under the subreaper (orphans, exit code 3 preserved), and a JAX +
  SVGD step under `RLIMIT_DATA` 12 GB.

**Seeding on Linux.** The two seeding groups have identical outcomes (no
`seeding-diff` line), as on macOS.

**Timing → CI numbers.**
- Seeded group, test time per shard: 12-21 min. Shard 1 holds
  `inference/test_model_selection.py` (1272 s seeded, 1772 s unseeded).
  Every file stays below the 2400 s CI file limit.
- With Linux durations the longest shard is ~21 min for N = 5, 6 or 7
  (that one file), so **N = 5** (the other shards ~15 min; one fewer
  runner). `scripts/gate/durations.json` is regenerated from the seeded
  Linux shards; the workflow uses `--shards 5`.
- Slowest single test: 357 s
  (`test_svgd_exposure::test_exposure_shifts_posterior_inverse_to_alpha`),
  below D-6's 450 s, so no timeout change is needed.
- Peak RSS: **10.9 GB** for `test_svgd_divergence_robustness.py` on Linux
  (6.0 GB on macOS); every other file is below 3.6 GB.

**Linux-only failures: 61 test ids in 7 files.** All fail identically in
both seeding groups (2 of 2 runs), so none is a seeding effect.
`test_plot_ci.py` (OI-060) fails on both platforms, as known.

| Class | Tests | Cause | Register |
|---|---|---|---|
| A | 11 in `test_fd_domain_steps.py` (`pmf_from_cpp`, `moments_from_graph`) | the JIT compile of `src/c/phasic.c` fails on Linux: "implicit declaration of function 'clock_gettime'" (phasic.c:76) | **OI-127** (library, Linux) |
| B | 42 in `test_gate_discretize_cpp.py` and `test_gate_discretize_pins.py` | bit-exact pins recorded on macOS; Linux differs by 1 ulp, and by ~1e-17 rounding noise on structurally zero pdf entries. The results are right; the pins are platform-specific | **OI-128** (fixtures) |
| C | `test_mpfr_a_consumer.py` (the file aborts, rc 250) | glibc's fortify check: **"\*\*\* buffer overflow detected \*\*\*"** in the MPFR path of `expected_waiting_time` (`test_mpfr_legacy_matches_double_for_wellconditioned`). A real memory-safety defect, probably silent on macOS | **OI-129** (library, high) |
| D | 2 in `test_svgd_divergence_robustness.py` | `MemoryError: std::bad_alloc` at 10.9 GB RSS, most likely runcap's `RLIMIT_DATA` 12 GB (which counts reserved mappings on Linux). To be rerun WITHOUT the rlimit before it is classified | **OI-130** (pending) |
| E | `test_notebook_model_recovery.py::test_posterior_interval_covers_truth_from_off_truth_prior` | strict xfail (the under-dispersion pin, OI-041) **XPASSes** on Linux | **OI-131** |
| F | `test_fd_domain_steps.py::test_undeclared_gradients_equal_an_emulated_master[dc_exp-...-jitvmap]` | one last-bit difference between the real and emulated-master gradient in the same process (the rtol 1e-6 check passes); likely non-deterministic reduction order (phase 0b class) | **OI-132** |
| G | `test_fd_domain_steps_batch2.py::test_band_rule_trade_off_on_an_offset_slot` | the tie IS detected, counted and logged to stderr, but `caplog` does not capture it on Linux: a fragile test | **OI-133** (test; fix in Batch 3) |

**Linux seed sweep** (offsets 0..19): two_param_recovery 15/20,
basic_convergence 18/20, positive_constraint 19/20, reward coverage 19/20,
OI-121 20/20, parity 20/20 (not informative). This is the same picture as
macOS (16, 18, 20, 19, 20, 20), so OI-125 and OI-126 are confirmed on
Linux. Offset 0, the suite's draw, passes for every test on both platforms.

**Still open from Batch 2.**
- Reproduction "3 of 3", and D without the rlimit, need a `rerun`
  dispatch (user).
- The xfail markers per class need the user's approval: plan §5 Batch 2
  (strict only when deterministic, platform-conditioned) and D-2(a) (CI
  must be able to go green).

### Batch 2 follow-up: reruns and the OI-129 fix (2026-11-30)

**Reruns** (user dispatches, `mode=rerun`, 3 repetitions of the same seed;
artifacts in `/Users/kmt/phasic/.ci_p0a_rerun/`):

| Run(s) | rlimit | Tests | Result |
|---|---|---|---|
| 46369012194, 46369038295, 46369085569 (dispatched three times) | on (12 GB) | one representative per class A, B, E, F, G, plus C | **every one fails in all 9 repetitions (3 runs × 3)**: deterministic. Class F (the last-bit jit(vmap) difference) is deterministic too, not run-to-run noise |
| 46369113708 | **off** | class D (2 tests), plus C | **D: killed by runcap's RSS watchdog at 12.2-12.6 GB in all 6 repetitions.** The earlier `bad_alloc` was NOT an rlimit artefact: these two tests really need more than 12 GB on Linux (the whole file uses ~6 GB on macOS). C still aborts without the rlimit |

**OI-129 fix verified on Linux.**
- Branch `fix/oi129-mpfr-snprintf` (`bc42abac`, from master), cherry-picked
  onto the throwaway branch `ci-probe/oi129` (`c4f89a88`, never merged).
- Run 46370201495: `test_mpfr_a_consumer.py` passed all 3 repetitions (16
  passed each time, peak RSS ~330 MB).
- The cause: `snprintf` was told it could write 20 bytes where 19 were
  left, which glibc's `_FORTIFY_SOURCE=3` traps.
- macOS passes with or without the fix.

**Classification for the markers** (the user approved the table on
2026-11-30, with strictness following these reruns):

| Class | Marker |
|---|---|
| A (OI-127) | strict xfail on Linux |
| B (OI-128) | strict xfail on Linux |
| C (OI-129) | none needed once the fix reaches master |
| D (OI-130) | real memory exhaustion: needs a decision (see the report to the user) |
| E (OI-131) | non-strict xfail on Linux, strict on macOS (as approved) |
| F (OI-132) | strict xfail on Linux (deterministic) |
| G (OI-133) | test fix in Batch 3 |

## Batch 3: test fixes, Linux markers, seeding on by default (2026-11-30)

**Changes** (tests and docs only; no library code):
- OI-060: `inference/test_plot_ci.py` asserts the plot TITLE
  (`MAP and 95% KDE HPD`, `MAP and 95% HPD`, `MAP and 95% CI`); the
  `test_ci_methods` parametrize ids changed with it.
- OI-133: `test_fd_domain_steps_batch2.py::test_band_rule_trade_off_on_an_offset_slot`
  attaches a handler to the `phasic._fd_steps` logger instead of `caplog`.
- Linux markers, as approved (table in the Batch 2 follow-up), all
  conditioned on `sys.platform.startswith("linux")`:
  - A (OI-127, JIT compile): strict xfail on the cpp/mfg `_EMUL` and `_CRASH`
    cases and four whole tests of `test_fd_domain_steps.py`;
  - B (OI-128, 1-ulp pins): strict xfail per case (`case_params`, 20 of the 22
    cases) in the discretize pins and cpp gates, and on
    `test_epoch_output_matches_record`;
  - D (OI-130, >12 GB): `skipif` on the two `test_svgd_divergence_robustness.py` tests;
  - E (OI-131): the recovery xfail is `strict=not linux`;
  - F (OI-132): strict xfail on the dc_exp jit(vmap) `_EMUL` case.
  Test ids are unchanged; on macOS every marked test still runs and passes.
- Seeding ON by default: `_seeding_plugin.DEFAULT = "1"`; `conftest.py`,
  `scripts/README.md` and `CLAUDE.md` updated. CI already sets
  `PHASIC_TEST_SEEDING` explicitly per shard, so CI is unchanged.
- The worktree build was stale (2026-11-28, before the OI-129 merge) and was
  rebuilt with `pixi run install-dev` before the gate; no tracked file changed.

**Gates** (macOS):

| Gate | Result |
|---|---|
| Full local gate `/Users/kmt/phasic/.gate_p0a_b3` vs `.gate_master_p0a` (`--new-file tests/pytest/test_seeding_design.py`, `--allow-change` the 3 renamed `test_ci_methods` ids) | **GATE PASS**: 3344 passed / 0 failed (baseline 3331 / 4; the 4 OI-060 tests now pass); 9 new seeding design tests pass; 63.3 vs 64.8 min |
| Seeding design gates | 9 passed (inside the full gate, seeding by default) |
| Determinism (`/Users/kmt/phasic/.gate_p0a_b3_determinism`): 5 whole-file + 5 isolated runs of the 6 `sweep_tests.txt` tests | all isolated runs passed (30/30); whole-file runs passed 24/25: one run of `test_log_prob_unified_bit_identity.py` failed `[theta2]` by 1.1e-13 (OI-121) |
| OI-121 re-measured | see above: still flaky in the last bit; native, not seeding |
| `list_sample_sites.py` | 0 problems; the hand-kept 0b list is present (empty by design) |
| Seed-sweep pass rates (§2.4) | from Batch 0 (macOS) and Batch 2 (Linux); unchanged by this batch's code |

**OI-126 cause settled: label switching.** Probe
(a throwaway script: the test body replayed with the
plugin's body seed): at failing offsets 1 and 12, three chains sit at
~(3, 1) and one at ~(1, 3), each stationary (first- and second-half means
equal) with acceptance 0.28-0.29. Erlang-2 is symmetric in its two rates,
so these are mirror-image labellings of one posterior. At offsets 7 and 17
chains cross between the modes. R-hat on the per-sample sorted pair passes
20 of 20 offsets (max 1.004) against 16 of 20 on raw labels; sorted
estimates ~1.0-1.3 and ~2.0-3.4 (truth 1, 3). Not frozen chains (OI-010).

**Reported to the user, not changed** (decisions):
- OI-126: assert R-hat on the sorted samples (the proposed statistically
  justified fix), or keep the test as is.
- OI-125: SVGD convergence defect seen at 2 of 20 seeds of
  `test_basic_convergence`; it passes at the suite's seed.
- OI-121: a bit-identity assertion on a natively non-reproducible path;
  tolerance vs fixing OI-022 first.

## Batch 4 (local part): decision fixes, CI on push/PR, links, records (2026-11-30)

**User decisions (2026-11-30) on the Batch 3 reports, folded into Batch 4:**
- **OI-126, 1(a):** `TestErlang2Posterior::test_two_param_recovery` asserts
  R-hat on the per-sample sorted pair (MCMC.rhat's formula on the
  unconstrained chains; softplus is monotone, so sorting commutes). macOS
  sweep: **20 of 20** (`/Users/kmt/phasic/.sweep_p0a_b4_erlang`; 16 of 20
  before). Docstring corrected (the ordering is not identifiable).
- **OI-121, 2(b):** probe first: 30 same-theta calls of the ZI model in one
  process gave 2-3 distinct pmf arrays (the ZI probability was stable), so
  the flake is the native forward (OI-022), not the arithmetic under test.
  `test_log_prob_unified_bit_identity.py` now wraps `svgd.model` in
  `_SharedForward` (first result per theta replayed to both sides). 10 of 10
  whole-file runs pass; setting `_PMF_LOG_OFFSET` to 1e-9 at run time makes
  all 6 tests fail (diffs ~1e-6), so bit identity still guards the sum. The
  tolerance fallback (a) was not needed.
- **OI-125, 3(b):** new strict xfail
  `test_svgd_correctness.py::test_basic_convergence_oi125_pinned_seed`,
  asserting SVGD against the EXACT conjugate posterior (mean within 3 exact
  sd; sd within a factor 2), at the plugin seed of `test_basic_convergence`
  plus offset 13 (macOS) / 17 (Linux): the data come from the C sampler,
  which differs by platform. macOS: xfailed 3 of 3; with `--runxfail` it
  fails on "SVGD mean 6.646 vs exact 4.736 (sd 0.333)", the Batch 0 sweep's
  offset-13 numbers exactly. The Linux pin is checked by the suite dispatch
  (an XPASS would fail it, strict). Re-reading the sweep logs: Linux offset 2
  is NOT an SVGD failure (SVGD 4.207 vs exact 4.184; the test's
  truth-based 15% tolerance fails on unlucky data); Linux offset 17 is the
  worst (SVGD 85.2 / sd 100.6 vs exact 4.49 / 0.32).

**CI (OI-062):** `setup` runs on every event; `python-suite` runs when the
resolved matrix asks for it (`run_suite`); `aggregate` runs when setup
succeeded and the run was not cancelled. Sweep, rerun and linux-probes stay
dispatch-only. YAML parses; `ci_matrix.py --mode ""` (a push) resolves to
`suite`, 5 seeded shards; `aggregate.py` prints the resolved mode (cycle 5).

**Links (OI-113, D-5):** `check_md_links.py` 37 -> **0** broken; markdown-it
renders exactly 24 atlas links (stray backticks at atlas lines 51/88 fixed,
redundant prefix dropped); the 9 OI-067 links point to `scripts/gate/`,
`.git` and PROJECT-OVERVIEW's 5 scratch links are plain text.

**Records (§2.8):** register rows OI-022 (0b note), 062, 067, 113, 121, 125,
126 updated; master plan §5 row 0a: implemented on the branch, DONE at the
merge. OI-111 (D-3 branch archiving) runs after the merge.

**Gate** (`/Users/kmt/phasic/.gate_p0a_b4` vs `.gate_master_p0a`, macOS):
**GATE PASS**, 3344 passed / 0 failed / 113 skipped-or-xfailed (baseline
3331 / 4 / 112); allowed: the 3 renamed `test_ci_methods` ids and the new
OI-125 xfail (junit `pytest.xfail`, ran 88 s); 67.1 vs 64.8 min. `git diff
master -- src/` is empty.

**Still to do (Batch 4, needs the user):** push the branch; dispatch
`mode=suite` (must be green) and `mode=sweep` (Linux pass rates after the
OI-126 fix); then the probe cycles 2, 3, 5, 6 on throwaway branches from that
tip; then one Opus implementation review; merge with permission; D-3.

### Batch 4 CI results and follow-up (2026-11-30)

**Group 2 on `1bd8cbf4`** (user dispatches; artifacts in
`/Users/kmt/phasic/.ci_p0a_balance/`):
- `mode=suite`, run 46437548050: **green**. 5 shards (16-23 min each), aggregate
  "mode: suite", "summary: 0 problem line(s)", so DONE, union and collection
  checks passed; every strict Linux xfail held (incl. the OI-125 pin).
- `mode=sweep`, run 46437568474, Linux pass rates (Batch 2 -> now): Erlang-2
  (OI-126) 15/20 -> **20/20**; `test_basic_convergence` 18/20 (OI-125, pinned);
  `test_positive_constraint` 19/20; reward_validation partial coverage 19/20;
  bit identity theta0 20/20; svgd API parity 20/20. CTest/equivalence jobs
  skipped as intended. All meet §2.4's 19/20 except the pinned OI-125 test.

**Probe cycles** (throwaway branches from `1bd8cbf4`, one probe commit each):

| Cycle | Run | Aggregate | Verdict |
|---|---|---|---|
| 2 empty file | 46443840325 | `exit5-not-allowed` + the listed `collection-mismatch`, probe file only | pass |
| 3 self-SIGKILL | 46443945460 | `unusable`, probe file only | pass |
| 5 push path | 46443773924 | mode suite; `failed`, probe file only; conclusion failure | pass |
| 6 killed file | 46443968392 | `killed` for the probe AND `killed: tests/pytest/inference/test_exact_grad_callback_mode.py` | **fail (extra line)** |

None of 2, 3, 6 was cancelled (per-dispatch concurrency key works).

**The extra cycle-6 line (OI-134).** `test_callback_svgd_frontdoor_default_runs_exact`
ran past pytest-timeout's 600 s; the timeout fired inside a `jax.pure_callback`
(logged as "jax.pure_callback failed") without stopping the work, and runcap
killed the file at 2400 s. The same code took 216 s in the green run. Local
probe (a pytest plugin timing every callback-mode forward and recording theta):
the first 120 forwards (building the default `DataPrior(sd=5)`) sit at theta
~1.3-1.5; the 6 SVGD particles then start at 5e4-5e6, and each forward there
costs 1-1.5 s on macOS (slow band), 236 forwards = 67 of 73 s. The particles
are deterministic under seeding (two local runs identical), so the Linux stall
past 600 s is not explained by the draw. User decision (2026-11-30): give the
test an explicit `GaussPrior(ci=[0.2, 10], lower=0.0)`, keeping its assertions
(the name's "default" is the default `exact_moment_grad`): 3.6 s, 14/14 passed
twice; register the slow band and the stall as OI-134.

**Shard balance and `durations.json`.** In the green run the shards' summed
file times were 20.1 / 17.7 / 15.6 / 16.8 / 20.6 min (job wall 21/18/16/17/23);
`durations.json` predicted 14.8 min for each multi-file shard because it summed
junit test times, which leave out per-file process start, imports and
collection (the 113-file shard ran ~40% over). `make_durations.py` gained
`--wall` (the runcap wall time per file; KILLED files left out; junit fallback),
and `durations.json` was regenerated with it from the green run (207 files,
90.8 min vs 79.2 min of junit time; wall >= junit for every file), with one
hand edit: `test_exact_grad_callback_mode.py` 225 -> 20 s (estimate after the
OI-134 test change). Predicted with today's times, the four multi-file shards
come out at 16.8 min each; the floor is `test_model_selection.py` alone, 20.1
min. `selftest_tools.py`: 0 failed checks. User decision: commit with this
fix, then rerun group 2 and ALL cycles from the new tip (§4.3 "Reruns").

**Registered:** OI-134 (above), OI-135 (parallel local shards, user option
(a); pytest-xdist rejected for gates).

### Batch 4 rerun round (2026-11-30, base `bde9a648`)

- `mode=suite`, run 46486769112: **green**, 0 problem lines (shards 17-33 min;
  shard 1, `test_model_selection.py` alone, took 33 min vs 21-25 earlier).
- Probe cycles from `bde9a648` (branches `*-r2`): cycle 5 (run 46493606111)
  and cycle 2 (run 46497084191) **pass**. The first dispatches of cycles 2, 3
  and 6 (46493622429, 46493648761, 46493676316) were cancelled from the user's
  account at 19:19 UTC ("The run was canceled by @kaspermunch"), and one
  cycle-2 re-dispatch used mode `suite,` and failed closed in setup
  (`ci_matrix: unknown mode 'suite,'`); none of these is a pipeline result.
- Cycles 3 (46503266335) and 6 (46503324273) printed their probe line
  (`unusable`, `killed`) plus `killed:
  tests/pytest/inference/test_exact_grad_formula_mode.py`:
  `test_formula_svgd_frontdoor_default_runs_exact` (the formula-mode twin of
  the callback test) passed pytest-timeout's 600 s inside a `jax.pure_callback`
  in both. It passed in 152 s in run 46486769112 with the same preceding file
  (`test_exact_grad_callback_mode.py`, 1st of shard 4; the formula file was
  2nd), so the shared-cache / previous-file hypothesis is refuted; the stall
  correlates with the run (probably the runner machine). Unexplained.
- **The explicit-prior fix was wrong for these tests.** Both sample the
  default particle initialisation on purpose: the batch E lesson
  (`b3-batchE-plan.md`, 2026-08-14 amendment) that SVGD-facing tests must
  sample the REAL initialisation, which is how the conditioning-gate defect
  was found. User decision (2026-11-30): revert the narrow prior on the
  callback test and mark BOTH tests `slow`, otherwise unchanged. Verified on
  macOS: the two files under `-m "not slow"`: 27 passed, 2 deselected (7 s);
  the two slow tests on their own: both pass with the default prior (callback
  72 s, formula 165 s). `durations.json`: the two files' entries set to their
  Linux wall time minus the slow test (9.2 s and 9.8 s); predicted shards
  16.2-16.3 min, floor 20.1 min.
- Next: a new suite dispatch on the new tip, then all four probe cycles again
  (`*-r3`) from it.

### Batch 4 final CI round (2026-11-30, base `39631e2d`)

- `mode=suite`, run 46521843288 on `39631e2d`: **green**, 0 problem lines
  (shards 18-26 min).
- Probe cycles from `39631e2d` (branches `*-r3`, one probe commit each, parent
  `39631e2d`), all **pass**, each printing exactly its expected line:
  c2 46527176901 (`exit5-not-allowed` + the listed `collection-mismatch`),
  c3 46527197067 (`unusable`), c5 46527167201 (push event, mode suite,
  `failed`, conclusion failure), c6 46527211850 (`killed`). c2, c3 and c6 were
  dispatched back to back and none was cancelled.
- Correction to earlier sections (review m1): "on every push" is inexact. The
  suite runs on pushes to master and `stage*` branches, on every pull request
  and on dispatch (`push: branches: [master, "stage*"]`); plan §2.5 promised
  push and PR events, not every branch.

### Implementation review (2026-12-01)

One Opus review of the whole phase (diff `master...39631e2d`), run with nothing
else running; full report:
[core-ssot-p0a-implementation-review.md](core-ssot-p0a-implementation-review.md).
Verdict **CHANGES REQUIRED**: no blockers, 1 major, 12 minors, 10 nits. The CI
pipeline held up: no way found for a suite run to go green with a file failed,
killed, missing, run twice or unusable.

User decision (2026-12-01): fix M1 and the cheap minors; register a slow CI
tier instead of building it. Done in this commit:
- **M1** (major): runcap left its child running, unwatched, when runcap itself
  got SIGINT/SIGTERM (the child runs in its own session). runcap now traps
  SIGINT, SIGTERM and SIGHUP, kills the whole tree, prints
  `KILLED: signal N` and exits 128+N; any other exception also kills the tree.
  Reproduced before the fix (a `sleep` child survived with ppid 1) and
  verified after (rc 130, no survivor). New self-test cases (SIGINT, SIGTERM)
  FAIL on the old runcap (survivors found) and pass on the new one; they wait()
  rather than communicate(), because survivors holding the pipes made
  communicate() hide them.
- **m2**: the OI-125 pin has `raises=AssertionError` and prints its numbers.
  The Linux discretize-pin coverage gap is stated in OI-128 (`raises=` cannot
  separate a regression from the 1-ulp difference there).
- **m10**: `_SharedForward` keys on theta, `times` identity and rewards; both
  bit-identity tests now assert the cache was hit (sharing still happens:
  6/6 pass).
- **m9**: `list_sample_sites.py` walks each file's syntax tree: any
  default_rng / RandomState / SeedSequence / bit-generator call with a missing
  or None seed (multi-line and keyword forms included); 16 synthetic cases
  right; the real tree still has 0 problems.
- **m8**: `aggregate.py` takes the seeding groups from the mode, reports a
  missing group by its own shard names, and reports an `unexpected-shard`;
  two new self-test cases.
- **m1, m3, m6, m12, nit 3**: records corrected (workflow header, OI-062,
  the slow tests' comments and OI-134, OI-129 moved to Closed with
  `9a5b8ca7`, master plan "v8", the OI-130 evidence count).
- **m7** (plan §11.11): phase 0a's affected-notebook list is EMPTY:
  `git diff master -- src/ docs/` is 0 lines, and `scripts/nbscan.py`'s labels
  are those of later phases (P2 trace API, P4 moments, P5, P6 StateIndexer and
  graph_cache, P7 add_epoch, P8 joint, P12 user C++), with no 0a pattern.
- **m11**: deviation from §11.2 recorded: run_suite writes an untracked test
  file's warning to stderr and `untracked.txt`, not as a status line (a status
  line would break the aggregate and compare parsers).
- Registered: **OI-136** (slow CI tier, m3) and **OI-137** (the remaining
  minor follow-ups and the nits).
- `selftest_tools.py`: 0 failed checks.
- **Local gate on this content (review m4)**, `/Users/kmt/phasic/.gate_p0a_final`
  vs `.gate_master_p0a`, macOS: **GATE PASS**, 3342 passed / 0 failed / 113
  skipped-or-xfailed (baseline 3331 / 4 / 112). Allowed changes (6, declared
  with `--allow-change`): the 3 renamed `test_ci_methods` ids, the OI-125 pin
  (xfail), and the two OI-134 tests now marked `slow`
  (`test_callback_svgd_frontdoor_default_runs_exact`,
  `test_formula_svgd_frontdoor_default_runs_exact`, deselected). Test time
  61.0 vs 64.8 min. Wall time 141 min instead of ~79: the Mac was in clamshell
  sleep from 10:15:33 and from 11:08:13 (`pmset -g log`); runcap times by the
  wall clock, so e.g. `test_weight_state_propagation.py` shows 946 s while
  pytest reports "3 passed in 0.02s". Outcomes are unaffected. Side effect,
  registered in OI-137: a long sleep can make runcap's wall-clock timeout kill
  a healthy file.

## Post-merge close-out (2026-12-01)

**Merge.** The user merged `refactor/p0a-prerequisites` (`59ddf1a0`) into master with
`--no-ff` (merge commit `c5065991`), pushed master, and deleted the 17 probe
branches on GitHub (`git ls-remote` shows none).

**Final CI round on `59ddf1a0`** (the merged branch tip): `mode=suite` run
46634674931 green, 0 problem lines (shards 16-25 min); probe cycles from
`59ddf1a0` (branches `*-r4`), each printing exactly its expected line: c2
46641975270 (`exit5-not-allowed` + listed `collection-mismatch`), c3
46642069996 (`unusable`), c5 46641920188 (push, mode suite, `failed`), c6
46642085672 (`killed`). Together with the local gate on the same content
(GATE PASS, above) and the review's M1 fixed, plan §6 is met.

### D-3 / OI-111: stale local branches (list and evidence BEFORE any change)

Recomputed on master `c5065991` (read-only script; refs shared by all worktrees):
72 local branches; **47 candidates** (32 merged by ancestry, 15 squash-merged with a cumulative patch-id match against master's non-merge commits since 2026-07-01, the method of `experiments/core_ssot/p0a_review1/patchid_probe.sh`); 1 kept (no patch-id match); 24 excluded. This matches the plan's count of 2026-11-27 (48 = 32 + 16, of which 15 matched and `derisk/batchH-final-epoch` is kept). No `archive/*` tag existed before.

Each candidate gets a LOCAL lightweight tag `archive/<branch>` at its tip (never
pushed, per D-3), the tag is checked to equal the tip, then the branch is deleted
with `git branch -D`.

| Branch | Tip | Evidence |
|---|---|---|
| `b3-discrete-theta-adjoint` | `ce9b297620` | squash-merged: cumulative patch-id of 8 commit(s) = master commit c0cb9de1 |
| `b3/batch0-skeleton` | `f84ef1dd80` | squash-merged: cumulative patch-id of 6 commit(s) = master commit d2cca7ab |
| `b3/batchA-rewards` | `1ee12b3f1e` | squash-merged: cumulative patch-id of 2 commit(s) = master commit 798ddcaa |
| `b3/batchB-formula` | `d6bb0c9900` | squash-merged: cumulative patch-id of 6 commit(s) = master commit c6cc38b9 |
| `b3/batchC-callback` | `88e5cc687e` | squash-merged: cumulative patch-id of 6 commit(s) = master commit 35a17364 |
| `b3/batchD-tier1` | `89f040d191` | squash-merged: cumulative patch-id of 8 commit(s) = master commit 164e2758 |
| `b3/batchE-baked-exact` | `5ecf0245ed` | squash-merged: cumulative patch-id of 5 commit(s) = master commit c475a78c |
| `b3/batchF-static-dispatch` | `05fcc5beba` | squash-merged: cumulative patch-id of 3 commit(s) = master commit eaf86e82 |
| `b3/batchG1-svgd-daisy-plumbing` | `f808aaf06e` | squash-merged: cumulative patch-id of 4 commit(s) = master commit 0c052cfe |
| `b3/batchG2-multivariate` | `c7dbd79d21` | squash-merged: cumulative patch-id of 5 commit(s) = master commit f73d0650 |
| `b3/batchH-final-epoch` | `088259dadd` | squash-merged: cumulative patch-id of 10 commit(s) = master commit ecd708fc |
| `b3/d1-e2-synthetic-guard` | `e19fb5320f` | squash-merged: cumulative patch-id of 5 commit(s) = master commit dac5fe8c |
| `batch2/free-epoch-model` | `9e7d213230` | merged by ancestry |
| `chore/disable-pmf-from-graph-parameterized` | `f7ea75ceaa` | merged by ancestry |
| `derisk/d1-scc-adjoint` | `540df3eb6b` | squash-merged: cumulative patch-id of 9 commit(s) = master commit a5bb71e1 |
| `derisk/d4-mpfr-sweep` | `a0d7cb3e57` | squash-merged: cumulative patch-id of 2 commit(s) = master commit 7371a369 |
| `derisk/discretize-cpp` | `2de18c3992` | merged by ancestry |
| `derisk/svgd-lrt-fix-a` | `2f60ea372c` | merged by ancestry |
| `fd-b3-derisk` | `1508fc4e82` | merged by ancestry |
| `fd-b3-experiments` | `c4e7384243` | squash-merged: cumulative patch-id of 17 commit(s) = master commit a8906862 |
| `fix/category-a-defects` | `fc5458c7ce` | merged by ancestry |
| `fix/constant-parameterized-consistency` | `a39afc1770` | merged by ancestry |
| `fix/dph-was-dph-consistency` | `2f60ea372c` | merged by ancestry |
| `fix/epoch-build-cost` | `fd531db514` | merged by ancestry |
| `fix/epoch-default-prior` | `504c6c953e` | merged by ancestry |
| `fix/epoch-layout-notice` | `d38e5cc68e` | merged by ancestry |
| `fix/epoch-normalization` | `656beb41b4` | merged by ancestry |
| `fix/epoch-tuple-prior` | `bfc5dc6e92` | merged by ancestry |
| `fix/fd-domain-steps` | `db452c1f28` | merged by ancestry |
| `fix/ffi-cache-eviction` | `eab00e7b88` | merged by ancestry |
| `fix/ffi-stale-graph-cache` | `607fdbfc70` | merged by ancestry |
| `fix/from-serialized-find-vertex` | `abb91b48da` | merged by ancestry |
| `fix/gauss-prior-lower` | `70242ee5a6` | merged by ancestry |
| `fix/is-discrete-propagation` | `7c775bcb3a` | merged by ancestry |
| `fix/jacobian-precond-notice` | `e065abe710` | merged by ancestry |
| `fix/joint-prob-callback` | `62c6cea744` | merged by ancestry |
| `fix/joint-prob-tickets-1` | `44f2992473` | merged by ancestry |
| `fix/probmatch-input-check` | `1e488fdc32` | merged by ancestry |
| `fix/svgd-compiled-cache` | `a1b61cca25` | merged by ancestry |
| `fix/svgd-robustness-and-lrt` | `2524bc342d` | merged by ancestry |
| `fix/theta-mean-constrained` | `bc851e2cb6` | merged by ancestry |
| `fix/tl-destructor-order` | `2dc4f60f02` | merged by ancestry |
| `fix/tot-reward-trash` | `86e1f8ac24` | merged by ancestry |
| `fix/vertex-is-aux-init` | `cc808272da` | merged by ancestry |
| `numerical-refactor-fd-weight-mode` | `dec3a244ba` | merged by ancestry |
| `plan/svgd-lrt-canonical` | `3a35cb0b03` | merged by ancestry |
| `refactor/discretize-cpp-ssot` | `6ba3f701da` | merged by ancestry |

Kept: `derisk/batchH-final-epoch` (no patch-id match (5 unmerged commit(s))).
Excluded: master; the branches checked out in worktrees (`exp/fd-step-prototype`, `fix/discrete-negative-pmf`, `fix/fixed-value-under-positive`, `fix/graph-cache-stale`, `fix/single-betaprior-transform`, `refactor/p0a-prerequisites`); and the 17 local phase 0a probe branches (`ci-probe/*`, `stage-ci-probe-*`), which plan §11.11 deletes separately (throwaway commits, never merged).


**D-3 applied (2026-12-01).** All 47 candidates: tag `archive/<branch>` created at the
recorded tip, tag == tip verified, branch deleted with `git branch -D`; an
independent re-check afterwards found every tag equal to its recorded tip and no
archived branch left (0 problems). 47 `archive/*` tags exist, all local (not
pushed). Restore a branch with `git branch <name> archive/<name>`.

**Probe branches (§11.11).** The 17 local probe branches were deleted (tips
below, recoverable until git gc):

- `ci-probe/oi129` `c4f89a88e3`
- `ci-probe/p0a-c2` `7e6d270152`
- `ci-probe/p0a-c2-r2` `079b57405c`
- `ci-probe/p0a-c2-r3` `57ac31fb32`
- `ci-probe/p0a-c2-r4` `dd2e77e8f6`
- `ci-probe/p0a-c3` `76c9c0a35e`
- `ci-probe/p0a-c3-r2` `f4008a1262`
- `ci-probe/p0a-c3-r3` `6e1be72615`
- `ci-probe/p0a-c3-r4` `3e2210d669`
- `ci-probe/p0a-c6` `05e8c44d07`
- `ci-probe/p0a-c6-r2` `29ffb03d3a`
- `ci-probe/p0a-c6-r3` `82f4242a7e`
- `ci-probe/p0a-c6-r4` `6f56f54b9a`
- `stage-ci-probe-p0a-c5` `a9fa146352`
- `stage-ci-probe-p0a-c5-r2` `100ce5d9e1`
- `stage-ci-probe-p0a-c5-r3` `a0045e647e`
- `stage-ci-probe-p0a-c5-r4` `567fc30b3a`

Local branches left: master, `derisk/batchH-final-epoch` (kept, no patch-id
match), the five kept worktrees' branches, `refactor/p0a-prerequisites` (merged;
checked out in this phase's worktree) and `p0a-closeout` (this close-out).

