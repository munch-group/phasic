# Refactor phase 0a: prerequisites (safety net)

**Status: v1 DRAFT, 2026-11-27. Not reviewed. Four decisions open (§3).**
This is a sub-plan of
[core-engine-ssot-plan.md](core-engine-ssot-plan.md) v2.17, §5 row 0a:

> CI runs the broad suite (OI-062); gate tooling into `scripts/` (OI-067);
> the notebook scan script into `scripts/`; plot-test and flaky-test fixes
> (OI-060/061); commit, prune, push (OI-110/111/113).

Size S. **No forward value and no library behaviour changes:** 0a touches
tests, test infrastructure, CI, scripts and housekeeping only.

## 0. Copy-paste prompt for a fresh session

> Read `plans-and-findings/core-ssot-p0a-prerequisites-plan.md` in full,
> then `plans-and-findings/core-engine-ssot-plan.md` §4 and §5,
> `OPEN-ITEMS.md` (Priorities) and `CLAUDE.md`. Implement phase 0a batch by
> batch on branch `refactor/p0a-prerequisites` in a worktree, gating each
> batch (§6) before the next. Memory-cap every run; one heavy run at a time;
> never run a reviewer alongside a test run; one Opus implementation review
> for the phase. Never edit notebooks. Never `git add -A`. The assistant may
> merge with `--no-ff` when the user permits; it never pushes, so every CI
> validation step needs the user to push the branch.

## 1. Facts this plan rests on (measured or read 2026-11-27, master `323e9b7f`)

- **CI today** (`.github/workflows/native-tests.yml`) has two jobs on
  `ubuntu-latest`:
  - native CTest with gcov;
  - `pytest tests/pytest -m equivalence`, after `pixi run install-dev`.

  It runs on pushes to `master` / `stage*`, on PRs, and by
  `workflow_dispatch`. The rest of the suite, including every test added
  since August, never runs in CI (OI-062). The repository is public, so
  standard GitHub runners apply (Linux x64: 4 vCPU, 16 GB).
- **The suite:** 199 test files, 69.9 min serial on the author's machine
  (`/Users/kmt/phasic/.gate_baseline`, `-m "not slow"`, one capped process
  per file).
  - One file dominates: `inference/test_model_selection.py`, 19.0 min.
    Next come `test_svgd_exposure.py` (6.8 min), `test_mcmc_accuracy.py`
    (4.1), `test_svgd_correctness.py` (3.0), and five files of 1.9-2.4 min.
  - Peak RSS above 4 GB: one file, `test_svgd_divergence_robustness.py`
    (5.7 GB). Nothing above 6 GB under `-m "not slow"`.
  - Plan A's gates added ~10 min (two new files plus slower runs); the
    post-merge suite is ~68-71 min.
- **Gate tooling** (OI-067) lives unversioned in `.git/claude-scratch/`:
  `gate2.sh`, `gate_rerun.sh`, `gate_compare.py`, `runcap.py`. It has three
  defects:
  - absolute paths: `gate2.sh` and `gate_rerun.sh` call
    `/Users/kmt/phasic/.git/claude-scratch/runcap.py`;
  - `.git/` paths are refused inside worktree-isolated sessions. During
    Plan A Batch 2 the tools had to be copied to a temporary directory;
  - `runcap.py` measures memory with `ps -o rss= -g <pid>`. That selects a
    process GROUP on macOS and a SESSION on Linux procps. It works on both
    only because the child calls `setsid()`, which makes both ids equal the
    pid. Unverified on Linux.
- **Notebook scan:** `experiments/core_ssot/review5/nbscan.py` (30 lines),
  with phase-specific patterns hard-coded. The master plan (§4 Notebooks)
  also requires a memory-capped notebook EXECUTE-smoke on read-only copies
  at every merge from 0b on; no such tool exists yet. `jupyter-nbconvert`
  is in the pixi environment.
- **OI-060**, four always-failing tests in `inference/test_plot_ci.py`
  (`test_ci_methods[hpd-HPD]`, `[kde-HDR]`, `[percentile-CI]`,
  `TestPlotCi::test_map_line_ends_at_map_estimate`):
  - commit `ad3cc690` moved the text from `plot_ci`'s y-label to its title
    (`svgd.py`, `ax.set_title(f'{line_label} and {level}% {ci_label}')`),
    and the y-label is now `'Parameter value'`;
  - the KDE method's label is "KDE HPD", not "HDR"
    ([hpd-hdr-naming-plan.md](hpd-hdr-naming-plan.md) §8 item 3).

  The library is right; the tests read the wrong attribute.
- **OI-061, flaky tests.** The common cause is read from source:
  - `Graph.sample()` reseeds the C `rand()` from Python's `random.randint`
    at each call (`phasic_pybind.cpp:73-79` `set_c_seed`, called at
    `:2161` and `:2206`);
  - tests that seed only `np.random` therefore draw different data on
    every run (the CLAUDE.md seeding gotcha). That covers
    `test_svgd_correctness.py:133` (`generate_test_data`) and
    `test_mcmc_accuracy.py` (no seed before `g.sample`);
    `test_reward_validation.py:233` also calls `g.sample` (its seeding to be
    checked in Batch 0);
  - `test_svgd_api_parity.py` was fixed this way in Plan A
    (`random.seed(0)`).

  Known flaky members:
  - `test_mcmc_accuracy::TestErlang2Posterior::test_two_param_recovery`;
  - `test_svgd_correctness::test_basic_convergence`;
  - `test_svgd_correctness::test_positive_constraint`;
  - `test_reward_validation::test_svgd_runs_silently_on_partial_coverage_with_introspection`.

  30 test files call `.sample(`; 12 import `random`.
  `inference/test_log_prob_unified_bit_identity.py::...zi` (OI-121) is
  last-bit forward noise, not seeding: it belongs to phase 0b (determinism)
  and is NOT in scope here.
- **OI-110** (unpushed commits) is closed: `origin/master` = `fb4ba8b4`,
  plus the register close-out `323e9b7f` (local). **OI-111:**
  - 14 of 19 worktrees were removed on 2026-11-27. Five were kept by the
    user's decision (`-epochprior` holds an uncommitted prototype;
    `-bug2..5` hold untracked review scratch); 0a does not touch them;
  - 54 local branches: 16 are not merged into master by ancestry (`b3/*`,
    `derisk/*`, `fd-b3-experiments`, `b3-discrete-theta-adjoint`; their
    work reached master as squash merges), and 38 are merged.

  **OI-113:** the file move is committed (`f4eeea41`). Of 34 relative
  Markdown links in `plans-and-findings/*.md`, 24 are broken, all because
  they point at repository-root files without `../`; all 24 are in one
  file.

## 2. Goal and definition of done

1. **The gate tooling is versioned in `scripts/gate/`** and runs from any
   checkout or worktree with no absolute path:
   - `run_suite.sh`, formerly `gate2.sh`; `rerun.sh`, formerly
     `gate_rerun.sh`; `compare.py`, formerly `gate_compare.py`;
     `runcap.py`;
   - `runcap.py` measures the child's process group explicitly and is
     checked on Linux and macOS;
   - a tool-equivalence check: `compare.py` on two existing result
     directories prints byte-identical output to the old `gate_compare.py`.
2. **The notebook tools are versioned:**
   - `scripts/nbscan.py` takes the pattern set as an argument (a JSON or
     Python file per phase) and keeps today's output format;
   - `scripts/nbsmoke.py` (decision D-4): a memory-capped execute-smoke
     that copies the listed notebooks to a temporary directory, runs
     `jupyter nbconvert --execute` on the copies, and reports each failing
     cell. It never writes into `docs/`.
3. **OI-060 fixed in the tests:** the four tests read the title, and the
   `kde` case expects "KDE HPD". No library change.
4. **OI-061 fixed by seeding** (decision D-1): no test that draws data
   through `Graph.sample` depends on unseeded Python `random`. Each
   formerly flaky test passes 10 of 10 runs in isolation.
5. **CI runs the broad suite** (OI-062, decision D-2):
   - a sharded job runs every test file under `-m "not slow"` through
     `scripts/gate/run_suite.sh` on Linux x64;
   - each shard takes at most ~35 min including the build;
   - the job fails on any failed test or unusable file;
   - the existing equivalence and CTest jobs stay unchanged.
6. **Housekeeping:**
   - OI-113: the 24 broken links are fixed, and a checker
     (`scripts/check_md_links.py`) reports zero broken relative links in
     `plans-and-findings/`, `OPEN-ITEMS.md`, `PROJECT-OVERVIEW.md` and
     `CLAUDE.md`;
   - OI-111: stale branches handled per decision D-3.
7. **No library behaviour change:**
   - `src/` is untouched;
   - the local suite gate against the new master baseline shows no new
     failures, except outcome changes caused by seeding. Each of those is
     listed, explained and either fixed or reported (§6).
8. The master plan's §5 rows for Plan A (DONE) and 0a are updated, and
   OI-060, 061, 062, 067, 111 and 113 are closed or updated in
   `OPEN-ITEMS.md`.

## 3. Decisions for the user

- **D-1, how to seed (OI-061).**
  - **(a) Recommended:** one autouse fixture in `tests/pytest/conftest.py`
    that, before each test, seeds Python `random` and `np.random` from a
    stable hash of the test's node id. It fixes the whole class, including
    future tests. Tests that seed themselves are unaffected, because they
    reseed after the fixture.

    Cost: every test that draws unseeded data now gets fixed data. A test
    that passes on most draws may fail on its fixed draw; Batch 0 measures
    this before any commit.
  - (b) Seed only the four known flaky tests (plus `random.seed` next to
    each `np.random.seed` before a `.sample` call). Minimal, but the class
    remains for every other test and every future one.
- **D-2, CI scope (OI-062).**
  - **(a) Recommended:**
    - Linux x64 only in 0a; the master plan's arm64 + x86 bit-identity
      gates belong to phase 1;
    - triggers as today (push to `master`/`stage*`, PRs, manual);
    - 4 shards balanced by recorded file durations, with
      `test_model_selection.py` (19 min) alone in one shard;
    - the job fails on any failure.
  - (b) As (a), plus macOS arm64. Its runners have 7 GB, below the 5.7 GB
    file plus overhead, so the heavy file would need its own handling.
  - (c) Nightly instead of per push.
- **D-3, stale branches (OI-111).**
  - **(a) Recommended:** for each of the 54 branches whose work is on
    master, create a tag `archive/<branch>` at its tip, then delete the
    branch. This is reversible (the tags keep every commit reachable) and
    uncluttered.

    Squash-merged branches are verified first by patch-id: the branch's
    cumulative diff against its merge base must match a master commit's
    diff. Any branch that fails this check is listed and kept.
  - (b) Delete without tags.
  - (c) Keep everything (OI-111 stays open).

  The five kept worktrees' branches are excluded in every option.
- **D-4, notebook execute-smoke.**
  - **(a) Recommended:** build `scripts/nbsmoke.py` in 0a, because 0b is
    the first phase that changes notebook-visible numbers and the master
    plan requires the smoke at every merge.
  - (b) Defer it to phase 1.

## 4. Pushing and CI validation

The assistant never pushes. A CI change can only be validated by a GitHub
run, so Batches 0 and 3 each end with **"user: push branch
`refactor/p0a-prerequisites`"**, followed by a manual `workflow_dispatch`
run. The assistant reads the results read-only with `gh run view`.

## 5. Batches

### Batch 0: baseline and de-risk (no change on master)

1. **New master baseline.** Run the OLD tools (`gate2.sh` from
   `.git/claude-scratch`, run from the main checkout, which is not
   isolated) on master `323e9b7f` into `.gate_master_p0a/`. This is the
   comparison point for 0a, and the post-Plan-A baseline every later
   phase builds on. Keep result directories outside worktrees, or copy
   them out before a worktree is removed: they are git-ignored, so
   removing the worktree deletes them (this happened to Plan A's raw gate
   data on 2026-11-27).
2. **Seeding effect (if D-1(a)).** Add the fixture in the worktree only
   and run the full local gate. Every test whose outcome differs from the
   baseline is listed with its file and cause. Rerun the four flaky tests
   10 times each.
3. **Linux de-risk.** A temporary `workflow_dispatch`-only workflow on the
   branch (the user pushes) runs the whole suite on Linux x64 in 4 shards
   with today's tools. It records:
   - Linux-only failures, which so far were never seen
     (cf. `project_mallocscribble_ci`);
   - per-file time and peak RSS;
   - whether `runcap`'s `ps -g` sees the child tree on Linux;
   - the build time with the pixi cache.

   Linux-only failures found here are registered in `OPEN-ITEMS.md`.
   0a's CI job may list them as known (strict `xfail` with an OI
   reference, approved by the user) rather than fix them: fixing library
   defects is out of scope here.
4. Record everything in `core-ssot-p0a-findings.md`, and revise the shard
   plan and Batches 1-4 from it.

### Batch 1: gate and notebook tooling into `scripts/` (OI-067)

- `scripts/gate/{run_suite.sh, rerun.sh, compare.py, runcap.py}`:
  - paths are resolved relative to the script; the cap and timeout become
    options; `--shard i/N` with a durations file
    (`scripts/gate/durations.json`, from Batch 0) for CI;
  - `runcap` uses `ps -o rss= -g` only after checking that the process
    group equals the pid, and falls back to walking `/proc` on Linux;
  - the output format is unchanged.
- `scripts/nbscan.py` with patterns as an argument; today's phase patterns
  move to `scripts/nbscan_patterns/core_ssot.py`.
- `scripts/nbsmoke.py` (D-4).
- `scripts/check_md_links.py`.
- A `scripts/README.md` section on the gate, and a pointer in `CLAUDE.md`
  ("Tests").
- **Gate:**
  - tool equivalence: the new `compare.py` and the old `gate_compare.py`
    give identical output on (`.gate_baseline`, `.gate_master_p0a`);
  - `run_suite.sh` on 3 files gives the same status lines as `gate2.sh`;
  - `nbscan.py` with the moved patterns reproduces
    `experiments/core_ssot/review5/nbscan.log` (regenerated on master);
  - `nbsmoke.py` on two small notebooks: one that runs, and one forced to
    fail on a read-only copy, which is reported.
- The old files in `.git/claude-scratch/` are left in place (unversioned;
  the user may delete them).

### Batch 2: test fixes (OI-060, OI-061)

- OI-060: the four `test_plot_ci.py` assertions read `ax.get_title()`; the
  `kde` case expects "KDE HPD"; `test_map_line_ends_at_map_estimate`
  asserts that the title starts with "MAP".
- OI-061 per D-1. The fixture's seed derivation:
  `int(hashlib.sha256(nodeid).hexdigest()[:8], 16)`. It is stable across
  runs and platforms, and differs per test.
- **Gate:**
  - the full local gate (`scripts/gate/run_suite.sh`) against
    `.gate_master_p0a`, with `compare.py`. Allowed differences: the four
    OI-060 tests passing, and the seeding outcome changes from Batch 0,
    each resolved;
  - the four flaky tests 10 of 10 in isolation;
  - the whole suite run twice gives the same pass/fail set, apart from
    OI-121, which belongs to 0b and is listed if it differs.

### Batch 3: CI broad-suite job (OI-062)

- New job `python-suite` in `native-tests.yml`:
  - a matrix of shards (D-2);
  - each shard runs `pixi run install-dev`, then
    `scripts/gate/run_suite.sh --shard i/N --cap-mb 12000`, then a step
    that fails on any failed test or unusable file;
  - the junit XML and logs are uploaded as artifacts.

  The existing jobs are unchanged. `concurrency` is kept.
- **Gate:**
  - a `workflow_dispatch` run on the pushed branch: every shard green, the
    longest shard ≤ 35 min, and peak RSS recorded;
  - a deliberately failing test committed temporarily on a throwaway
    commit makes the job fail. Reverted before merge; the user pushes both
    commits.

### Batch 4: housekeeping (OI-111, OI-113) and records

- OI-113: `check_md_links.py --fix-root` rewrites the 24 links; the
  checker then reports 0.
- OI-111 per D-3: the archive tags and branch deletion run from the main
  checkout after the merge. The list of branches and the patch-id evidence
  go in the findings first.
- The master plan's §5: Plan A → DONE (`fb4ba8b4`); 0a → DONE. Update
  `OPEN-ITEMS.md`.
- One Opus implementation review of the whole phase (Batches 1-4), not
  run alongside any test run.

## 6. Gate (whole phase)

- Local: `scripts/gate/run_suite.sh` + `compare.py` against
  `.gate_master_p0a`. No new failures beyond the listed and resolved
  seeding changes; the OI-060 tests now pass; `src/` diff empty
  (`git diff master -- src/` is empty).
- CI: the `python-suite` job green on the pushed branch.
- The implementation review signs off (blockers and majors fixed).
- Merge with `--no-ff` (user permission); the user pushes.

## 7. Risks

- **Seeding exposes fragile tests** (D-1(a)). A test that passed only on
  lucky draws now fails deterministically. Batch 0 measures this. Each
  case is fixed in the test (a tolerance or sample size justified by the
  test's own statistics) or reported to the user. A test is never
  silently re-seeded to a lucky value.
- **Linux-only failures** (uninitialised memory, `rand()` differences,
  OpenMP). Found in Batch 0, registered, and either strict-xfailed with
  the user's approval or fixed in a later phase.
- **CI cost and time.** 4 shards × ~25-35 min per push. The repository is
  public, so this is free, but slower merges.
- **Runner memory.** 16 GB against 5.7 GB peak per file, one file per
  process.
- **The gate becomes CI-dependent for merges.** The assistant cannot push,
  so each CI check costs a user action. Batches 0 and 3 are the only ones
  that need it.

## 8. Out of scope

- OI-121 (last-bit noise on the zero-inflated path): phase 0b.
- OI-063 (oversized test files): splitting `test_model_selection.py`
  would balance shards better, but it is a test refactor; noted for
  later.
- arm64/x86 bit-identity, ASan and TSan jobs: phase 1.
- The five worktrees the user kept.
- Any library defect found on Linux.
