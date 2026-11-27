# Refactor phase 0a: prerequisites (safety net)

**Status: v3, 2026-11-27.** Two review rounds have asked for changes, all
folded in (dispositions in §10):
- round 1 of v1 (`e5a038ad`): 1 blocker, 10 majors, 12 minors;
- round 2 of v2 (`a7aedd6c`): 0 blockers, 7 majors, 10 minors.

Reports: `experiments/core_ssot/p0a_review{1,2}/REPORT.md`. Six decisions
are open (§3). This is a sub-plan of
[core-engine-ssot-plan.md](core-engine-ssot-plan.md) v2.17, §5 row 0a:

> CI runs the broad suite (OI-062); gate tooling into `scripts/` (OI-067);
> the notebook scan script into `scripts/`; plot-test and flaky-test fixes
> (OI-060/061); commit, prune, push (OI-110/111/113).

Size S. **No library code changes** (`src/` untouched). Test data change
through seeding (§2, item 4). Everything else is tests, test
infrastructure, CI, scripts and housekeeping.

## 0. Copy-paste prompt for a fresh session

> Read `plans-and-findings/core-ssot-p0a-prerequisites-plan.md` in full
> (including §10 and `experiments/core_ssot/p0a_review*/REPORT.md`), then
> `plans-and-findings/core-ssot-p0a-findings.md`,
> `plans-and-findings/core-engine-ssot-plan.md` §4 and §5, `OPEN-ITEMS.md`
> (Priorities) and `CLAUDE.md`. Implement phase 0a batch by batch on branch
> `refactor/p0a-prerequisites` in a worktree, gating each batch (§6) before
> the next. Keep every gate result directory OUTSIDE worktrees. Memory-cap
> every run; one heavy run at a time; never run a reviewer alongside a test
> run; one Opus implementation review for the phase. Never edit notebooks.
> Never `git add -A`. The assistant may merge with `--no-ff` when the user
> permits it. It never pushes, never runs `gh workflow run`, and never
> takes any other GitHub write action: those steps are the user's (§4).

## 1. Facts this plan rests on

Measured or read on 2026-11-27, master `323e9b7f`. Corrected by review 1.

- **CI today.** `.github/workflows/native-tests.yml` has two jobs on
  `ubuntu-latest`:
  - native CTest with gcov;
  - `pytest -m equivalence`, after `pixi run install-dev`, which takes
    about 1.5 min in total.

  Triggers: push to `master`/`stage*`, PRs, and `workflow_dispatch`. A
  dispatched run on a branch uses THAT branch's version of the workflow
  file, but only for a workflow that already has `workflow_dispatch` on the
  default branch (this one does). The rest of the suite never runs in CI
  (OI-062). The repository is public, so standard runners apply: Linux x64
  with 4 vCPU and 16 GB; macOS arm64 with 7 GB.
- **The suite at the post-Plan-A baseline** (`/Users/kmt/phasic/.gate_master_p0a/`,
  findings §B0.1). The baseline was run in a clean detached worktree at
  `323e9b7f` with its own pixi environment; results were copied out.
  - 206 files; 202 exit 0; 1 exit 1 (`test_plot_ci.py`, OI-060); 3 exit 5
    (`test_mcmc.py`, `test_svgd.py`, `test_trace_recording.py`: no tests
    collected).
  - 76.5 min WALL time. The sum of pytest testcase times is 64.8 min;
    these are two different measures and are labelled as such everywhere.
  - Peak RSS: 6.0 GB (`test_svgd_divergence_robustness.py`).
  - `inference/test_model_selection.py` alone takes 16-19 min wall on the
    author's Mac.
  - Single tests run up to 344-376 s
    (`test_exposure_shifts_posterior_inverse_to_alpha`), against pytest's
    `--timeout=600` (pyproject addopts).
- **Gate tooling** (OI-067) is in `.git/claude-scratch/`, unversioned:
  `gate2.sh`, `gate_rerun.sh`, `gate_compare.py`, `runcap.py`. Problems:
  - `gate2.sh` and `gate_rerun.sh` call runcap by an absolute path;
  - worktree-isolated sessions may not run `.git/` paths;
  - results go to `$TREE/.gate_$TAG`, INSIDE the tree, behind an
    unguarded `rm -rf`. Git-ignored result directories are deleted with
    their worktree; Plan A's raw results were lost this way;
  - `find | sort` is locale-dependent;
  - **On macOS no memory rlimit applies at all.** On this Mac (Darwin
    27.2 arm64), lowering `RLIMIT_DATA`, `RLIMIT_AS` or `RLIMIT_RSS` fails
    (EINVAL / "current limit exceeds maximum limit"), even soft-only, and
    `ulimit -v` fails too. This was verified twice (`p0a_review2/rlimit_set_probe*`
    and a direct check by the main session). runcap swallows the error, so
    on macOS the only protection is its 0.5 s RSS poll, which a fast
    allocation can outrun;
  - on Linux, `RLIMIT_AS` is ENFORCED, and JAX/XLA, OpenMP and glibc arenas
    reserve gigabytes of virtual memory. `RLIMIT_DATA` on Linux 4.7 or
    later also counts private writable mappings and thread stacks
    (analysis, not measured). Either can raise spurious MemoryError,
    bad_alloc or thread failures;
  - the RSS watchdog and `killpg` miss descendants that start a new
    session (jupyter kernels do, `start_new_session=True`). A tree
    rebuilt from ppids also loses orphans, which are reparented to init or
    launchd.

  `ps -o rss= -g <pid>` is correct on both platforms after `setsid()`
  (process group on macOS, session on procps).
- **Notebooks:**
  - `experiments/core_ssot/review5/nbscan.py` has the patterns hard-coded;
  - notebooks read relative inputs: the `*_derived_counts.csv` files and
    the `.cpp` files next to them;
  - `skip-execution` cell tags are honoured by
    `scripts/docs-run-notebooks.sh` and the pyproject `test` task;
  - some cells fail today (e.g. untruncated GaussPriors, OI-092);
  - the user's main checkout holds 11 modified and 2 untracked notebooks
    that a worktree does not see;
  - `jupyter-nbconvert` is in the pixi environment.
- **OI-060.** Four failing tests in `inference/test_plot_ci.py` read
  `get_ylabel()`, but `plot_ci` sets `'Parameter value'` there. The text
  is in the title, `f'{line_label} and {level}% {ci_label}'`
  (`svgd.py:9022`), and the KDE label is "KDE HPD" (`:8968`). The library
  is right; the tests are wrong.
- **OI-061, seeding.**
  - `Graph.sample` and its five relatives reseed C `rand()` from Python's
    `random.randint` at every call. `set_c_seed` is called at
    `phasic_pybind.cpp:2161` (sample), `:2206` (sample_path), `:2284`
    (sample_path_conditioned), `:2355` (sample_discrete), `:2429`
    (sample_multivariate) and `:2521` (sample_multivariate_discrete).
  - Seeding `random` makes those draws repeat in-process
    (`p0a_review1/seed_probe.log`). Seeding `np.random` alone does not.
  - A naive fixture-setup hook is NOT deterministic. It would reseed
    before every function fixture, so a test body would run on its LAST
    fixture's seed (tests sharing `tmp_path` share a stream). Keying on
    `repr(param)` changes between runs, because object and function params
    embed memory addresses: 49 such parametrize sites in 25 files
    (`p0a_review2/hookprobe*.log`, `param_scan.log`).
  - Seeded draws on REWARD-TRANSFORMED graphs stay address-dependent until
    phase 0b fixes the edge order.
  - `pytest-timeout` (600 s, signal method) fails only the test; the file
    continues (`p0a_review2/timeout_probe.log`). Only runcap's file timeout
    or its memory kill marks a file KILLED.
  - `rand()` differs between glibc and Apple libc, so SEEDED DATA DIFFER
    BETWEEN PLATFORMS.
  - 29 test files call `.sample(`; 11 import `random`.
  - Unseeded draws also happen inside module-scoped fixtures:
    `inference/test_log_likelihood_zero_inflated.py:71-79`, and
    `inference/test_log_prob_unified_bit_identity.py:161-185`, the data of
    OI-121's flaky test.
  - Two files seed `np.random` at import
    (`test_graph_rewards.py:11`, `test_graph_discretize.py:12`).
  - The library's unseeded fallbacks use `np.random` (`mcmc.py:235`,
    `svgd.py:6028`).
  - There is no xdist, hypothesis or randomly plugin.
  - The 1-D-reward fit path is not reproducible run to run (OI-022 and
    OI-015, phase 0b), so a test on it may stay non-deterministic after
    seeding.
- **Housekeeping.**
  - OI-110 is closed.
  - OI-111: 55 local branches. The deletion candidates are 48: 32 merged
    by ancestry and 16 squash-merged. Excluded: master, any working
    branch, and the five kept worktrees' branches. The patch-id check
    matches 15 of the 16 squash-merged branches to a master commit;
    `derisk/batchH-final-epoch` has no match and is kept.
  - About 26 stale `origin/*` branches exist on GitHub; they are out of
    scope (a remote write, the user's).
  - OI-113: broken relative links:
    - 24 in `plans-and-findings/exact-fd-atlas-SUMMARY.md` (missing
      `../`);
    - 9 in `OPEN-ITEMS.md` into `.git/claude-scratch/`. They work only in
      the main checkout, because in a worktree `.git` is a file;
    - 5 in `PROJECT-OVERVIEW.md` (4 to `tmp.md`, 1 to the untracked
      `docs/pages/tutorial/test.py`).

    Total 38 in a worktree. In the main checkout only 24 show as broken,
    because the scratch targets exist there untracked
    (`p0a_review2/linkcount_rerun.log`).
  - **CI concurrency:** `native-tests.yml` uses
    `concurrency: native-tests-${{ github.ref }}` with
    `cancel-in-progress: true`, so two dispatches on one ref cancel each
    other. Matrix jobs default to `fail-fast: true`.
  - **Notebooks:** all 45 with a kernelspec name `python3`. Four have no
    cell ids (nbformat 4.2 and 4.4). `tutorial/model-hub.ipynb` deletes
    cache files and pulls from the network. The popgen `.cpp` files include
    `../../../phasic/api/...`. `getting_started.ipynb` sits directly in
    `docs/pages/`.

## 2. Goal and definition of done

1. **Gate tooling versioned in `scripts/gate/`:** `run_suite.sh`,
   `rerun.sh`, `compare.py`, `runcap.py`.
   - Paths resolve relative to the script. `--out DIR` is required. The
     tool refuses a path inside a LINKED worktree (from `git worktree
     list`, minus the main checkout), so `/Users/kmt/phasic/.gate_*` stays
     valid. The `rm -rf` runs only on a directory that carries the tool's
     own marker file.
   - `LC_ALL=C` throughout.
   - `--shard i/N --durations FILE`. The file list comes from
     `git ls-files 'tests/pytest/**/test_*.py'` (tracked files only).
     Files missing from the durations file are assigned too, never
     dropped. The aggregate CI job (§2.5) asserts that the shards' union
     equals that git list.
   - runcap:
     - tries `RLIMIT_DATA` only (no `RLIMIT_AS`), checks `getrlimit`
       afterwards, and prints `[runcap] rlimit not applied` when the limit
       did not take (always, on this Mac);
     - on Linux sets `prctl(PR_SET_CHILD_SUBREAPER)`, so orphans stay its
       descendants;
     - keeps a set of every descendant pid ever seen, by ppid scan with
       `ps -A -o pid=,ppid=,rss=,vsz=,lstart=`, keyed by pid and start
       time, including new-session children. It measures them all, and on
       a kill sends SIGSTOP to all of them, then SIGKILL;
     - records peak RSS and VSZ. The final `[runcap]` line gains VSZ, the
       only intended output change besides renamed tool names in hint
       text.
2. **Notebook tools:**
   - `scripts/nbscan.py`: `--src ROOT`, and patterns from a file
     (`scripts/nbscan_patterns/core_ssot.py`).
   - `scripts/nbsmoke.py`:
     - `--src ROOT` names where the NOTEBOOK FILES come from: a worktree,
       or the user's main checkout. It never writes under `--src`;
     - `--env PYTHON` names the LIBRARY under test, i.e. the interpreter of
       an environment with phasic installed. The kernel is pinned to that
       interpreter through a temporary kernelspec passed as `kernel_name`,
       never a user-level `python3` kernelspec;
     - `--baseline-env PYTHON` reruns the SAME notebook copies with
       master's library, from a master build in a detached worktree. Only
       cells that fail with the candidate but not with the baseline are
       reported as new;
     - **isolation:** each run gets its own temporary `HOME` and
       `PHASIC_CACHE_DIR` (both, because not every path honours the
       variable, OI-024), so the user's caches are never read or changed.
       Notebooks that need the network are skipped by a committed list
       (today `tutorial/model-hub.ipynb`);
     - **copies:** the notebook's PARENT directory is copied, with cwd
       inside the copy. For a notebook directly in `docs/pages/`, only it
       and its sibling data files are copied. Includes that climb out of
       the copy (popgen `.cpp`, `../../../phasic/api`) resolve through a
       temporary symlink tree that mirrors the source layout;
     - honours `skip-execution` tags with `TagRemovePreprocessor`;
     - cells are keyed by cell id, or by a hash of their source where ids
       are missing, never by index;
     - runs under runcap's descendant-tree watchdog, so kernels are
       measured and killed.
3. **OI-060:** the four tests assert the exact titles: "MAP and 95% HPD",
   "MAP and 95% KDE HPD", "MAP and 95% CI", and a title starting "MAP".
   No library change.
4. **OI-061, seeding (D-1):**
   - a `pytest_fixture_setup` hookwrapper, for fixtures of EVERY scope:
     - saves the `random` and `np.random` state;
     - seeds both from `crc32` of (fixture baseid, argname,
       `request.param_index`). Never `repr(param)`, never `hash()`;
     - runs the fixture;
     - RESTORES the saved state, so fixture seeding never leaks into
       another fixture or into the test body;
   - a `pytest_runtest_call` hookwrapper seeds both from `crc32` of the
     node id immediately before the test BODY. This is not an autouse
     fixture, so the fixture order cannot change the body's stream;
   - `PHASIC_TEST_SEED_OFFSET` (default 0) shifts every seed, for seed
     sweeps;
   - `PHASIC_TEST_SEEDING=0` disables seeding (for the measurements);
   - checkable: a generated listing (`scripts/list_sample_sites.py`) of
     every `.sample*(` call site in `tests/`, with what seeds it. Prior
     `.sample` calls are classified separately, and calls on
     reward-transformed graphs are flagged "0b-dependent";
   - gates for the design itself:
     - two tests using the same fixture (`tmp_path`) get DIFFERENT body
       streams;
     - a test parametrized over objects or functions gets the same stream
       in two separate processes;
     - a fixture's draw does not change when an unrelated fixture is added
       to the test.
   - **Acceptance for the flaky tests:**
     - a seed sweep (offsets 0..19) records each formerly flaky test's
       pass rate, on macOS locally and on Linux through the dispatch's
       `sweep` mode (§4);
     - a test below 19/20 gets a statistically justified fix (tolerance or
       sample size argued from the test's own statistics) or is reported
       to the user;
     - determinism, on macOS: the same outcome in 5 runs of the test's
       whole FILE and in 5 isolated runs of the test.
   - A test on a path that OI-022/015 makes non-reproducible may stay
     non-deterministic. It is listed for phase 0b, not counted against 0a.
   - OI-121's module fixture is seeded here. Whatever residual last-bit
     difference remains is re-measured and handed to 0b.
5. **CI (OI-062, D-2):**
   - a `python-suite` job runs every test file under `-m "not slow"`
     through `scripts/gate/run_suite.sh`, in N shards on Linux x64;
   - N, the shard assignment and any per-test timeout handling are
     OUTPUTS of the Linux de-risk (Batch 2), not fixed now;
   - matrix with `fail-fast: false`. Each shard uploads its result
     directory with `if: always()`, under the unique name
     `suite-<mode>-s<seeding>-shard<i>`;
   - an aggregate job (`needs:` the matrix, `if: always()`):
     - downloads every shard;
     - checks each shard's DONE marker, so a shard that was cancelled or
       never ran fails the job;
     - checks that the union of the shards equals the git list;
     - fails the job on any failed or errored test, any killed or
       timed-out file, or any file with no usable result. Exit 5 counts as
       OK only for the files named in a committed list (today three).

     In `derisk` and `sweep` modes it records and summarises the results
     without failing;
   - the existing CTest and equivalence jobs are unchanged. They also run
     on every dispatch;
   - concurrency: dispatched runs use the group key
     `${{ github.event_name == 'workflow_dispatch' && github.run_id || github.ref }}`,
     so dispatches never cancel one another.
6. **Housekeeping:**
   - `scripts/check_md_links.py` resolves each link from the LINKING
     file's directory, and counts a target as present only if it is
     git-tracked (or a directory containing tracked files). Its verdict is
     therefore the same in the main checkout and in a worktree (38 broken
     before the fixes). It reports 0 broken relative links in
     `plans-and-findings/`, `OPEN-ITEMS.md`, `PROJECT-OVERVIEW.md` and
     `CLAUDE.md` after the fixes:
     - the 24 atlas links get `../`;
     - the 9 OI-067 links are repointed to `scripts/gate/`;
     - the 5 scratch links in PROJECT-OVERVIEW become plain text (decision
       D-5).
   - OI-111 per D-3.
7. **No library code change:** `git diff master -- src/` is empty. The
   local gate against `.gate_master_p0a` shows no new failures except
   seeding outcome changes, each listed and resolved (§6).
8. **Records:** master plan §5: 0a DONE. `OPEN-ITEMS.md`:
   - OI-060, 061, 062, 067 and 113 closed or updated;
   - OI-110 closed: its row still says "94 commits ... not pushed";
   - OI-111 updated, not closed: 5 worktrees remain and
     `derisk/batchH-final-epoch` is kept; OI-121 re-scoped; Linux-only
   failures registered. A note for the phase-0b sub-plan: under seeding,
   the fixed data of tests on reward-transformed graphs change when 0b
   fixes the edge order.

## 3. Decisions for the user

The reviewer agreed with every recommendation, with the conditions now in
§2.

- **D-1, seeding:**
  - **(a) recommended:** seed every fixture and test (§2.4);
  - (b) seed only the known flaky tests and fixtures.
- **D-2, CI:**
  - **(a) recommended:** Linux x64, on every push and PR, failing on any
    failure; the shard count comes from Batch 2;
  - (b) also macOS arm64 (7 GB runners, tight for the 6 GB file);
  - (c) nightly only.
- **D-3, stale branches:**
  - **(a) recommended.** The candidate list is RECOMPUTED when it runs:
    branches merged by ancestry plus squash-merged branches that pass the
    patch-id check (48 on 2026-11-27). Excluded: master, any branch
    checked out in a worktree, and branches without a patch-id match. For
    each candidate:
    - create a LOCAL tag `archive/<branch>` at its tip;
    - verify that the tag equals the tip;
    - delete the branch, with `git branch -D` (squash-merged branches
      fail `-d`).

    Tags are never pushed with `--tags`. (There are no existing
    `archive/*` tags and no ref-name collisions; verified.)
  - (b) delete without tags;
  - (c) keep everything.
- **D-4, notebook execute-smoke:**
  - **(a) recommended:** build `nbsmoke.py` in 0a, with the §2.2 design;
  - (b) defer it to just before 0b's merge.
- **D-6 (new), timeout policy.** A test above ~450 s on the Linux runner
  can be handled two ways:
  - **(a) recommended:** a file-level `pytest.mark.timeout` with a reason;
    the test still runs everywhere;
  - (b) move it to `slow`. It then disappears from CI and from the local
    gates, so `compare.py` must be told it was moved.

  Decided before Batch 2 reports, so that Batches 3 and 4 know which
  changes are allowed.
- **D-5 (new), scratch links in `PROJECT-OVERVIEW.md`** (4× `tmp.md`, 1×
  the untracked `docs/pages/tutorial/test.py`):
  - **(a) recommended:** turn them into plain text (no link), wording
    kept;
  - (b) remove the sentences.

## 4. Pushing and GitHub actions (the user's)

The assistant never pushes and never runs `gh workflow run`. Three steps
need the user:

1. **Batch 2, Linux de-risk:**
   - push branch `refactor/p0a-prerequisites`;
   - ONE dispatch:
     `gh workflow run native-tests.yml --ref refactor/p0a-prerequisites -f mode=derisk`.
     The matrix covers seeding {0, 1} × shards;
   - then ONE sweep dispatch, `-f mode=sweep`: offsets 0..19 × the named
     flaky tests, as a matrix.
   - **Untested assumption:** that GitHub validates dispatch inputs
     against the `--ref` version of the file. If it answers HTTP 422, the
     fallback is a minimal commit to master that only declares the inputs
     (dispatch-only, inert on push), merged with the user's permission.
2. **Batch 4, check-step cases, on a THROWAWAY branch
   `ci-probe/p0a`.** It is never merged, so no deliberately failing commit
   reaches master; the separate ref also avoids cancellation. Four cycles,
   each a push of one commit, then a dispatch with `-f mode=suite`, then a
   wait for the result:
   1. a failing test: the job fails;
   2. a test file ending in `os._exit(5)`, not on the allow-list: the job
      fails;
   3. a file whose test kills its own process (`os.kill(os.getpid(),
      SIGKILL)`): the file is marked unusable or killed and the job fails.
      A second test in the same commit runs `run_suite.sh` with a short
      `--file-timeout` on one sleeping file, which is marked KILLED.
      pytest-timeout alone only fails the test (§1);
   4. a new test file absent from `durations.json`: it runs in some shard,
      and the union check passes.
3. **After the merge:** push master. Delete `ci-probe/p0a` on GitHub if it
   was pushed there.

The assistant prepares each command, then reads results with read-only
`gh run view` / `gh run download`.

## 5. Batches

### Batch 0: local measurements (macOS; no commit to master)

1. **DONE:** the post-Plan-A baseline `.gate_master_p0a`
   ([findings](core-ssot-p0a-findings.md) §B0.1).
2. **Seeding effect, in a worktree, with the §2.4 seeding code
   uncommitted:**
   - the full local gate with seeding on, against `.gate_master_p0a`:
     list every outcome change with its file and cause;
   - the module-seeded files (`test_graph_rewards.py`,
     `test_graph_discretize.py`) are expected changes, listed;
   - a seed sweep of 20 offsets on the formerly flaky tests, OI-121's
     test, and any test whose outcome changed.
3. Record in the findings; revise the shard plan and Batches 1-4 from it.

### Batch 1: tooling (OI-067), seeding code (opt-in), notebook tools

- `scripts/gate/*` per §2.1. `scripts/README.md` is created with a gate
  section; `CLAUDE.md` ("Tests") points to it.
- The seeding code (§2.4) is committed with `PHASIC_TEST_SEEDING`
  defaulting to **0** (off), so the suite's behaviour is unchanged until
  Batch 3.
- `scripts/nbscan.py`, `scripts/nbscan_patterns/core_ssot.py`,
  `scripts/nbsmoke.py`, `scripts/check_md_links.py`,
  `scripts/list_sample_sites.py`.
- **Gate:**
  - **Tool equivalence.** Two parts:
    - synthetic result directories exercise every PASS and FAIL branch of
      `compare.py` (regression, disappeared test, undeclared new file,
      unusable on one side or both, missing DONE, exit-5 file) and match
      the old `gate_compare.py` line for line, apart from the renamed
      hint text;
    - `run_suite.sh` and `gate2.sh` on 5 files give the same status lines
      apart from timings.
  - **runcap:**
    - a child that forks a new-session grandchild allocating past the cap
      is KILLED by the watchdog;
    - an orphaned grandchild, whose parent exits first, is still killed;
    - on this Mac the "rlimit not applied" line is printed;
    - `--out` refuses a linked-worktree path, and the `rm -rf` refuses a
      directory without the marker.

    The JAX-under-`RLIMIT_DATA` check is a Linux step in Batch 2.
  - **nbscan** reproduces `review5/nbscan.log` (regenerated on master).
  - **nbsmoke:**
    - one passing notebook;
    - one whose copy is forced to fail, reported as a new failure;
    - a pre-existing failing cell, failing with both libraries, is
      reported as "also with the baseline library";
    - a kernel exceeding the cap is killed;
    - a notebook without cell ids diffs correctly after a cell is
      inserted;
    - the user's `~/.phasic_cache` is untouched (checksum of its listing
      before and after);
    - nothing is written under `--src`, checked by `git status` and mtimes.
  - **Seeding design** (§2.4): the three design gates.
  - **Seeding switch:** with `PHASIC_TEST_SEEDING=0`, a subset (the 29
    files that sample, plus the seeding test file) gives the same outcomes
    as `.gate_master_p0a`. The listed OI-061 tests may flip; each flip is
    rerun 3 times, and the flip must be unseeded noise. With the switch on
    1, the subset's outcomes equal Batch 0.2's.
  - **Shards:** the union of `--shard i/N` equals the file list for
    N in {1, 3, 4, 7}.
  - `check_md_links.py` reports exactly the 38 known broken links before
    the fixes.

### Batch 2: Linux de-risk (needs the user's push and dispatch)

- `native-tests.yml` on the branch gains:
  - `workflow_dispatch` inputs `mode` (`derisk`, `sweep`, `suite`);
  - the matrix job `python-suite` (seeding × shard, `fail-fast: false`);
  - the aggregate job;
  - the dispatch-aware concurrency key (§2.5).

  In this batch the new jobs run only on dispatch. Provisional N = 6, from
  the macOS durations.
- **Explicit Linux probe steps:**
  - runcap's watchdog kills a new-session and an orphaned allocator;
  - a JAX import plus one SVGD step runs under `RLIMIT_DATA` 12 GB;
  - every Linux-only MemoryError, bad_alloc or thread-creation failure is
    rerun WITHOUT the rlimit before it is registered, because those can
    be caused by the cap itself.
- **Recorded from both runs:**
  - Linux-only failures;
  - outcome differences with seeding on (glibc `rand()`);
  - per-file wall time and peak RSS and VSZ;
  - per-test durations against the 600 s timeout;
  - whether runcap's tree watchdog works on Linux;
  - build time.
- **From these:**
  - N and the shard assignment, from Linux durations
    (`scripts/gate/durations.json`);
  - the timeout policy, per decision D-6;
  - Linux-only failures, registered in `OPEN-ITEMS.md`:
    - deterministic ones (reproduced 3 of 3) may carry
      `xfail(strict=True, condition=sys.platform.startswith('linux'))`
      with the OI number, approved by the user;
    - non-deterministic ones are NOT strict-xfailed. They are reported
      for a decision: an un-strict xfail with a reason, or a fix in a
      later phase.

  Fixing library defects is out of scope.

### Batch 3: test fixes (OI-060, OI-061)

- OI-060 per §2.3.
- Seeding switched ON by default (`PHASIC_TEST_SEEDING` defaults to 1).
- Every seeding outcome change from Batches 0.2 and 2 is resolved: a
  statistically justified test fix, or a listed report.
- **Gate:**
  - the full local gate against `.gate_master_p0a`. Allowed changes: the
    4 OI-060 tests now pass, and the listed seeding changes;
  - seed-sweep pass rates as in §2.4;
  - determinism: 5 file runs and 5 isolated runs (§2.4);
  - the seeding design gates (§2.4) still pass;
  - OI-121 re-measured;
  - `list_sample_sites.py` shows no unseeded call site.

### Batch 4: CI job, housekeeping, records

- The `python-suite` job runs on push, PR and dispatch, with Batch 2's N
  and durations. Its final check step is per §2.5, with the exit-5
  allow-list committed.
- **Gate (user push and dispatch, §4):**
  - a `suite` dispatch on the branch tip is green;
  - the four check-step cases on the throwaway branch `ci-probe/p0a`
    behave as §4.2 states. Nothing from that branch is merged.
- OI-113 per §2.6 and D-5.
- **OI-111 per D-3**, run from the main checkout after the merge. The
  branch list, the patch-id evidence and the tag-equals-tip checks go to
  the findings first.
- Records per §2.8.
- One Opus implementation review of the whole phase, not alongside any
  test run.

## 6. Gate (whole phase)

- Local: `scripts/gate/run_suite.sh` + `compare.py` against
  `.gate_master_p0a`, with nothing beyond the listed and resolved seeding
  changes; the OI-060 tests now pass; the `src/` diff is empty.
- CI: `python-suite` green on the branch, including the check-step cases.
- The implementation review signs off: no blocker or major left open.
- Merge with `--no-ff`, with the user's permission; the user pushes.

## 7. Risks

- **Seeding fixes a draw on which a test fails, or hides a defect.**
  Mitigated by the seed sweeps on both platforms (§2.4). A test is never
  re-seeded to a lucky value.
- **Platform-specific data:** a test passes on macOS and fails on Linux
  for the same seed. Recorded in Batch 2 and resolved in Batch 3.
- **Linux-only failures** (uninitialised memory, `rand()`, OpenMP).
  Registered, and handled per Batch 2 (strict xfail only when
  deterministic).
- **CI time and cost:** N shards × ~20-30 min per push. The repository is
  public, so the runners are free.
- **Runner memory:** 16 GB against a 6.0 GB file peak, one file per
  process. Batch 2 measures RSS and VSZ.
- **No hard memory cap on macOS** (§1). Local runs depend on runcap's RSS
  poll; budgets stay conservative, and only one heavy run happens at a
  time.
- **Dispatch input validation** (§4.1): if GitHub rejects the branch's
  inputs, a small master commit comes first.
- **User actions needed:** Batches 2 and 4 each need pushes and
  dispatches (§4).
- **0b interaction:** under seeding, the fixed data on reward-transformed
  graphs change when 0b fixes the edge order. Noted for the 0b sub-plan.

## 8. Out of scope

- Library defects found on Linux (registered only).
- OI-121's residual last-bit noise, if any remains after seeding: phase 0b.
- OI-063: splitting the 19-min file.
- arm64/x86 bit identity, ASan and TSan: phase 1.
- The five kept worktrees and their branches.
- `origin/*` branch cleanup (a remote write, the user's).

## 9. Reproduce

Commands are added per batch in the findings.

## 10. Review dispositions

### Round 1 (Opus, v1 at `e5a038ad`): CHANGES REQUIRED

- **B1** (the Linux de-risk cannot run):
  - the de-risk becomes a dispatch-only job in `native-tests.yml` on the
    branch, run by the user (§4);
  - the tooling move comes BEFORE it (Batch 1 → Batch 2).
- **M1** (wider-scope fixtures) → a `pytest_fixture_setup` hookwrapper;
  module-seeded files listed; a sample-site listing (§2.4).
- **M2** (OI-121; OI-022/015) → OI-121's fixture seeded in 0a, with the
  residual re-measured; the reward-path caveat stated (§2.4, §8).
- **M3** (platform `rand()`) → seeding measured on Linux in Batch 2 (§1,
  §7).
- **M4** (10/10 is vacuous) → seed sweeps; determinism checked in-suite
  and isolated (§2.4).
- **M5** (runcap) → `RLIMIT_DATA` only; a descendant-tree watchdog; VSZ
  recorded (§2.1, Batch 1 gate).
- **M6** (nbsmoke) → the full design in §2.2: tree watchdog, whole section
  copies, tags honoured, master baseline diff, `--src`.
- **M7** (timings fixed in advance) → N and the timeout policy come from
  Batch 2.
- **M8** (silent omission; untested check step) → a union assertion, and
  check-step tests for failed, killed and exit-5 files (§2.5, Batch 4).
- **M9** (the failing-commit check never runs) → explicit dispatch per
  commit (§4.2).
- **M10** (link checker target) → root-relative resolution, the extra
  links fixed, and D-5.
- **Minors:**
  - 1: figures corrected, wall vs test-time sums labelled;
  - 2: six call sites;
  - 3: counts 29 and 11;
  - 4: 48 candidates, exclusions, `origin/*` scope, tag checks, local
    tags;
  - 5: synthetic equivalence directories, timings excepted;
  - 6: `--out` outside the tree, guarded `rm -rf`;
  - 7: `LC_ALL=C`;
  - 8: the baseline location reconciled;
  - 9: strict xfail only when deterministic and platform-conditioned;
  - 10: exact titles;
  - 11: README created;
  - 12: the 0b note.

### Round 2 (Opus, v2 at `a7aedd6c`): CHANGES REQUIRED

- **M-A** (seeding keyed by the last fixture; repr with addresses) →
  fixture seeding keyed on (baseid, argname, param_index) with crc32 and
  state save/restore; the test body seeded in `pytest_runtest_call`; three
  design gates (§1, §2.4).
- **M-B** (dispatches cancel each other) → one dispatch with a matrix,
  and a dispatch-aware concurrency key (§2.5, §4.1).
- **M-C** (no Linux sweep) → `mode=sweep` dispatch (§2.4, §4.1).
- **M-D** (no rlimit on macOS, verified; orphans) → "rlimit not applied"
  reporting, subreaper, a seen-pid set, STOP-then-KILL, Linux-only probe
  steps, reruns without the rlimit (§1, §2.1, Batches 1-2).
- **M-E** (nbsmoke library, baseline, isolation, cell keys, sections) →
  `--env` and `--baseline-env` with a pinned kernelspec; per-run HOME and
  cache; a network skip list; cell-id or source-hash keys; parent-directory
  copies plus a symlink tree (§2.2).
- **M-F** (the killed case was impossible) → a SIGKILL test and a short
  `--file-timeout` case (§4.2).
- **M-G** (fail-fast, artifact names, aggregation, tautological union) →
  `fail-fast: false`, unique uploads, an aggregate job with DONE checks,
  the union against `git ls-files` (§2.1, §2.5).
- **Minors:**
  - 1: links resolved from the linking file, tracked targets only;
  - 2: refuse linked worktrees only, plus gates;
  - 3: the throwaway `ci-probe/p0a` branch, four cycles listed;
  - 4: "5 of 5" defined; the switch gate reduced to a subset, with
    OI-061 flips allowed after reruns;
  - 5: `-D`, list recomputed at run time, worktree branches excluded;
  - 6: decision D-6, made before Batch 2;
  - 7: OI-110 and OI-111 records;
  - 8: VSZ output change named; Linux probe steps;
  - 9: prior and reward-transform classification;
  - 10: the dispatch fallback stated; the other jobs run on dispatch.
