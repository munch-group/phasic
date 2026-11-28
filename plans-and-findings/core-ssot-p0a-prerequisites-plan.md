# Refactor phase 0a: prerequisites (safety net)

**Status: v8, 2026-11-28. SIGNED OFF.**
- Review round 6 found no blocker and no major, which ended the series
  under the user's stopping rule.
- At the user's request, two INDEPENDENT parallel reviews of v7 followed:
  7a (implementability) and 7b (CI, gates and scope). Both SIGNED OFF with
  no blocker and no major.
- All minors of rounds 6, 7a and 7b are folded in. Binding implementation
  details are collected in §11.

Earlier rounds asked for changes,
all folded in (dispositions in §10):
- round 1 of v1 (`e5a038ad`): 1 blocker, 10 majors, 12 minors;
- round 2 of v2 (`a7aedd6c`): 0 blockers, 7 majors, 10 minors;
- round 3 of v3 (`468c5236`): 0 blockers, 2 majors, 10 minors;
- round 4 of v4 (`853daed4`): 0 blockers, 3 majors, 9 minors;
- round 5 of v5 (`00efffe6`): 0 blockers, 2 majors, 8 minors;
- round 6 of v6 (`671508ab`): SIGN-OFF, 7 minors;
- independent reviews 7a and 7b of v7 (`ea4f8d19`): both SIGN-OFF, 10 and
  8 minors.

Reports: `experiments/core_ssot/p0a_review{1,2,3,4,5,6,7a,7b}/REPORT.md`. All six decisions were DECIDED by the user on 2026-11-28, each as recommended (option (a), §3). This is a sub-plan of
[core-engine-ssot-plan.md](core-engine-ssot-plan.md) v2.17, §5 row 0a:

> CI runs the broad suite (OI-062); gate tooling into `scripts/` (OI-067);
> the notebook scan script into `scripts/`; plot-test and flaky-test fixes
> (OI-060/061); commit, prune, push (OI-110/111/113).

Size M (relabelled from S by the user on 2026-11-28, after review round 6). **No library code changes** (`src/` untouched). Test data change
through seeding (§2, item 4). Everything else is tests, test
infrastructure, CI, scripts and housekeeping.

## 0. Copy-paste prompt for a fresh session

> Read `plans-and-findings/core-ssot-p0a-prerequisites-plan.md` in full
> (including §10 and `experiments/core_ssot/p0a_review*/REPORT.md`), then
> `plans-and-findings/core-ssot-p0a-findings.md`,
> `plans-and-findings/core-engine-ssot-plan.md` §4 and §5, `OPEN-ITEMS.md`
> (Priorities) and `CLAUDE.md`. This plan, its findings and its review
> reports live on branch `worktree-plan-p0a-prerequisites` (based on
> `fb4ba8b4`) until the user signs the plan off and permits merging it into
> master. Branch from master only AFTER that merge; until then, branch from
> the plan branch. Implement phase 0a batch by batch on branch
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
  - Files calling a sampler:
    - 29 `.py` files under `tests/pytest` call `.sample(`; 26 of them are
      `test_*.py`;
    - 31 files call any of the six samplers (`.sample*(`), and all six
      reseed C `rand()`.

    11 files import `random`.
  - Unseeded draws also happen inside module-scoped fixtures:
    `inference/test_log_likelihood_zero_inflated.py:71-79`, and
    `inference/test_log_prob_unified_bit_identity.py:161-185`, the data of
    OI-121's flaky test.
  - Two files seed `np.random` at import
    (`test_graph_rewards.py:11`, `test_graph_discretize.py:12`).
  - Eight files seed inside module fixtures, and those seeds used to leak
    into the next test body in file order:
    - `test_epoch_model`, `test_hpd_naming`, `test_lrt_at`, `test_plot_ci`;
    - `test_svgd_exact_grad_kwarg`, `test_svgd_exact_final_grad_kwarg`;
    - `test_gamma_prior`, `test_gauss_prior_truncation`.

    (`p0a_review3/seed_in_fixture_scan.log`.) No autouse or `setup_*`
    seeder exists. unittest `setUp` runs inside the test call, so the body
    seeding does not override it.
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
    - 10 in `OPEN-ITEMS.md` into `.git` (9 into `.git/claude-scratch/`,
      1 bare `](.git)`). They work only in the main checkout, because in a
      worktree `.git` is a file;
    - 5 in `PROJECT-OVERVIEW.md` (4 to `tmp.md`, 1 to the untracked
      `docs/pages/tutorial/test.py`).

    Total 39 in a worktree, counted with the tracked-target rule
    (`p0a_review3/linkcheck_v3rule.log`). In the main checkout only 24
    show as broken,
    because the scratch targets exist there untracked
    (`p0a_review2/linkcount_rerun.log`).
  - **CI concurrency:** `native-tests.yml` uses
    `concurrency: native-tests-${{ github.ref }}` with
    `cancel-in-progress: true`, so two dispatches on one ref cancel each
    other. Matrix jobs default to `fail-fast: true`.
  - **Notebooks:**
    - 57 tracked notebooks under `docs/pages/`: 52 with kernelspec
      `python3`, and 5 vignettes with none;
    - 6 have no cell ids;
    - only `tutorial/model-hub.ipynb` uses the network (`pull_cache`). It
      also deletes cache files;
    - no notebook loads the popgen `.cpp` files. phasic's JIT includes
      resolve through the INSTALLED package (`__init__.py:1226-1231`), not
      the source layout;
    - two notebooks read untracked `../` data, so those cells fail on both
      sides;
    - `getting_started.ipynb` sits directly in `docs/pages/`;
    - nbclient's default per-cell timeout is none.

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
     `git ls-files ':(glob)tests/pytest/**/test_*.py'` (tracked files
     only).
     - The `:(glob)` magic is REQUIRED: without it `**/` needs at least one
       more directory level, and the list shrinks to 55 of 206 files
       (verified).
     - Files missing from the durations file are assigned too, never
       dropped.
     - **Collection cross-check (not circular).** A small plugin,
       `scripts/gate/collect_files.py`, run as
       `PYTHONPATH=scripts/gate pytest --collect-only -p collect_files tests/pytest`.
       `scripts/gate` is not on `sys.path` otherwise; this was measured,
       `p0a_review5/probe1.log`. From `pytest_collectreport` it writes three
       sets:
       - **collected:** module reports with at least one result. This is
         NOT `session.items`, which `-m` filters: an all-slow file still
         counts as collected;
       - **module-skipped:** module reports with outcome `skipped`
         (`importorskip`, `pytest.skip(allow_module_level=True)`);
       - **errored:** module reports with outcome `failed`.

       The check is: git list == collected ∪ module-skipped ∪ the exit-5
       allow-list, with no errored files. `--collect-only -q` alone cannot
       do this, because it prints nothing for a file with zero tests or a
       module-level skip. Today 203 files are collected: the 202 exit-0
       files plus the 1 exit-1 file of `.gate_master_p0a`. The 3 exit-5
       files are the rest. Collection imports phasic, so the plugin runs in
       a job that has the build. Every shard has one; shard 1 is chosen
       arbitrarily. It uploads its three lists for the aggregate.
     - **Module skips.** In CI every `importorskip` dependency is present
       (cppimport, shapely and jupyter_client in the linux-64 pixi lock;
       `toy_model` is a test helper), so a module-skipped file there is a
       FAILURE with the reason `module-skipped: <file>`. A module skip
       exits 5 in a per-file run (measured), and would otherwise be
       misreported as `exit5-not-allowed`. Locally, module-skipped files
       are reported and accepted. A future all-slow file exits 5 under
       `-m "not slow"` and fails CI unless it is added to the exit-5
       allow-list.
   - **File timeouts.** `run_suite.sh --file-timeout SECONDS` sets
     runcap's per-file wall-clock limit: 3000 s locally, as today, and
     2400 s in CI (Batch 2 may revise it). A committed file,
     `scripts/gate/file_timeouts.txt`, with lines `<test file> <seconds>`,
     overrides it per file. A file that hits its limit is KILLED by runcap
     and reported as `killed:`.
   - runcap:
     - tries `RLIMIT_DATA` only (no `RLIMIT_AS`), checks `getrlimit`
       afterwards, and prints `[runcap] rlimit not applied` when the limit
       did not take (always, on this Mac);
     - on Linux sets `prctl(PR_SET_CHILD_SUBREAPER)`, so orphans stay its
       descendants;
     - keeps a set of every descendant pid ever seen, by ppid scan with
       `ps -A -o pid=,ppid=,rss=,vsz=,lstart=`. `ps` runs with `LC_ALL=C`,
       because `lstart` is locale-dependent, and each line is split with
       `maxsplit=4`. Pids are keyed by pid and start time, and include
       new-session children. It measures them all;
     - **kill:** loop {SIGSTOP every live descendant; rescan} until no new
       pid appears, then SIGKILL them all. A pid is signalled only if the
       current scan shows it with the same start time, which guards
       against pid reuse;
     - **reaping, as a Linux subreaper:** never `waitpid(-1)`, which can
       reap the main child and lose its exit code (measured: rc 3 became
       0, `p0a_review3/reap_probe.log`). Only seen orphans are reaped, by
       pid; the main child is waited for only through `Popen`;
     - records peak RSS, plus VSZ on Linux only (summed VSZ is meaningless
       on macOS: 488 GB for one bash). The final `[runcap]` line gains VSZ
       on Linux, the only intended output change besides renamed tool
       names in hint text;
     - overhead: one `ps -A` takes about 19 ms (about 4% of a core at
       0.5 s).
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
       and its sibling data files are copied. No symlink tree: JIT includes
       resolve through the installed library, so a link back to `--src`
       would make the baseline run compile the candidate's C sources;
     - **which notebooks:** `--notebooks FILE|all`. `all` means every
       tracked notebook under `docs/pages/`. A phase merge uses the
       affected set from `nbscan.py`; a test uses an explicit list;
     - **per-cell timeout** `--cell-timeout` (default 1800 s); a cell that
       times out is reported as a failure;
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
   - checkable: `scripts/list_sample_sites.py` checks two things:
     - no unseeded `np.random.default_rng()`, `RandomState()` or
       `Generator(...)` anywhere in `tests/` (none today); global-RNG
       draws are covered by the hooks;
     - a MANUAL, committed list of the sample sites on reward-transformed
       graphs, marked "0b-dependent". Static detection of reward
       transforms is not attempted;
   - **behaviour that changes, stated:**
     - the 8 module-fixture seeders (§1) no longer pass their seed to test
       bodies;
     - the 2 import-time seeders are overridden by the body seed;
     - teardown draws continue the body's stream (deterministic, not
       separately seeded);
     - a test's data depend on its node id, so renaming a test or a
       parametrize id changes its data;
   - the hooks live in an importable module,
     `tests/pytest/_seeding_plugin.py`. `tests/pytest/conftest.py`
     registers that module as a GLOBAL plugin in `pytest_configure`:
     `if not config.pluginmanager.is_registered(_seeding_plugin):
     config.pluginmanager.register(_seeding_plugin, "phasic_seeding")`.
     Two simpler forms fail:
     - `pytest_plugins` in this conftest. It is not the root conftest
       (rootdir is the repository root, because of `pyproject.toml`), and
       pytest 9 refuses `pytest_plugins` there for `pytest tests` and
       `pytest .`, which `tests/README.md` documents
       (`p0a_review4/plugprobe_*.log`);
     - importing the hook functions into the conftest. That fires the
       fixture hook only for module- and function-scoped fixtures. pytest
       calls it through the requesting node's `ihook`, and for session or
       package scope that node is the Session at the rootdir, which does
       not see a directory conftest (`p0a_review5/probe2.log`).

     The global registration fires for every scope under every invocation,
     and registers only once even if `-p _seeding_plugin` is also given
     (`p0a_review5/probe2b.log`);
   - the cross-process design gate loads the module with
     `pytester.runpytest_subprocess("-p", "_seeding_plugin")`. It first
     sets `PYTHONPATH` to `tests/pytest` (with `monkeypatch.setenv`),
     because pytester's subprocess sees only its temporary directory, and
     its test module declares `pytest_plugins = ["pytester"]`. That is
     allowed in a test module (`p0a_review4/pytester_pythonpath.log`);
   - gates for the design itself, in three forms:
     - **in-process** tests in `tests/pytest/test_seeding_design.py`. They
       SKIP unless seeding is EFFECTIVELY on, i.e. the variable if set,
       else the committed default (0 in Batches 1-2, 1 from Batch 3). The
       value is fixed BEFORE pytest starts. Setting it inside a test comes too late for
       higher-scoped fixtures (`p0a_review6/probeA_design.log`). Setting it
       at module import would leak seeding into later files. Batch 1 runs
       them with the variable set from outside. From Batch 3 they run by
       default, so they do not show up as "new tests not passing" in the
       Batch 3 compare;
     - **cross-run properties** (whole file vs isolated, two processes)
       run as `subprocess` pytest calls against the real repository
       conftest, with the variable set, or through pytester with
       `-p _seeding_plugin`;
     - the Batch 1 **Invocations** gate, which uses the real conftest, is
       the authoritative check that session-scoped fixtures are seeded.

     The properties:
     - two tests using the same fixture (`tmp_path`) get DIFFERENT body
       streams;
     - a SESSION-scoped fixture's draw is the same in a whole-file run and
       in an isolated run;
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
   - **mode resolution:** a small setup job computes
     `mode = inputs.mode || 'suite'`. On push and PR events `inputs` is
     empty, so those runs ARE suite runs. The setup job also emits each
     mode's matrix as JSON (`fromJSON`):
     - `suite`: seeding=1 × N shards (no unseeded shards on pushes);
     - `derisk`: seeding {0, 1} × N shards;
     - `sweep`: one job per named test, looping offsets 0..19 inside the
       job (no rebuild per offset);
   - the matrix runs with `fail-fast: false`. Each job uploads its result
     directory with `if: always()` and `overwrite: true`, under the unique
     names `suite-<mode>-s<seeding>-shard<i>`, or `sweep-<test-slug>` for
     sweep jobs;
   - an aggregate job (`needs:` setup and the matrix,
     `if: ${{ !cancelled() }}`):
     - downloads every artifact matching `suite-<mode>-*` (or `sweep-*`),
       each into its OWN directory (no `merge-multiple`, since every shard
       has `DONE` and `status.tsv`);
     - takes the expected shard count from the setup job's output, and
       checks each shard's DONE marker, so a shard that was cancelled or
       never ran fails the job;
     - checks that the union of the shards equals the git list, and runs
       the collection cross-check (§2.1) on shard 1's uploaded lists;
     - classifies each file into EXACTLY ONE reason line, taking the
       first rule that applies:
       1. `killed`: runcap's KILLED marker in status.tsv or the log, and
          ONLY that marker. Not rc 137: pixi may report a signalled child
          as 137 on Linux, though it reported 247 on macOS;
       2. `unusable`: rc not in {0, 1, 5}; or the junit xml missing or
          unparsable; or rc 1 with no failed or errored testcase; or rc 0
          with failures. For example, a test that SIGKILLs itself gives rc 247
          and no KILLED marker (`p0a_review6/killcodes.log`);
       3. `module-skipped`;
       4. `exit5-not-allowed`: rc 5 and the file not in
          `scripts/gate/exit5_allow.txt` (today three files);
       5. `failed`: any failed or errored test. A pytest-timeout hit is
          reported here.

       There is no separate "timed-out" category. Cross-file checks add
       `collection-mismatch: <file>` and `union-mismatch: <file>` lines.
       Each line names its file, so a probe can check that it failed for
       its stated reason. In `suite` mode the job fails if any line is
       printed.

     Scripts:
     - `scripts/gate/ci_matrix.py`, the setup job: resolves the mode and
       prints the matrices;
     - `scripts/gate/aggregate.py`, the aggregate job;
     - `scripts/gate/sweep.py`, the sweep job: runs one test node id once
       per offset 0..19, each into its own subdirectory of one `--out`,
       and writes a pass-rate table. It sets `PHASIC_TEST_SEEDING=1` itself,
       because the committed default is 0 until Batch 3.

     Per mode:
     - `suite`: N shard artifacts; DONE, union and collection checks; the
       job fails on any reason line;
     - `derisk`: 2N artifacts, grouped by seeding. DONE, union and
       collection checks per group, plus a per-file comparison of the two
       groups; the aggregate records and never fails;
     - `sweep`: no union or collection checks (no shards); it collects the
       pass-rate tables and never fails.

     Its fail-or-record behaviour keys on the RESOLVED mode: it fails in
     `suite` mode, which covers every push and PR, and only records in
     `derisk` and `sweep` modes;
   - the existing CTest and equivalence jobs are unchanged, except an
     `if:` that skips them on `derisk` and `sweep` dispatches;
   - concurrency group:
     `native-tests-${{ github.event_name == 'workflow_dispatch' && github.run_id || github.ref }}`.
     The prefix is kept, because groups are repository-wide; with it,
     dispatches never cancel one another;
   - the named sweep tests come from a committed file,
     `scripts/gate/sweep_tests.txt`, written from Batch 0.2's results
     before the branch is pushed. Changing the list needs a new push. An
     empty list yields no sweep jobs: the setup job emits a sweep matrix
     only when the list is non-empty, and otherwise skips the sweep job.
     An empty matrix would fail workflow evaluation.
6. **Housekeeping:**
   - `scripts/check_md_links.py` resolves each link from the LINKING
     file's directory, and counts a target as present only if it is
     git-tracked (or a directory containing tracked files). It ignores
     links inside inline code spans and fenced code blocks. Markdown is
     parsed with markdown-it-py (already in the pixi environment), so
     "code" means exactly what CommonMark renders as code. Its verdict is
     therefore the same in the main checkout and in a worktree: 37 broken
     before the fixes (`p0a_review5/linkcount_mdit.log`). Of the 24 atlas
     targets, two (atlas lines 51 and 88) are swallowed into code by a
     stray backtick and render as no link at all.

     After the fixes it reports 0 broken relative links in
     `plans-and-findings/`, `OPEN-ITEMS.md`, `PROJECT-OVERVIEW.md` and
     `CLAUDE.md`, and markdown-it renders exactly 24 links in the atlas
     summary, so a link still hidden in code would show. The fixes:
     - the 24 atlas links lose their redundant `plans-and-findings/`
       prefix, and the stray backticks at atlas lines 51 and 88 are fixed,
       so all 24 render as links;
     - the 9 OI-067 links are repointed to `scripts/gate/`, and the bare
       `](.git)` link becomes plain text;
     - the 5 scratch links in PROJECT-OVERVIEW become plain text (decision
       D-5).
   - OI-111 per D-3.
7. **No library code change:** `git diff master -- src/` is empty. The
   local gate against `.gate_master_p0a` shows no new failures except
   seeding outcome changes, each listed and resolved (§6).
8. **Records:** master plan §5: 0a DONE. `OPEN-ITEMS.md`:
   - OI-060, 061, 062, 067 and 113 closed or updated;
   - OI-110: already closed on master (`323e9b7f`), nothing to do. Only
     this plan branch's base (`fb4ba8b4`) still shows the old row;
   - the OI-062 row's link to `native-tests.yml#L79` is updated to the new
     job (the line moves);
   - OI-111 updated, not closed: 5 worktrees remain and
     `derisk/batchH-final-epoch` is kept;
   - OI-121 re-scoped;
   - Linux-only failures registered;
   - a note for the phase-0b sub-plan: under seeding, the fixed data of
     tests on reward-transformed graphs change when 0b fixes the edge
     order.

## 3. Decisions for the user

**All DECIDED by the user on 2026-11-28: D-1 (a), D-2 (a), D-3 (a), D-4 (a), D-5 (a), D-6 (a)**, i.e. every recommended option. The options are kept below as the record.

For D-1 to D-4, the reviewers agreed with the recommendations, under the
conditions now written into §2. D-5 and D-6 were added later.

- **D-1, seeding. DECIDED (a), 2026-11-28:**
  - **(a) recommended:** seed every fixture and test (§2.4);
  - (b) seed only the known flaky tests and fixtures.
- **D-2, CI. DECIDED (a), 2026-11-28:**
  - **(a) recommended:** Linux x64, on every push and PR, failing on any
    failure; the shard count comes from Batch 2;
  - (b) also macOS arm64 (7 GB runners, tight for the 6 GB file);
  - (c) nightly only.
- **D-3, stale branches. DECIDED (a), 2026-11-28:**
  - **(a) recommended.** The candidate list is RECOMPUTED when it runs:
    branches merged by ancestry plus squash-merged branches that pass the
    patch-id check (48 on 2026-11-27). Excluded: master, any branch
    checked out in a worktree, and branches without a patch-id match. For
    each candidate:
    - create a LOCAL tag `archive/<branch>` at its tip;
    - verify that the tag equals the tip;
    - delete the branch, with `git branch -D` (squash-merged branches
      fail `-d`).

    The tags are LIGHTWEIGHT (`git tag archive/<b> <tip>`, no `-a`), so a
    user `push.followTags` setting never publishes them; they are never
    pushed with `--tags` either. (There are no existing `archive/*` tags
    and no ref-name collisions; verified.)
  - (b) delete without tags;
  - (c) keep everything.
- **D-4, notebook execute-smoke. DECIDED (a), 2026-11-28:**
  - **(a) recommended:** build `nbsmoke.py` in 0a, with the §2.2 design;
  - (b) defer it to just before 0b's merge.
- **D-5, scratch links in `PROJECT-OVERVIEW.md`. DECIDED (a),
  2026-11-28.** The links point at 4× `tmp.md` and 1× the untracked
  `docs/pages/tutorial/test.py`:
  - **(a) recommended:** turn them into plain text (no link), wording
    kept;
  - (b) remove the sentences.
- **D-6, timeout policy. DECIDED (a), 2026-11-28.** A test above ~450 s on
  the Linux runner can be handled two ways:
  - **(a) recommended:** a file-level `pytest.mark.timeout(<seconds>)`,
    with the reason in a comment next to the marker (pytest-timeout's
    marker takes no `reason` keyword). The test still runs everywhere;
  - (b) move it to `slow`. It then disappears from CI and from the local
    gates, so `compare.py` must be told it was moved.

## 4. Pushing and GitHub actions (the user's)

The assistant never pushes and never runs `gh workflow run`. Four groups
of steps need the user, in this order:

1. **Batch 2, Linux de-risk:**
   - push branch `refactor/p0a-prerequisites`;
   - ONE dispatch:
     `gh workflow run native-tests.yml --ref refactor/p0a-prerequisites -f mode=derisk`.
     The matrix covers seeding {0, 1} × shards;
   - then ONE sweep dispatch, `-f mode=sweep`: one job per test in
     `scripts/gate/sweep_tests.txt`, each looping offsets 0..19. If the
     derisk run adds tests to the list, the assistant commits the new list
     and the user pushes again before dispatching the sweep.
   - **Untested assumption:** that GitHub validates dispatch inputs
     against the `--ref` version of the file. If it answers HTTP 422, the
     fallback is a minimal commit to master that only declares the inputs
     (dispatch-only, inert on push), merged with the user's permission.
2. **Batch 3/4, the branch itself:** push `refactor/p0a-prerequisites`
   with the final workflow, then dispatch `-f mode=suite` on its tip. It
   must be green. If Batch 3 changed any test tolerance, also dispatch
   `-f mode=sweep`, so the Linux pass rates are measured after the fix.
3. **Batch 4, check-step cases, on THROWAWAY branches.** None is ever
   merged, so no deliberately failing commit reaches master.
   - **Isolation:** each cycle has its own branch, created from the SAME
     clean base, the tip that passed group 2, plus exactly one probe
     commit. The assistant creates the branches locally; the user PUSHES
     each one (a `--ref` dispatch needs the branch on GitHub), then
     dispatches. Cycles 2, 3 and 6 use `ci-probe/p0a-c<k>`, run with
     `gh workflow run native-tests.yml --ref ci-probe/p0a-c<k> -f mode=suite`.
   - **Reruns:** if any pipeline fix lands after some cycles have run, the
     base moves. Group 2 is redone, and ALL cycles are rerun from the new
     base.
   - **Pass criterion:** a cycle passes only if the aggregate log shows the
     expected reason line for the probe file, AND no other reason line
     appears. "The job is red" alone is not enough.

   Four cycles. The numbering is kept from v6: cycles 1 (a plain failing
   test) and 4 (a new file missing from `durations.json`) were moved to
   Batch 1's synthetic `aggregate.py` gate by user decision on 2026-11-28,
   because they need neither Linux nor a real push.
   2. an EMPTY `test_*.py` (no tests), not on the exit-5 allow-list:
      pytest exits 5 WITH a valid junit xml. Expect
      `exit5-not-allowed: <probe file>`. The collection cross-check also
      reports `collection-mismatch` for the same file; that one line is
      allowed in this cycle and listed as expected. (`os._exit(5)` would
      leave no xml and fail for another reason,
      `p0a_review3/exit5_probe.log`);
   3. a file whose test kills its own process (`os.kill(os.getpid(),
      SIGKILL)`): expect `unusable: <probe file>`;
   5. the push path with empty `inputs`: a failing-test commit on branch
      `stage-ci-probe-p0a-c5`. The `stage*` push trigger runs it with no
      dispatch and no inputs. No pull request is needed, so nothing public
      and failing is opened. Expect `failed: <probe file>`; this shows that
      an input-less run resolves to `suite` and can fail. (The
      `pull_request` path differs from push only in its trigger; it is
      exercised by the first real PR after the merge.)
   6. a killed file through the UNMODIFIED pipeline. The probe commit adds
      a `test_*.py` that sleeps 300 s, with
      `pytestmark = pytest.mark.timeout(0)` (pytest-timeout off for that
      file, so it cannot fail first), and one line in
      `scripts/gate/file_timeouts.txt` giving it 60 s. Expect exactly
      `killed: <probe file>`. If the timeout line were ignored, the file
      would pass after 300 s and the cycle would fail visibly.
4. **After the merge:** push master, and delete the probe branches
   `ci-probe/p0a-c2`, `ci-probe/p0a-c3`, `ci-probe/p0a-c6` and `stage-ci-probe-p0a-c5`
   on GitHub.

The assistant prepares each command, then reads results with read-only
`gh run view` / `gh run download`.

## 5. Batches

### Batch 0: local measurements (macOS; no commit to master)

1. **DONE:** the post-Plan-A baseline `.gate_master_p0a`
   ([findings](core-ssot-p0a-findings.md) §B0.1).
2. **Seeding effect, in a worktree, with the §2.4 seeding code
   uncommitted.** Its runner tools, `scripts/gate/run_suite.sh`, `runcap.py`
   and `sweep.py`, are built FIRST, uncommitted in the same worktree, to
   the §2.1 and §11 design. They are committed and gated in Batch 1. Never
   use `.git/claude-scratch/gate2.sh` here: it writes inside the tree, and
   isolated sessions may not run it. Steps:
   - the full local gate with seeding on, against `.gate_master_p0a`:
     list every outcome change with its file and cause;
   - expected changes, listed: the 2 import-time seeders
     (`test_graph_rewards.py`, `test_graph_discretize.py`) and the 8
     module-fixture seeders (§1);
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
  - **aggregate.py, synthetic gate.** Synthetic shard directories produce
    every reason line, each exactly once per file in the precedence order
    of §2.5. A killed file yields only `killed:`; a self-SIGKILLed file only
    `unusable:`. The gate also covers a missing DONE, a union mismatch, a
    missing shard against the expected N, a collection mismatch, `derisk`
    and `sweep` modes recording without failing, and an all-green `suite`
    set. It also covers the two former CI cycles:
    - a plain failing test yields exactly `failed:`;
    - a new test file absent from `durations.json` is assigned to a shard
      by `run_suite.sh --shard`, passes the union and collection checks,
      and leaves the aggregate green.
  - **runcap:**
    - a child that forks a new-session grandchild allocating past the cap
      is KILLED by the watchdog;
    - an orphaned grandchild, whose parent exits first, is still killed.
      On macOS, where there is no subreaper, it sleeps before its parent
      exits, so a scan sees it first; the test says so;
    - a main child exiting with code 3 reports 3, with orphans present;
    - the kill loop catches a child forked during the stop phase;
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
  - **Seeding design** (§2.4): the four design properties, in the three
    forms of §2.4. The in-process file runs with `PHASIC_TEST_SEEDING=1`
    set from outside.
  - **Seeding switch:** with `PHASIC_TEST_SEEDING=0`, the files listed by
    `scripts/list_sample_sites.py --test-files` give the same outcomes as
    `.gate_master_p0a`. The command lists every `test_*.py` that calls one
    of the six samplers that reseed C `rand()`: `sample`, `sample_path`,
    `sample_path_conditioned`, `sample_discrete`, `sample_multivariate` and
    `sample_multivariate_discrete`. That is 30 files today. The regex
    `.sample*(` also matches `sample_path_conditioned_ffi`, which takes an
    explicit seed. The command is authoritative, not the number. The seeding
    design-gate file is NOT in this subset: it skips unless seeding is
    effectively on (§2.4), and it is declared a new file. The listed OI-061 tests may flip; each flip is
    rerun 3 times, and the flip must be unseeded noise. With the switch on
    1, the subset's outcomes equal Batch 0.2's.
  - **Shards:** the union of `--shard i/N` equals the file list for
    N in {1, 3, 4, 7}.
  - `check_md_links.py` reports exactly the 37 known broken links before
    the fixes.
  - **File list:**
    - the git list has the same count as
      `find tests/pytest -name 'test_*.py'` (206 today);
    - the collection cross-check (§2.1) passes on a clean tree: 203
      collected, plus the 3 exit-5 files;
    - an empty test file outside the allow-list makes it fail.
  - **Invocations:** for each of `pytest tests`, `pytest tests/pytest`, a
    single test file and bare `pytest`:
    - `--collect-only` succeeds;
    - one sentinel test, selected by its NODE ID (`-k` also matches
      module names), and run with
      `PHASIC_TEST_SEEDING=1`, draws its expected crc32-seeded value
      (proof that the hooks are loaded);
    - a session-scoped sentinel fixture is seeded as well.

    These are four collection runs plus four one-test runs, not four
    suites.
  - **CI matrix generation:** the setup job's script prints the suite,
    derisk and sweep matrices locally for a given N.

### Batch 2: Linux de-risk (needs the user's push and dispatch)

- `native-tests.yml` on the branch gains:
  - `workflow_dispatch` inputs `mode` (`derisk`, `sweep`, `suite`);
  - the setup job (mode resolution, per-mode matrices) and the matrix job
    `python-suite` (`fail-fast: false`);
  - the aggregate job;
  - the dispatch-aware concurrency key (§2.5).

  In this batch the new jobs run only on dispatch. Provisional N = 6, from
  the macOS durations. In `derisk` mode the per-file timeout is a generous
  5400 s. `inference/test_model_selection.py` takes 16-19 min on the Mac;
  with the CI value of 2400 s, a kill would only tell Batch 2 "more than
  2400 s". The CI value is then set from the measured durations.
- The suite's runcap budget on Linux is `--mb 12000` per file (16 GB
  runners, one file at a time); locally it stays `--mb 8000`.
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
    - non-deterministic ones are NOT strict-xfailed. Until they are fixed,
      they MUST carry an un-strict `xfail` with the OI number and a reason,
      approved by the user; otherwise the D-2(a) job could never be green.
      The fix itself belongs to a later phase.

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
  - `list_sample_sites.py`: no unseeded `default_rng`, `RandomState` or
    `Generator`; the manual 0b list is present.

### Batch 4: CI job, housekeeping, records

- The `python-suite` job runs on push, PR and dispatch, with Batch 2's N
  and durations. Its final check step is per §2.5, with the exit-5
  allow-list committed.
- **Gate (user push and dispatch, §4):**
  - a `suite` dispatch on the branch tip is green;
  - the four check-step cycles of §4.3 (2, 3, 5, 6) pass their reason-line
    criterion.
    Nothing from the probe branches is merged.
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
  changes (declared with `--allow-change`); the OI-060 tests now pass; the
  `src/` diff is empty. Gates run in a WORKTREE environment after
  `pixi run install-dev`, never in the main checkout's environment, which
  is not rebuilt.
- CI:
  - a `suite` dispatch is green on the EXACT commit that will be merged.
    Any commit after §4 group 2, e.g. a fix from the implementation review,
    triggers a new dispatch;
  - the check-step cycles pass.
- The post-fix link state (§2.6: 0 broken, 24 atlas links rendered) holds.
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

### Round 3 (Opus, v3 at `468c5236`): CHANGES REQUIRED

- **MAJOR 1** (the pathspec drops 151 of 206 files) → `:(glob)`; a count
  check against `find`; a set check against `pytest --collect-only`
  (§2.1, Batch 1 gate). Confirmed by the main session: 55 / 206 / 206.
- **MAJOR 2** (push/PR path) → mode resolved as `inputs.mode || 'suite'`;
  per-mode matrices from a setup job (suite = seeded only); the aggregate
  keyed on the resolved mode; a draft-PR probe cycle that must fail
  (§2.5, §4.2 cycle 5).
- **Minors:**
  - 1: 39 links; atlas prefix dropped; bare `.git` link;
  - 2: an empty test file for the exit-5 case;
  - 3: no `waitpid(-1)`;
  - 4: `LC_ALL=C` with `maxsplit`; a STOP-rescan loop; start-time
    matching; VSZ on Linux only; the orphan-gate note;
  - 5: the 8 fixture seeders listed, and the stated behaviour changes;
  - 6: concurrency prefix, `overwrite: true`, `!cancelled()`, sweep
    artifact names, CTest/equivalence skipped on derisk and sweep;
  - 7: `sweep_tests.txt`, offsets looped in one job, the Batch 4 push and
    tip dispatch added to §4;
  - 8: notebook facts corrected; no symlink tree; notebook set and
    per-cell timeout defined;
  - 9: the sample-site check redefined;
  - 10: the seeding-test file left out of the switch subset; a plugin
    module for subprocess gates; runcap `--mb` on Linux; where D-4(b)
    lands; node-id dependence stated.

### Round 4 (Opus, v4 at `853daed4`): CHANGES REQUIRED

- **MAJOR 1** (`pytest_plugins` in a non-root conftest breaks
  `pytest tests`) → the hooks are imported in conftest instead; all four
  invocations are in the Batch 1 gate (§2.4).
- **MAJOR 2** (the collect-only check cannot pass; its CI placement was
  undefined) → a collection plugin writing collected, module-skipped and
  errored files; the check is git list == collected ∪ skipped ∪ allow-list;
  it runs in shard 1 and is checked by the aggregate (§2.1, §2.5,
  Batch 1).
- **MAJOR 3** (probe cycles not isolated) → one branch per cycle from the
  same clean base; a reason-line pass criterion; cycle 4 must be green
  (§4.2).
- **Minors:**
  - 1: pytester `PYTHONPATH` and `pytest_plugins` in the test module;
  - 2: aggregate downloads, the expected N, empty sweep lists;
  - 3: a `stage-*` branch push replaces the draft PR (no public failing
    PR, no double runs);
  - 4: un-strict xfail mandatory for non-deterministic Linux failures;
  - 5: the link checker skips code spans and blocks;
  - 6: 6 notebooks without ids; 26 sample files; the subset as a
    committed command;
  - 7: the §0 prompt names the plan branch;
  - 8: the OI-062 link;
  - 9: lightweight tags.
- **Leftovers:** "Four groups of steps" in §4; five cycles in the Batch 4
  gate; OI-110 already closed on master.

### Round 5 (Opus, v5 at `00efffe6`): CHANGES REQUIRED

- **MAJOR 1** (the conftest import does not fire the fixture hook for
  session or package scope; the gate tested `-p` instead) → global
  registration in `pytest_configure`; design gates run in-process and
  through pytester; a session-fixture gate (§2.4, Batch 1).
- **MAJOR 2** (cycle 3's `killed:` was unreachable) → per-file timeouts
  from `scripts/gate/file_timeouts.txt`; a defined `--file-timeout`;
  `killed` is its own cycle 6, through the unmodified pipeline (§2.1,
  §4.3).
- **Minors:**
  - 1: module skips are a CI failure (`module-skipped:`); all-slow files
    are noted;
  - 2: `PYTHONPATH=scripts/gate`; "collected" defined from
    `pytest_collectreport`;
  - 3: markdown-it-py as the parser; 37 links; stray backticks fixed;
  - 4: §4 reordered; probe-branch pushes; a Linux re-sweep after
    tolerance changes; the rerun rule;
  - 5: the Invocations gate is concrete (collect-only plus a sentinel);
  - 6: named scripts (`ci_matrix.py`, `aggregate.py`, `sweep.py`,
    `exit5_allow.txt`) and per-mode aggregate behaviour;
  - 7: the switch subset is any-sampler files;
  - 8: §1 counts scoped, the 203 citation corrected, the §3 intro, the
    OI-111 bullet split.

### Round 6 (Opus, v6 at `671508ab`): SIGN-OFF, minors folded in (v7)

- **1** (in-process design gates not implementable as written) → three
  forms: externally-enabled in-process tests, subprocess cross-run checks,
  and the Invocations gate as the authoritative session check (§2.4).
- **2** (reason lines not one per file) → a precedence order: killed >
  unusable > module-skipped > exit5-not-allowed > failed; no "timed-out"
  category (§2.5).
- **3** (no local gate for `aggregate.py`) → a synthetic gate in Batch 1.
- **4** (hidden links invisible to the checker) → a 24-rendered-links
  assertion; only lines 51 and 88 are fixed (§2.6).
- **5** (the timeout marker has no `reason`) → the reason goes in a
  comment (D-6); cycle 6's sleeper sleeps 300 s.
- **6** (proportionality) → put to the user as a decision. The generous
  derisk file timeout of 5400 s is adopted (Batch 2).
- **7** (nits) → 30 files and the six samplers named; sentinels selected
  by node id; shard 1 arbitrary; `sweep.py` sets seeding.
- **Coherence:** the D-4(b) sentence removed; D-5 now before D-6; the
  §2.6 orphan fixed.
- **User decision on minor 6 (2026-11-28):** CI probe cycles 1 and 4 are
  moved to the local synthetic aggregate gate; cycles 2, 3, 5 and 6
  remain, numbered as before. The phase is relabelled size M, here and in
  the master plan's §5.

### Independent reviews 7a (implementability) and 7b (CI, gates, scope) of v7 (`ea4f8d19`): both SIGN-OFF, minors folded in (v8)

- **7a:**
  - 1: Batch 0.2 builds its runner tools first, uncommitted;
  - 2: the `rerun` mode and `--no-rlimit` (§11.1, §11.7);
  - 3: the `ps` self-exclusion (§11.1);
  - 4: the Linux reaping probe in the `linux-probes` job (§11.6);
  - 5: skip on the effective seeding value (§2.4);
  - 6: `compare.py --subset` and `--allow-change` (§11.4);
  - 7: rc-1 handling, module-skip source, disjointness (§2.5, §11.5);
  - 8: nbsmoke details (§11.9);
  - 9: the untracked-file warning (§11.2);
  - 10: durations format, `--list`, tracked synthetic files, realpath,
    bash 3.2 (§11.2, §11.3, §11.10).
- **7b:**
  - 1: cycle 5 needs a red conclusion and a printed mode (§11.8);
  - 2: `killed` keyed on the marker only (§2.5);
  - 3: the rc-1 and rc-0 inconsistencies → `unusable` (§2.5);
  - 4: step and job timeouts (§11.6);
  - 5: missing sweep tables (§11.5);
  - 6: sanitised artifact names (§11.6);
  - 7: gate mapping for links, nbsmoke cases, the concurrency key and
    durations (§6, §11.3, §11.8, §11.9);
  - 8: the empty notebook list recorded, local probe branches deleted,
    the 422 push listed, the final dispatch on the merged commit (§6,
    §11.11).

## 11. Binding implementation details (independent reviews 7a and 7b)

Where these differ from earlier text, these govern.

1. **runcap.**
   - Descendants are the closure from {runcap, main child} ∪ every pid
     seen so far, EXCLUDING runcap's own `ps` processes (pids known from
     `Popen`). Otherwise each rescan's `ps` looks like a new child and the
     kill loop never converges (`p0a_review7a/ps_self_probe.log`).
   - A `--no-rlimit` flag disables the rlimit attempt.
   - `--out` paths are compared by realpath (`/tmp` is `/private/tmp` on
     macOS).
2. **`run_suite.sh`:**
   - it runs under macOS bash 3.2: no bash-4 features; JSON is handled in
     python3;
   - it warns (stderr, plus a line in status) about untracked `test_*.py`
     files (`git ls-files --others`), which it does not run;
   - `--list` prints the shard assignment without running anything (used
     by the shard gates);
   - shard assignment is greedy by duration, with ties broken by path.
3. **`durations.json`.** Format: `{"<test file>": <seconds>}`. A
   provisional version is generated in Batch 1 from `.gate_master_p0a`'s
   junit times by `scripts/gate/make_durations.py` and committed. Batch 2
   regenerates it from Linux results.
4. **`compare.py`** gains two flags, alongside the line-for-line
   equivalence with the old tool:
   - `--subset`: the baseline is filtered to the candidate's files, for the
     seeding-switch subset gate;
   - `--allow-change NODEID` (repeatable): declares a listed, approved
     outcome change.
5. **`aggregate.py`:**
   - it prints the resolved mode first, and fails closed (red) on an empty
     or unknown mode;
   - module-skips are detected per file from shard 1's collection lists
     (§2.1), not from junit;
   - a file assigned to two shards is reported as `union-mismatch`
     (disjointness check);
   - in `sweep` mode it compares the tables present with the expected test
     list from setup, and prints `missing table: <test>`, recording only;
   - the synthetic Batch 1 gate covers each of these.
6. **CI workflow:**
   - the shard and sweep steps carry `timeout-minutes: 330`, and each job
     `timeout-minutes: 350`, so the `if: always()` upload still runs inside
     GitHub's 360-min job limit;
   - artifact names and paths use a sanitised slug: characters outside
     `[A-Za-z0-9._-]` become `-`, plus a short crc32 of the node id. Node
     ids never appear in file names, and per-offset subdirectories are
     named by offset only;
   - the Linux probe steps of Batch 2 run as a separate `linux-probes` job
     in `derisk` mode. Besides the listed probes, it checks that runcap
     preserves the main child's exit code (3) with orphans present, under
     the subreaper.
7. **Linux reruns.** A dispatch mode `rerun` (input `nodeids`,
   space-separated; input `reps`, default 3; input `rlimit`, `on` or `off`)
   reruns named tests. It decides the "reproduced 3 of 3" rule and the
   "rerun without the rlimit" rule of Batch 2. It is listed as a §4.1 user
   dispatch when needed.
8. **Probe cycles:**
   - cycle 5 passes only if the aggregate job's CONCLUSION is failure, its
     log prints the resolved mode `suite`, and `failed: <probe>` is the
     only reason line;
   - cycles 2, 3 and 6 are dispatched back to back. The check that none of
     them was cancelled exercises the per-dispatch concurrency key.
9. **nbsmoke:**
   - each notebook runs under its own runcap, so one killed kernel loses
     only that notebook;
   - each run gets FRESH copies of the same source;
   - nbclient runs with `allow_errors`, so every cell is reached. A cell
     failing on both sides counts as "also with the baseline" only if the
     exception type and message match; otherwise it is reported. Each
     notebook reports a count of cells unverified because an earlier cell
     failed;
   - `all` uses `git ls-files ':(glob)docs/pages/**/*.ipynb'`; without the
     glob form `getting_started.ipynb` is silently dropped (56 of 57);
   - the cell-key gate checks that a notebook WITHOUT ids gets stable
     source-hash keys across two runs, and that a cell inserted into the
     candidate copy is reported as new, not as a shifted index;
   - Batch 1 also gates the per-cell timeout, the network skip list and
     `skip-execution` handling, one synthetic case each.
10. **Synthetic gate files** that test file-list behaviour (e.g. a file
    absent from `durations.json`) are git-tracked in a temporary repository
    or commit, because untracked files are not listed.
11. **Records:**
    - phase 0a changes no `src/`, so its affected-notebook list is EMPTY;
      the `nbscan.py` output proving it goes into the findings (master
      plan §0);
    - after Batch 4, the assistant deletes the LOCAL probe branches (they
      hold unmerged probe commits, so D-3's recompute skips them);
    - the 422 fallback (§4.1) implies a user push of master, listed there
      when used;
    - the Batch 4 gate includes the post-fix link check (§2.6).
