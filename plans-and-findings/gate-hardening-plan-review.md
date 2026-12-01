# Adversarial review: plans-and-findings/gate-hardening-plan.md (DRAFT v1)

Reviewer: single Opus plan review, 2026-12-01. Worktree
`/Users/kmt/phasic/.claude/worktrees/gate-hardening` (`6cc26557`, base `4e4c0047`).
Tags: [read] = read from source (file:line), [run] = reproduced in
`/Users/kmt/.claude/jobs/6d0ea16b/tmp/planreview/`, [guess] = not verified.
Decisions G-1 (a) and G-2 (a) were taken as given; only how the plan
implements them is reviewed.

## Verdict: SIGN OFF WITH CHANGES

Batch 1 is the right size and the decisions are sound, but the plan does not
say how runcap kills when `ps` is unusable (the existing kill path depends on
`ps`). It also misses the case where `ps` cannot be executed at all, which
today crashes runcap and leaves the test tree running unwatched [run]. Its local
gate step contradicts itself, and the planned CI gate never runs the new
self-tests on Linux. These are plan edits, not a redesign.

Batch 2 should be detailed again (v2 of §5 Batch 2) before anyone builds it.
Its kill-everything guard can trip on a predictable worst case. It has no
signal or lifecycle handling (the phase 0a M1 problem again), and it ignores
tests that wipe shared `$HOME` caches at import. Its gate of "identical
outcomes" is confounded by a change in thread count and is not what
`compare.py` PASS means.

---

## Major

### M1. A blind watchdog cannot kill through `kill_tree` (§4 G-2, §5 Batch 1)
- Problem: `kill_tree` finds its targets only through `scan()`
  (runcap.py:135-137) [read]. With a blind scan (`procs == {}`),
  `descendants({}, roots, seen)` returns the empty set: `live_seen` is empty
  because no pid is in `procs`, and `children` is empty (runcap.py:106-120)
  [read]. So "kill the tree and exit 137" (G-2 (a)) kills nothing. runcap
  then waits 30 s in `child.wait(timeout=30)` (runcap.py:242-245) and exits
  137 with the tree still running. The same holds in `_cleanup`
  (runcap.py:179) and in the leftover pass (runcap.py:254-261).
- Failure scenario: `ps` fails persistently and new runcap prints `KILLED:
  watchdog blind` and exits 137. The pytest tree keeps running in its own
  session (`os.setsid`, runcap.py:67) with no cap: exactly the uncapped run
  G-2 exists to prevent, and now reported as handled. Self-test (i) ("leaves
  nothing running") would catch it. But the plan gives no mechanism, and the
  obvious improvisation (SIGKILL every pid in `seen` without the start-time
  check) risks killing unrelated processes after pid reuse.
- Plan change: specify a kill path that does not use `ps`, used in every kill
  path (the watchdog kill, `_cleanup`, the leftover pass) whenever the last
  scan was blind:
  `os.killpg(child.pid, SIGKILL)` (the child's pgid equals its pid after
  `setsid`), plus each `seen` pid whose `os.getpgid(pid)` is still a pgid
  recorded for the tree (no `ps` needed, and pid reuse is guarded). Document
  the residual: a descendant that called `setsid` itself and was never seen
  while `ps` still worked cannot be found.

### M2. If `ps` cannot be executed, runcap crashes and leaves the tree running (§2 fact 3, §5 (i))
- Problem: the plan's fact "returns `{}` if `ps` fails" covers only a `ps`
  that runs and exits non-zero or prints nothing. If `ps` cannot be executed
  (not on PATH, EACCES, or fork failure with EAGAIN/ENOMEM under memory
  pressure), `subprocess.Popen` in `scan()` (runcap.py:84) raises. That reaches
  `except BaseException` (runcap.py:213), whose `_cleanup → kill_tree → scan`
  raises again. runcap dies with a traceback and the child is reparented to
  pid 1.
- Evidence [run]: `PATH=<dir with only sleep> python3 runcap.py --mb 500
  --timeout 10 --no-rlimit -- /bin/sleep 6.321` gives rc=1 with a
  `FileNotFoundError: 'ps'` raised twice (lines 223→84, then 214→179→135→84).
  Immediately afterwards, `ps` shows `/bin/sleep 6.321` with ppid 1.
- Failure scenario: Batch 2 runs near the 16 GB limit, a fork for `ps` fails
  with EAGAIN, and runcap aborts with exit 1 while the 5 GB file it guarded
  keeps running uncapped.
- Plan change: `scan()` catches `OSError` (and a timeout, M3) and reports
  "blind" instead of raising. Add self-test cases for a missing `ps` (PATH
  without `ps`) and for a shim that is not executable, alongside the
  failing-shim case (i).

### M3. "Blind" is not defined precisely enough (§4 G-2, §5 Batch 1)
- Problem: the plan lists "`ps` fails or no longer shows the running main
  child" but does not define the test. The pieces:
  - A non-zero `ps` exit code alone is a poor criterion: `scan()` ignores the
    return code today (runcap.py:88), and a `ps` that exits non-zero but
    prints a full list should not count. [guess: no such ps observed]
  - The best single criterion is "the main child's pid is missing from the
    parsed output" (which also covers empty output and an `OSError`). The
    main child cannot vanish or be reused while `Popen` has not reaped it: an
    exited but unreaped child is a zombie, and macOS `ps -A` lists zombies
    with an lstart [run: zombie `83354 ... ZN` listed]. Linux procps lists
    zombies too [guess: standard behaviour, not run here]. So the race
    "child exits between `poll()` and `scan()`" does not cause a blind scan.
    The plan should say so; this is why G-2 does not endanger a file's last
    scan.
  - A HUNG `ps` is not covered: `p.communicate()` has no timeout
    (runcap.py:88), so the watchdog loop stalls and never counts anything.
    Give `communicate` a timeout (e.g. 5 s), kill that `ps`, and count the
    scan as blind.
  - The warning text must not contain "KILLED". `run_suite.sh:76` picks the
    status summary with a grep that matches `KILLED` anywhere,
    `aggregate.py:84-87` classifies a file as killed if its log contains
    `[runcap] KILLED`, and `compare.py:44` treats `KILLED` in the summary as
    unusable [read]. A warning like "blind ... (KILLED after 10)" would
    misclassify a healthy file.
- Plan change: write down the exact predicate (main pid absent from parsed
  output, or `OSError`, or a `ps` timeout), that the counter resets on a good
  scan, that the warning is printed once per blind episode with text free of
  "KILLED", and that blind scans during `kill_tree` and the leftover pass use
  the M1 fallback.

### M4. The new runcap behaviour is never self-tested on Linux (§5 Batch 1 Gate)
- Problem: `selftest_tools.py` runs in CI only in the `linux-probes` job,
  which runs only for `workflow_dispatch` with `mode == 'derisk'`
  (native-tests.yml:241-254) [read]. The planned CI gate (mode=suite, probe
  cycle 6) shows that healthy files are not killed and that the timeout kill
  still works on Linux. It never runs the new cases on Linux: the `ps` shim
  with procps, the sitecustomize trick on Ubuntu's system `python3` (which
  ships its own `sitecustomize` [guess]), and the M1 fallback next to the
  subreaper and `reap_orphans` (runcap.py:194-200, 123-129).
- Plan change: add one `mode=derisk` dispatch (or a one-off dispatch that
  runs only `linux-probes`) to the Batch 1 CI gate, and require 0 failed
  checks there. Cycle 3 (self-SIGKILL → unusable) need not be repeated: runcap
  passes the child's exit code through unchanged, and zombies stay visible
  (M3). Say this in the plan instead of only "do not exercise runcap's timing".

### M5. The Batch 1 local gate contradicts itself (§5 Batch 1 Gate, bullet 2)
- Problems:
  - Comparing ~10 files with the full `.gate_p0a_final` FAILS on "files only
    in baseline" unless `--subset` is passed (compare.py:61-67; the self-test
    pins this at selftest_tools.py:122-125) [read].
  - A file deliberately killed "via `file_timeouts.txt`" is unusable on one
    side: "no usable result ... rerun with rerun.sh" is a FAIL
    (compare.py:72-78) [read]. That cannot give "identical outcomes".
  - Doing it "via `file_timeouts.txt`" means editing a tracked file
    (scripts/gate/file_timeouts.txt, currently header-only), which then has to
    be reverted and not committed.
  - compare PASS does not mean "identical": failed→passed and other changes
    are informational only (compare.py:90, 107-108).
- Plan change: (a) run the subset with `--subset` and require PASS AND zero
  "other outcome changes" AND equal pass/fail/skip counts. (b) Run the killed
  probe separately: `run_suite.sh --files <one file> --file-timeout 5 --out
  <scratch>`, asserting `KILLED: timeout 5s` in status.tsv and in the last log
  line. No edit to `file_timeouts.txt`. (c) Name the commit and installed build
  `.gate_p0a_final` came from (see M6).

### M6. `source.txt` records the wrong thing for this repo (§5 Batch 1, `run_suite.sh`, `compare.py`)
- Problems:
  - The tests import the INSTALLED copy in `.pixi/envs/.../site-packages/phasic`,
    not the tree (CLAUDE.md: "installed as a real copy ... NOT editable").
    HEAD plus a porcelain hash says which source was checked out, not which
    build was tested. A gate run after a source edit without `install-dev` is
    attributed to the wrong state, which is exactly the inference the phase 0a
    review had to make.
  - A hash of `git status --porcelain` captures file NAMES and states, not
    contents. Two different edits to the same file hash the same.
  - `rerun.sh` writes into an existing directory (rerun.sh:28-38) but would
    leave `source.txt` describing the first run. Mixed provenance is the
    common case (reruns after a fix).
  - It must use `git -C "$TREE"` (`--tree` can differ from the script's tree,
    run_suite.sh:25) [read].
  - The tree can change during a 75-minute run.
- Plan change: record `git -C "$TREE" rev-parse HEAD`, the branch, a hash of
  `git -C "$TREE" diff HEAD` plus the list (and ideally hashes) of untracked
  files, and the installed package path plus a hash of its `.py`/`.so` files
  (or at least the `.so` mtime and size). Do this at start AND at end, and
  flag a difference. `rerun.sh` appends a dated "rerun: <files>" record with
  the same fields. `compare.py` prints all records. (In CI the tree will read
  "dirty" if `install-dev` rewrote `pyproject.toml`/`pixi.lock`, per memory
  note "install-dev rewrites deps"; record it, do not fail on it.)

### M7. Batch 2's global guard: wrong measure, a predictable trip, and no lifecycle handling (§5 Batch 2)
- Problems:
  - Worst case is above the cap by design. The heavy lane can hold the largest
    file: 4954 MB per the plan's §2, but OI-135 says "one file peaks at
    6.9 GB" (the figures are not reconciled). The 3 light lanes can each hold a
    file just under 2 GB at the same moment. 4.95 + 3×2 ≈ 11 GB, or 12.9 GB
    with 6.9, against a 12 GB kill-all cap. A trip throws away a 25-40-minute
    run.
  - Summed RSS on macOS is not the pressure measure: shared library pages
    (jaxlib, XLA) count in every process's RSS, and compressed memory counts in
    none. The guard can both over-trip and under-protect. [guess: magnitudes
    not measured]
  - Lifecycle: lanes started in the background from a bash script do not get
    SIGTERM or SIGHUP sent to that script, and nothing says what happens if
    the guard process dies (lanes keep running with no global cap). This is
    the phase 0a M1 defect again, one level up.
  - Finding all descendants: run_suite → runcap → `setsid` child, and orphans
    reparent to launchd on macOS (no subreaper). A naive ppid closure from the
    lane pids misses orphans; runcap solves this with its `seen` map
    (runcap.py:104-120).
- Plan change: (a) Use runcap itself as the global guard: `runcap.py --mb
  12000 --timeout <total> -- <lane launcher>`. It already tracks setsid
  descendants and seen orphans, kills with stop-then-kill, and traps
  INT/TERM/HUP (runcap.py:24-28, 188-215). (b) Avoid the trip instead of only
  killing: schedule by admission. A file starts only if the sum of the
  predicted peaks of the running files plus its own is within a budget, using
  `peaks.json`. Files missing from `peaks.json` count as heavy. A margin
  covers peaks.json going stale during phase 0b. Keep the kill-all only as the
  last resort. (c) Reconcile the 4954 MB and 6.9 GB figures and set the budget
  from the maximum observed on macOS.

### M8. Batch 2: tests that wipe shared `$HOME` caches race between lanes (§5 Batch 2, §6)
- Evidence [read]:
  - tests/pytest/inference/test_svgd_correctness.py:41-65 runs
    `shutil.rmtree` on `~/.phasic_cache/traces` and on `~/.jax_cache` (or
    `$JAX_COMPILATION_CACHE_DIR`) AT IMPORT.
  - tests/pytest/test_slurm_multi_node_ffi.py:311,328,367,384 call
    `phasic.clear_caches()`, which "wipes the real $HOME caches"
    (tests/pytest/test_weight_formula_theta_dim.py:112-113).
  - tests/pytest/test_pull_push_cache.py:508 uses a fixed
    `/tmp/phasic_seeded_dummy`.
  Serially these are harmless. In parallel, another lane's process can be
  reading or writing those caches mid-`rmtree`.
- Failure scenario: a lane's file fails intermittently (a cache file vanishes
  under a load, or a partial write), and the "repeat once to check
  determinism" measurement shows noise that would be blamed on parallelism in
  general.
- Plan change: give each lane its own `HOME` (or at least `PHASIC_CACHE_DIR`,
  `JAX_COMPILATION_CACHE_DIR`, `TMPDIR`), or put cache-touching files in an
  exclusive lane. Note that this also changes cache warmth relative to the
  serial gate. List the shared-state files found by a grep in the findings.

### M9. Batch 2's "identical outcomes" gate is confounded and not what `compare.py` PASS means (§5 Batch 2 Gate)
- Problems:
  - Setting `OMP_NUM_THREADS = cores/(lanes+1)` (10/4, i.e. 2) changes the
    thread count relative to the serial gate, which auto-detects it at import
    (CLAUDE.md, Configuration). OpenMP reductions (the C composer,
    `scc_compose.c`) can change floating-point results, so tolerance tests
    near a threshold can flip for a reason that has nothing to do with running
    in parallel.
  - `OMP_NUM_THREADS` does not limit XLA's CPU thread pools [guess, standard
    XLA behaviour], so 4 JAX processes oversubscribe 10 cores. pytest-timeout
    is 600 s per test (pyproject.toml:102) and slow SVGD tests take 150-300 s
    serially. Phase 0a already saw a 600 s stall in CI
    (core-ssot-p0a-findings.md:505-512). Contention can turn passes into
    timeouts.
  - compare PASS still allows failed→passed and other changes (compare.py:90),
    so "PASS with no allowed changes" is not "identical".
  - `.gate_p0a_final` is a run of a different session, possibly a different
    commit and build, with 141 minutes including sleep.
- Plan change: the baseline is a fresh serial gate on the same commit and
  install, with the SAME `OMP_NUM_THREADS` as the lanes (or two baselines, to
  separate the thread effect from the parallelism effect). Define
  "identical" as compare PASS plus zero "other outcome changes" plus equal
  counts. Cap XLA threads per lane (e.g. `XLA_FLAGS` intra-op settings,
  measured not assumed), and report every test above 300 s (compare prints
  only above 540 s, compare.py:111).

---

## Minor

1. **§5 (i)-(v) "each shown to FAIL on the old code first": no mechanism.**
   The `runcap()` helper hardcodes `HERE/runcap.py` (selftest_tools.py:316).
   Only the signal cases honour `SELFTEST_RUNCAP` (selftest_tools.py:35, 349),
   and `run_suite.sh`/`rerun.sh`/`compare.py` have no override [read].
   Specify: `git archive 4e4c0047 scripts/gate | tar -x -C <tmp>`, point
   every new case at a tools dir (env `SELFTEST_TOOLS`), and paste the failing
   output into the findings.
2. **(ii) sitecustomize: the jump must happen after `t0`.** [run] A
   sitecustomize that jumps `time.time()` by +3600 s after its first call
   makes old runcap exit 137 with `KILLED: timeout 10s` (child `sleep 2`). A
   constant +3600 offset does NOT trip it (rc 0). Trigger the jump on real
   elapsed time (e.g. after 1 s), not on a call count: any earlier stdlib call
   to `time.time()` shifts a count. Patching `time.time` does not touch
   `time.monotonic` (separate functions; `subprocess` uses monotonic). The
   module is inherited by the child via `PYTHONPATH`, which is harmless for a
   `sleep` child. It shadows a distribution sitecustomize (Ubuntu [guess]),
   which is also harmless.
3. **(iii) can pass on the old code unless it is constructed carefully.** Old
   `run_suite.sh:45` creates only `dirname "$OUT"`. If that parent already
   exists the old code creates nothing either. The test must use an `--out`
   whose parent does not exist. Use a throwaway git repo with its own linked
   worktree via `--tree`, not the real repo's worktree list (side effects, and
   CI has no linked worktree). Note that `suite_files.py` runs first
   (run_suite.sh:41) and needs `git ls-files` to work in that repo.
4. **(iv) `rerun.sh` runs `pixi run python -m pytest`** (rerun.sh:32-34), but
   the self-test is "synthetic inputs only". Use a `pixi` shim on PATH. Build
   a real regex collision (status lines `tests/pytest/test_a.py` and
   `tests/pytest/test_aXpy`). Write the awk as `-F'\t'` with the path taken
   from `ENVIRON`, not `-v` (awk `-v` interprets backslash escapes).
5. **`compare.py` printing "unknown" breaks the `--old-compare` identity
   check** (selftest_tools.py:108-111 compares stdout line for line with the
   old gate_compare.py). Print source lines only when `source.txt` exists, or
   strip them in that check; say which.
6. **G-1 fixes only runcap's clock.** pytest-timeout's 600 s net
   (pyproject.toml:102) still runs on real time [guess: SIGALRM/ITIMER_REAL
   semantics across macOS sleep not tested], so a test running through a
   sleep can still fail. Add this to §6. Also update runcap's docstring ("wall
   clock", runcap.py:15) and the `file_timeouts.txt` header ("wall-clock
   limits"). Keep the `[runcap] exit N, peak RSS M MB, Ts` format unchanged:
   `make_durations.py:44` parses it.
7. **Leftover pass and `_cleanup` under a blind scan** are silent today
   (runcap.py:254-261, 173-185). After M1 they must log that the fallback was
   used.
8. **peaks.json:** state the default for unknown files (heavy), how it is
   regenerated (`make_durations.py`-style from runcap's "peak RSS" lines, from
   a macOS serial gate), and that it goes stale as phase 0b changes memory.
9. **The heavy lane may be the critical path.** Seven files above 2 GB run
   serially there; balance lanes by duration including the heavy lane, or
   report its duration in the measurement.
10. **The merge step must be specified.** Copy, do not symlink:
    `rerun.sh` runs `rm -f` and `mv` on files in the directory (rerun.sh:31,
    37). Write `DONE` only when every lane has `DONE` and the guard did not
    fire. Write `.run_suite_out`, `status.tsv` (order does not matter:
    compare.py:40-42 keys by file), `untracked.txt` and `source.txt`. `DIR`
    itself needs the marker and the linked-worktree refusal (run_suite.sh
    checks only the lane directories).

## Nit

1. Concurrent `pixi run` starts in 4 lanes may contend on pixi's environment
   check or lock [guess]; measure startup time.
2. Four or five watchdogs each running `ps -A` twice a second costs CPU on
   macOS; note it in the measurement.
3. No rollback is stated. Batch 1 is scripts-only, so rollback is reverting
   the merge commit; say so.
4. "10 consecutive blind scans (5 s)": each scan takes POLL plus `ps` time, so
   it is at least 5 s. Say "about 5 s or more".
5. §2 says the clock facts are "documented platform behaviour, not tested".
   That is correct and honest. This review confirmed only the macOS clock
   source [run: `mach_absolute_time()`, Python 3.14.7 at
   `/Users/kmt/.pixi/bin/python3`, which is the `python3` that
   run_suite.sh:72 resolves on this machine]. Sleep behaviour was not tested
   here either.

## Checked and found sound
- The line references in §2 are correct: runcap.py:219, 234, 263, 81-100;
  run_suite.sh:45 before 47-56; rerun.sh:37 [read].
- Using `time.monotonic()` with this Python on macOS gives
  `mach_absolute_time()`, which is not adjustable [run].
- The `ps` shim approach (i) works in principle: `scan()` calls "ps" by name
  with `env=dict(os.environ, ...)`, so the lookup uses runcap's PATH
  (runcap.py:83-84) [read]. A failing shim makes old runcap run the child to
  completion and return its exit code, so (i) fails on the old code as
  required [read, runcap.py:222-264].
- The sitecustomize approach (ii) fails on the old code and is unaffected by
  the fix [run], subject to minor 2.
- `source.txt` in shard directories does not disturb `aggregate.py` (it reads
  only status.tsv, xml, log, DONE and collected_files.json:
  aggregate.py:81-109, 126-145) or `make_durations.py` (status.tsv and logs
  only) [read]. CI uploads the whole directory with hidden files
  (native-tests.yml:169-175), so it lands in the artifacts.
- A G-2 kill shows up correctly everywhere: `KILLED: watchdog blind` in the
  last log line → the status summary (run_suite.sh:76) → "killed" in
  aggregate and "unusable" in compare [read].
