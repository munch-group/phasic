# Gate hardening: findings

Plan: [gate-hardening-plan.md](gate-hardening-plan.md) (v2; §5 Batch 1 signed
off 2026-12-01). Review: [gate-hardening-plan-review.md](gate-hardening-plan-review.md).
Branch `worktree-gate-hardening`, base master `4e4c0047`. Scripts only; no
`src/` or test change.

## Batch 1: runcap and gate-script fixes (2026-12-01)

### What changed

- **`scripts/gate/runcap.py`**
  - Clock (G-1 (a), OI-137 (11)): the timeout and the reported seconds use
    `time.monotonic()`. The exit-line format `[runcap] exit N, peak RSS M MB, Ts`
    is unchanged (`make_durations.py:44` parses it). The docstring and the
    `file_timeouts.txt` header no longer say "wall clock".
  - Blind scan (G-2 (a), OI-137 (9), review M2/M3). `scan()` returns
    `(procs, cause)` and never raises for a `ps` failure. A scan is blind when:
    `ps` cannot be started (any `OSError`: missing, not executable, failed
    fork); it does not finish within `PS_TIMEOUT` = 10 s (its session is then
    killed with `killpg`, and its pipe is not read, because a surviving wrapper
    child could hold it); or its output does not list the main child while
    `Popen.poll()` says the child is running.
    - The first blind scan of an episode logs
      `[runcap] WARNING: watchdog blind (<cause>)`; a usable scan ends the episode
      (`watchdog sees again after N blind scan(s)`).
    - After `BLIND_LIMIT` = 10 consecutive blind scans, runcap kills the tree
      and exits 137 with `[runcap] KILLED: watchdog blind`.
    - The timeout is still checked during blind scans.
    - No warning or fallback message contains the word KILLED.
  - Kill path without `ps` (review M1, minor 7). Every kill path goes through
    `terminate()`: timeout, RSS, blind, signal, unexpected exception (via
    `_cleanup`), and the leftover pass.
    1. SIGSTOP the child's process group (`os.killpg(child.pid, ...)`; the
       child is a session and group leader through `setsid`).
    2. The existing `ps`-based walk for descendants that left the group. If a
       scan is blind the walk stops and logs `<what>: watchdog blind (...);
       falling back to the process-group kill`, where `<what>` is kill,
       cleanup or leftover pass. Pids it had already stopped are still killed:
       they were verified when stopped and cannot exit while stopped.
    3. SIGKILL the process group.

    `_cleanup` also catches its own errors and falls back to the group kill.
    The leftover pass now runs when the scan is blind, when there are leftover
    descendants, or when the group still has members (`killpg(pgid, 0)`).
- **`scripts/gate/run_suite.sh`** (OI-137 (2)): the `mkdir -p` of the parent
  moved after the linked-worktree refusal. It writes `$OUT/source.txt` at the
  start and appends an end record.
- **`scripts/gate/provenance.py`** (new, OI-137 (8), review M6). It prints one
  record with these fields:
  - `commit` (`git -C TREE rev-parse HEAD`) and `branch`;
  - `tree-diff`: a sha256 of `git diff HEAD --binary` plus the names and
    contents of untracked files under `tests/` and `scripts/`, with
    clean/dirty and counts;
  - `installed`: the path and a sha256 of the package the tests import. It is
    found with `pixi run python` and `importlib.util.find_spec('phasic')`,
    which does not import it. `__pycache__` and `*.pyc` are excluded, because
    the test run writes them;
  - with `--against`: `changed since start: <fields>` or
    `unchanged since start`.

  It never fails: an undeterminable field reads `unknown (...)`.
- **`scripts/gate/rerun.sh`** (OI-137 (3)): the old status line is removed with
  `F="$f" awk -F'\t' '$1 != ENVIRON["F"]'` (fixed string). Each call appends a
  `record: rerun` with `files:` to `source.txt`.
- **`scripts/gate/compare.py`**: prints each directory's `source.txt` only when
  it exists. PASS/FAIL logic is unchanged.
- **`scripts/gate/selftest_tools.py`**:
  - Env `SELFTEST_TOOLS` selects the tools under test (default this
    directory). `SELFTEST_RUNCAP` now defaults to `$SELFTEST_TOOLS/runcap.py`,
    and the older runcap cases use it too.
  - `--only NAME,...` selects cases.
  - New cases (i)-(vi). (iii)-(v) copy the tools under test into a throwaway
    git repo. (iv) and (v) use a `pixi` shim that fakes the pytest run and the
    provenance lookup.
- `scripts/README.md`, `OPEN-ITEMS.md` (OI-137 annotated: (2), (3), (8), (9),
  (11) fixed; OI-135 points at the Batch 2 design).

### Deviations from the plan text (for review)

1. **Kill order.** The plan says "first sends SIGKILL to the child's process
   group, then runs the ps-based kill_tree". The implementation sends SIGSTOP
   to the group first and SIGKILL to it last, with the walk in between.
   Reason: with SIGKILL first, a descendant that left the group, and that no
   usable scan had seen yet, is orphaned when its parent dies. On macOS (no
   subreaper) the ppid closure then loses it. Stopping the group first keeps
   the old stop-then-kill guarantee: nothing in the group can fork or exit
   while the tree is walked. The ps-free guarantee is unchanged, because the
   group SIGKILL is always sent, blind or not. Cost: memory is released one
   walk later, at most one `PS_TIMEOUT` when `ps` hangs; the group cannot grow
   meanwhile because it is stopped.
2. **Leftover pass.** It also kills group members that no scan had seen. This
   applies the plan's "every kill path ... leftover pass" literally. It logs
   `killed leftover descendant(s) in the child's process group ...` when only
   the group kill hit something.
3. `--skip-runcap` also skips (i)-(vi), as it already skipped the runcap
   cases. (iii) needs no runcap, but nothing uses `--skip-runcap` in CI.
4. (i) has a third variant from review M2, a `ps` that is not executable,
   besides the two the plan names.

### Residuals (documented, not fixed)

- While `ps` is blind, runcap cannot find a descendant that left the process
  group and was never seen by a usable scan.
- `killpg(child.pid, ...)` after the child was reaped could hit an unrelated
  group if its pid number were reused as a group id within milliseconds. That
  needs a pid wrap-around (macOS and Linux allocate pids sequentially).
  Accepted.
- pytest-timeout's 600 s per test (`pyproject.toml:102`) may still count a
  machine sleep (plan §6; not tested).
- None of the new behaviour has run on Linux yet. That is the `mode=derisk`
  dispatch below.

### Self-tests (i)-(vi) fail on the old tools

Old tools: `git archive 4e4c0047 scripts/gate | tar -x -C $JOB/tmp/old`, then
`SELFTEST_TOOLS=$JOB/tmp/old/scripts/gate python3 scripts/gate/runcap.py
--mb 4000 --timeout 900 -- python3 scripts/gate/selftest_tools.py --only
i,ii,iii,iv,v,vi`. Result: 10 failed checks, rc 1. The output, with tracebacks
cut:

```
FAIL (i) runcap with a ps shim that exits 1: exit 137, 'KILLED: watchdog blind', nothing left  [rc 0 32s left 0 '[runcap] exit 0, peak RSS 0 MB, 31s\n']
FAIL (i) runcap with no ps on PATH: ...  [rc 1 0s left 2 '... FileNotFoundError: [Errno 2] No such file or directory: 'ps'\n']
FAIL (i) runcap with a ps that is not executable: ...  [rc 1 0s left 2 '... PermissionError: [Errno 13] Permission denied: 'ps'\n']
FAIL (ii) time.time() jumping +3600 s: child 'sleep 2' with timeout 10 exits 0, reported < 10 s  [rc 137 '[selftest] time.time() jumps +3600 s after 1 s\n[runcap] KILLED: timeout 10s\n']
FAIL (iii) run_suite refuses --out inside a linked worktree and creates no directory  [rc 2 newparent exists True 'run_suite.sh: refusing --out inside the linked worktree ...']
FAIL (iv) rerun.sh replaces only the rerun file's line (regex collision test_a.py / test_aXpy)  [rc 0 lines ['tests/pytest/test_b.py\t0\t1 passed', 'tests/pytest/test_a.py\t0\t1 passed in 0.01s'] '']
FAIL (v) run_suite writes source.txt at start and end (commit, clean tree, installed, change flagged)  [rc 0 '' '']
FAIL (v) rerun.sh appends a rerun record with its files  [rc 0 '']
FAIL (v) compare.py prints both directories' source.txt  [... GATE PASS]
ok   (v) compare.py prints no source lines for a directory without source.txt
FAIL (vi) hung ps: 'WARNING: watchdog blind (ps did not finish within 10s)', exit 0, no traceback, under 45 s, no hung ps left  [rc 0 61s left 0 '[runcap] exit 0, peak RSS 0 MB, 61s\n']
```

What these show about the old tools:
- With a failing `ps` the old runcap ran uncapped and reported `peak RSS 0 MB`.
- With no `ps`, or a non-executable one, it crashed and left both sleepers
  running ("left 2"). The self-test removed them afterwards; a re-check found
  none left.
- The one `ok` line is a regression guard, meant to pass on both versions:
  old directories print nothing extra.

### Batch 1 gate (local, macOS)

- **Self-test on the new tools.** Command: `selftest_tools.py --old-compare
  <copy of .git/claude-scratch/gate_compare.py>` under runcap (6000 MB).
  Result: **75 ok, 0 failed**, including the 9 `--old-compare` line-for-line
  identity checks, and (i)-(vi) all ok. Duration 74 s, peak 922 MB.
  - The new blind-kill log, read directly:
    `WARNING: watchdog blind (ps output does not list the running child (pid N))`,
    then `kill: watchdog blind (...); falling back to the process-group kill`,
    then `KILLED: watchdog blind`, rc 137, no survivor.
- **Installed build.** This worktree's pixi env had no phasic. I ran
  `pixi run install-dev` under runcap (12000 MB): exit 0, peak 840 MB, 48 s;
  `pyproject.toml` and `pixi.lock` were not rewritten. `src/` and `tests/` are
  identical to `59ddf1a0`, the content of the baseline `.gate_p0a_final`
  (`git diff --stat 59ddf1a0 HEAD -- src tests` is empty).
- **Partial gate**, `/Users/kmt/phasic/.gate_gh_b1_subset`, 10 files:
  test_d4_conditioning_pin, test_exact_grad_rewards, test_exact_grad_joint_index,
  test_exact_grad_discrete, test_exact_grad_formula_mode (1 deselected),
  test_multivariate (2 skipped), test_seeding_design, test_svgd_assumptions,
  test_exact_grad_daisy_final, and test_weight_state_propagation (946 s in the
  sleep-affected baseline; now 4 s).
  - `compare.py .gate_p0a_final .gate_gh_b1_subset --subset`: **GATE PASS**,
    zero "other outcome changes", equal counts (98 passed / 0 failed /
    2 skipped on both sides).
  - Its `source.txt`: commit `a78700b3` (the plan commit; the Batch 1 edits
    were uncommitted, `tree-diff ... dirty (8 changed path(s), 1 untracked
    file(s))`); installed `sha256:835c014f9a6acfb2` (63 files), unchanged
    since start.
- **Killed-file probe** (separate run), `/Users/kmt/phasic/.gate_gh_b1_killprobe`.
  The sleeper (`time.sleep(120)`) was a temporary UNTRACKED file
  `tests/pytest/test_zz_gh_killprobe_sleep.py`, deleted afterwards; no tracked
  file was edited. Run with `run_suite.sh --file-timeout 5 --files <it>`.
  - status.tsv: `137	[runcap] KILLED: timeout 5s`; the last log line is the
    same; 6.5 s in total; nothing left running (`ps`).
  - A first attempt with the sleeper outside the repo (in the job tmp
    directory) did not test anything. pytest's rootdir search walked up into
    the home directory and timed out on a OneDrive path, so the run was a
    collection error (exit 4). It was discarded and the file moved into the
    tree.
- **CI (user push and dispatches, 2026-12-01, on `a18a0d12`): all three as
  expected.**
  - `mode=suite`, run 46715170331: **green**. Aggregate prints `mode: suite`
    and `summary: 0 problem line(s)`. CTest and the equivalence gates are
    green; shards took 13-26 min.
  - `mode=derisk`, run 46715205410: **green**. Aggregate prints
    `mode: derisk` and `summary: 0 problem line(s)` (10 shards, seeding 0
    and 1).
    - `linux-probes` ran `selftest_tools.py` on Ubuntu: **66 ok, 0 failed
      checks**, with (i)-(vi) all ok. That is 75 locally minus the 9
      `--old-compare` checks, which CI does not run.
    - This is the first Linux run of the blind watchdog, the group kill next
      to the subreaper, the sitecustomize clock trick and the throwaway-repo
      cases.
    - The JAX/SVGD probe under RLIMIT_DATA 12 GB: `exit 0, peak RSS 590 MB, 9s`.
  - Probe cycle 6, branch `ci-probe/gh-c6` (commit `539d0916` = the phase 0a
    probe commit `6f56f54b9a` cherry-picked onto `a18a0d12`), run 46715316807
    with `mode=suite`: conclusion **failure** as intended. Aggregate prints
    exactly `killed: tests/pytest/test_zz_ci_probe_c6_sleep.py` and
    `summary: 1 problem line(s)`. Everything else is green (5 shards,
    CTest, equivalence gates). So the monotonic timeout still kills a file on
    Linux, through the unmodified pipeline.
  - Cleanup still to do (user): delete the remote and local branch
    `ci-probe/gh-c6` and its worktree.
- **Batch 1 gate: MET** (plan §5, local and CI; later re-checked after the
  review fixes, see the next section). Next: the short Batch 1
  implementation review (plan §5 Records: one of its own if Batch 2 is
  deferred, otherwise folded into the Batch 2 design review), then a merge to
  master when the user permits.

### Implementation review and fixes (2026-12-01)

Review: [gate-hardening-b1-implementation-review.md](gate-hardening-b1-implementation-review.md),
one Opus reviewer. Verdict SIGN OFF WITH CHANGES: 0 major, 4 minor, 6 nits;
the three declared deviations were judged sound. User decision: (a), fix m1-m4
and nits 1, 3, 4. Changes (scripts only):

- **m1** (a new-session descendant that was seen before `ps` went blind
  survived a blind kill; the residual was stated too narrowly).
  - runcap now records `os.getsid(pid)` when it first sees a descendant.
  - When the kill is blind, it SIGKILLs every seen pid whose session id is
    still the recorded one. No `ps` is needed, and the session id guards
    against a reused pid. runcap's own session is excluded.
  - The residual is now as the findings state it: only a descendant that left
    the group and was never seen by a usable scan can escape.
- **m2** (a hung `ps` delayed the fail-closed kill to about 105 s).
  - The blind limit is now time-based: an episode of at least 5 s of
    monotonic time and at least 2 consecutive blind scans. That is about 10
    scans when `ps` fails at once, and 2 scans (about 20 s) when it hangs. The
    2-scan minimum means one slow `ps` alone never kills a file.
  - A blind kill, and a leftover pass whose scan was blind, skip the second
    `ps` walk (and, on Linux, the reaping scan).
- **m3** (an infinite loop in the `ps` walk when a recorded pid was reused).
  Such pids go into a `skipped` set and are never offered again.
  `PermissionError` is handled next to `ProcessLookupError`.
- **m4** (self-test (vi) had only about 5 s of margin on Linux). The bound is
  `4.5 * PS_TIMEOUT` (45 s); after the m2 fix the path takes about 20.6 s.
- **nit 1**: `scan()` kills its `ps` on any exception (e.g. a trapped signal)
  before re-raising.
- **nit 3**: the self-test removes its temporary directories.
- **nit 4**: the OI-137 note now says "run_suite/rerun outputs" (`sweep.py`
  outputs have no `source.txt`).
- Not changed: nit 2 (a spurious lowercase "killed leftover" log line on
  Linux, harmless), nits 5 and 6 (pre-existing).

New self-test cases, each first shown to FAIL on the Batch 1 tools
(`git archive a18a0d12 scripts/gate`):

```
FAIL (vii) blind kill also kills a new-session descendant seen before ps went blind  [rc 137 8s left new-session 1 in-group 0 ...]
FAIL (viii) hung ps: 'KILLED: watchdog blind' within 35 s (2 hung scans), nothing left  [rc 137 115s left 0 ...]
FAIL (ix) the ps walk returns when a recorded pid's start time changed (pid reuse)  [kill_tree did not return within 20 s]
```

(ix) calls `kill_tree` in-process with a fake `scan()` that reports one real
child and one fake pid whose start time changed; the fake pid is never
signalled.

Self-test on the fixed tools, with `--old-compare`: **78 ok, 0 failed** (96 s,
peak 1077 MB). Nothing was left running and no temporary directories remained.
A direct run with a hung `ps` and a child `sleep 3` takes 20.6 s
(`leftover pass: watchdog blind (...); falling back to the process-group
kill`, then exit 0).

Re-gate: the partial local gate and probe cycle 6 are not repeated, because
the fixes touch only runcap's blind and kill paths, which the self-tests cover
and healthy runs do not take. CI: one `mode=derisk` dispatch on the fix
commit, the only CI job that runs `selftest_tools.py`.

- **Result:** `mode=derisk`, run 46734048305 on `e0b5aaef`: **green**.
  Aggregate prints `mode: derisk` and `summary: 0 problem line(s)`; 10 shards
  (seeding 0 and 1) took 17-34 min.
- **Linux self-test:** `linux-probes` ran `selftest_tools.py` on Ubuntu:
  **69 ok, 0 failed checks** (the 66 of the first derisk run plus
  (vii)-(ix)), with (i)-(ix) all ok. This includes the session-id fallback
  next to the Linux subreaper (vii).
- **JAX probe:** `exit 0, peak RSS 592 MB, 9s`.
- **Batch 1 (with the review fixes): gate MET.** It is ready to merge when the
  user permits.
