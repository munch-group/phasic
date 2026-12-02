# Implementation review: gate-hardening Batch 1 (`a78700b3..f9600f35`)

One Opus reviewer, 2026-12-01, run with no test run alongside. It was given
the diff, the plan (§5 Batch 1), the plan review and the findings (as claims
to verify). Tags: [read] = file:line, [run] = reproduced in the job scratch
directory, [guess].

## Verdict: SIGN OFF WITH CHANGES

The reviewer found nothing major. The runcap kill paths, the blind
predicate, the monotonic clock, provenance, the rerun awk and the compare.py
gating behave as specified, and the reviewer reproduced the central cases.
There are four minors: a residual stated too narrowly (with a cheap fix that
closes it), a weak blind limit when `ps` hangs, a pre-existing hang that the
new kill order makes slightly worse, and a thin timing margin in self-test
(vi).

The three declared deviations are judged sound:
- SIGSTOP the group first and SIGKILL it last: better than the plan's
  "SIGKILL first", because the tree stays intact while it is walked.
- The leftover pass also kills the group: a literal application of "every
  kill path".
- `--skip-runcap` also skips (i)-(vi): harmless; nothing in CI or the README
  passes it.

## Major
None.

## Minor

### m1. A descendant outside the group that was seen before the scans went blind survives "KILLED: watchdog blind"
- **Problem.** When `ps` is blind, `kill_tree` stops at its first scan, so
  only the group SIGKILL is sent (runcap.py:192-195, 236-240). A descendant
  in its own session is not in that group. Even when earlier usable scans
  recorded it in `seen`, nothing kills it. The docstring (runcap.py:40-42) and
  the findings' residual mention only descendants "never seen by a usable
  scan", which understates the gap. The plan review's M1 proposed a fallback
  based on `seen`; it was not built.
- **Evidence.** [run] A `ps` shim that runs the real `ps` 4 times and then
  exits 1. The child starts one `sleep` with `start_new_session=True` and one
  ordinary `sleep`. runcap printed `KILLED: watchdog blind` and exited 137;
  `/bin/sleep 41.913` survived (ppid 1, pgid = its own pid); the in-group
  sleep was killed.
- **Failure scenario.** A test, or a library it calls, starts a process in a
  new session, and then `ps` fails, which is likely under memory pressure.
  The file is reported as handled while that process runs uncapped. [read]
  No current test or `src/phasic` code uses `setsid` or `start_new_session`,
  so exposure today is low.
- **Fix.** When a scan first records a pid, also store `os.getsid(pid)`. When
  the walk is blind, SIGKILL every `seen` pid whose `os.getsid(pid)` still
  equals the stored value (a guard against pid reuse; no `ps` needed). At
  minimum, correct the residual text in runcap.py:40-42, the findings and the
  README.

### m2. A hung `ps` delays the fail-closed kill to about 100 s or more, and `terminate` then waits up to 10 s more
- **Problem.** `BLIND_LIMIT` counts scans, not time (runcap.py:313-318). With
  a hung `ps` each scan takes `PS_TIMEOUT` = 10 s, so the kill comes after
  about 10 × (10 + 0.5) ≈ 105 s with no RSS measurement in that window. After
  that, `terminate` → `kill_tree` scans again and can wait another 10 s
  before the group SIGKILL (runcap.py:236-240). [read]
- **Failure scenario.** `ps` hangs mostly in a swap storm, which is exactly
  when the cap matters. The memory cap is off for about 105 s, and the kill
  then waits up to 10 s more; the group is stopped during that wait, so it
  cannot grow, but its memory is not released.
- **Fix.** Make the limit time-based: kill once a blind episode has lasted at
  least 5 s of monotonic time. When the reason is "watchdog blind" (or the
  last scan timed out), skip the walk and send the group SIGKILL at once.

### m3. A pre-existing infinite loop in `kill_tree` now leaves the group stopped forever
- **Problem.** A pid in `new` whose start time differs from `seen[pid]` is
  skipped with `continue` but never added to `stopped`. It therefore appears
  in `new` on every pass, and `while True` never ends (runcap.py:197-209).
  [read; confirmed by the implementer from the code] The old code had the
  same loop. What is new is that the group has already been SIGSTOPped and
  its SIGKILL comes after the walk (runcap.py:236-240), so runcap hangs while
  holding a stopped tree. Separately, `os.kill` catches only
  `ProcessLookupError`. A `PermissionError` (a descendant whose uid has
  changed) escapes to `_cleanup`, so the file ends with a traceback and rc 1
  instead of a `KILLED` line. [read]
- **Failure scenario.** A pid recorded in `seen` is reused by a new
  descendant (the pid counter wraps during a long file). The next kill then
  hangs runcap indefinitely, and the timeout no longer helps because the code
  is already past it. Rare, but the gate never finishes.
- **Fix.** Keep a `skipped` set and exclude it from `new`. Catch
  `PermissionError` next to `ProcessLookupError` (lines 206 and 219).

### m4. Self-test (vi) has only about 5 s of margin on Linux
- **Problem.** On Linux the path takes four hung scans: the scan in `watch`,
  the leftover scan, the scan inside `kill_tree`, and the `reap_orphans` scan
  (runcap.py:312, 354, 237, 363). That is about 40.5 s against the test's
  bound of `dt < 45`. On macOS it takes three scans, about 30 s. [read]
- **Failure scenario.** A slow, loaded GitHub runner makes the derisk run
  flaky.
- **Fix.** Derive the bound from `PS_TIMEOUT` (for example
  5 × `PS_TIMEOUT`), or raise it to 60 s. (The m2 fix also shortens this
  path.)

## Nit
1. **A signal during a hung scan leaks that `ps`.** If SIGINT or SIGTERM
   arrives inside `p.communicate` (runcap.py:138), `_Interrupted` propagates
   and the `ps` session is never killed. [run] The shim and its `sleep`
   survived with ppid 1. Fix: in `scan()`, call `_kill_ps(p)` on
   `BaseException`, then re-raise.
2. **Spurious leftover kills on Linux.** An orphan that becomes a zombie child
   of the subreaper after the last `reap_orphans` keeps the group alive.
   `killpg(pgid, 0)` then succeeds, and a healthy run logs "killed leftover
   descendant(s) ..." [guess]. Harmless, because the word is lowercase and the
   exit code passes through. Optional fix: reap orphans before the probe.
3. **The self-test leaves its temporary directories** (`selftest_i_*` …
   `selftest_vi_*`) in TMPDIR. [run] Remove them with `shutil.rmtree`.
4. **OI-137 overclaims.** It says "every gate output has `source.txt`", but
   `sweep.py` outputs (the CI sweep and rerun jobs) do not. [read sweep.py,
   native-tests.yml:197,231] Say "run_suite and rerun outputs".
5. **A relative `--out` splits the record.** With a relative `--out` and a
   working directory other than `TREE`, the start record is written before
   `cd "$TREE"` (run_suite.sh:68) and the end record after it
   (run_suite.sh:75, 86), so the two land in different files. The xml and log
   files already have this problem. [read]
6. **Second-signal window.** A second signal between `_on_signal` raising and
   `_cleanup` installing `SIG_IGN` escapes uncaught (runcap.py:295-296).
   Pre-existing; the window is tiny. [read]

## Checked and found sound
- **The blind predicate** (runcap.py:154). Zombies stay listed on macOS [run:
  listed as `ZN`]. SIGKILL and SIGSTOP to a zombie succeed, so zombies cannot
  make the walk loop [run]. The episode counter resets on a usable scan, the
  warning is logged once per episode, and the timeout is still checked while
  blind (line 333). [read]
- **Every kill path goes through `terminate`.** Reproduced [run]:
  - `ps` exiting 1, then SIGTERM to runcap: rc 143, `cleanup: watchdog blind
    ...` logged, both in-group sleeps killed;
  - a hung `ps`, then SIGTERM: rc 143 after 10 s, the tree killed;
  - a leftover in-group sleep after `exit 3`: rc 3, the sleep killed, the
    exit line printed last.
- **The group kill covers real runs.** Under `pixi run python` the Python
  process is in pixi's process group, whose pgid is pixi's pid, i.e. runcap's
  child. [run]
- **No runcap line except the final one contains `KILLED`** (checked: the
  warning, fallback, leftover and cleanup messages). The exit-line format still
  matches `make_durations.py:44`. [read]
- **provenance.py.**
  - It reads `--against` before printing (provenance.py:134).
  - Every field catches its own errors, so it cannot fail the gate.
  - The installed hash covers `phasic_pybind*.so`, which is inside
    `site-packages/phasic/`; the extension links only mpfr, gmp, omp and
    libc++. [run]
  - `__pycache__` is gitignored, so test runs do not change `tree-diff`.
    [read .gitignore:15]
  - The real subset run recorded "unchanged since start". [read]
- **run_suite.sh and rerun.sh.** The `mkdir` comes after the refusal [run
  (iii)]. The awk `ENVIRON` fixed-string match works [run (iv)].
- **compare.py.** It prints source lines only when `source.txt` exists, and
  the PASS/FAIL code is untouched (the diff is additive only). [read]
- **Self-tests (i)-(vi):** 11/11 ok (55 s, nothing left running) [run]. Each
  case is non-vacuous:
  - (i) would leave 2 sleepers without the group kill;
  - (vi) would leave the shim's sleep without the session kill of `ps`;
  - (ii)'s jump happens after 1 s of real time;
  - (iii)'s `--out` has a parent that does not exist.
- **Records.** The README and findings match the code, except for the
  residual (m1) and the OI-137 wording (nit 4).

The reviewer left nothing running. Its scratch files are in the job scratch
directory; no repository file was changed.

## Disposition
User decision 2026-12-01: (a), fix m1-m4 and nits 1, 3 and 4. Done; see
`gate-hardening-findings.md`, "Implementation review and fixes". Nit 2 is
harmless and nits 5 and 6 are pre-existing; none of the three was changed.
