# Gate hardening before phase 0b (OI-137 items, OI-135 measurement)

Status: **v2, 2026-12-01. Batch 1 SIGNED OFF by the user (2026-12-01) and IMPLEMENTED, gate MET (local, and CI 2026-12-01: suite 46715170331 green, derisk 46715205410 green with selftest 66/0 on Linux, cycle-6 probe 46715316807 printing exactly its `killed` line; record and deviations in `gate-hardening-findings.md`). Batch 2 (design v2) needs its own review before it is built.** Base: master `4e4c0047`
(phase 0a merged and closed out). Worktree:
`/Users/kmt/phasic/.claude/worktrees/gate-hardening`, branch
`worktree-gate-hardening`.

## 0. Copy-paste prompt for a fresh session

> Enter the existing worktree with EnterWorktree
> path=/Users/kmt/phasic/.claude/worktrees/gate-hardening (branch
> `worktree-gate-hardening`, plan commits on top of master `4e4c0047`). Read
> `plans-and-findings/gate-hardening-plan.md` (v2; §5 Batch 1 is SIGNED OFF),
> its review `plans-and-findings/gate-hardening-plan-review.md`,
> `OPEN-ITEMS.md` rows OI-135 and OI-137, `scripts/README.md`, and the end of
> `plans-and-findings/core-ssot-p0a-findings.md` (the review and close-out
> sections). Then implement §5 **Batch 1** exactly as specified (runcap clock
> and blind watchdog with a `ps`-free process-group kill; run_suite/rerun/
> compare fixes and `source.txt`; self-tests (i)-(vi), each first shown to fail
> on the old tools from `git archive 4e4c0047 scripts/gate`), run its gate, write
> `plans-and-findings/gate-hardening-findings.md`, commit named paths only, and
> hand me the push and dispatch commands (suite, derisk, cycle-6 probe). Do NOT
> build Batch 2: it needs its own design review first. Rules: memory-cap
> every run with `scripts/gate/runcap.py` (on macOS only the RSS watchdog
> protects); one heavy run at a time; never run a reviewer alongside a test
> run; never edit notebooks; never `git add -A`; keep gate result directories
> outside worktrees (`/Users/kmt/phasic/.gate_*`); you may merge to master with
> `--no-ff` only when I say so, and never push; plans and findings go in
> `plans-and-findings/`.

## 1. Why now

User decision 2026-12-01 (after the phase 0a close-out): a small gate-hardening
batch before the phase 0b sub-plan. Every later refactor phase runs the local
gate and the CI suite many times; defects in the gate tools compound.

## 2. Facts this plan rests on (read from source on `4e4c0047`)

- `scripts/gate/runcap.py` times each file with the wall clock:
  `t0 = time.time()` and `time.time() - t0 > timeout` (lines 219 and 234),
  and reports `{time.time() - t0:.0f}s` (line 263). On 2026-12-01 the Mac went
  into clamshell sleep twice during a local gate (`pmset -g log`: 10:15:33 and
  11:08:13); `test_weight_state_propagation.py` was reported at 946 s while
  pytest said "3 passed in 0.02s". A long enough sleep would make runcap kill
  a healthy file for "timeout".
- On this Mac `time.get_clock_info('monotonic')` is `mach_absolute_time()`,
  which does not advance during sleep; on Linux `time.monotonic()` is
  `CLOCK_MONOTONIC`, which does not count suspend either. [read: clock info
  printed on this machine; the Linux and sleep semantics are documented
  platform behaviour, not tested here.]
- `scan()` (runcap.py:81-100) runs `ps -A -o pid=,ppid=,rss=,vsz=,lstart=`
  and returns `{}` if `ps` fails or prints nothing. The watchdog then sums 0
  bytes and never fires: on macOS the only memory cap is silently off
  (review nit 9 / OI-137 (9)).
- `scripts/gate/run_suite.sh:45` runs `mkdir -p "$(dirname "$OUT")"` before
  the linked-worktree refusal (lines 47-56), so a refused `--out` can still
  leave empty directories in a worktree (OI-137 (2)).
- `scripts/gate/rerun.sh:37` removes a file's old status line with
  `grep -v "^$f	"`, treating the path as a regex (`.` matches any
  character) (OI-137 (3)).
- Gate output directories record no commit: `compare.py` cannot say which
  commit or working tree a directory belongs to; the phase 0a review had to
  infer it from test counts (OI-137 (8)).
- Memory profile of a full local gate (`/Users/kmt/phasic/.gate_p0a_final`,
  207 files, per-file peak RSS from runcap): median 405 MB; 30 files above
  1 GB, 7 above 2 GB, 1 above 3 GB (4954 MB). The machine has 16 GB and 10
  cores. A serial gate takes 70-80 min awake (141 min with sleep); CI's 5
  parallel shards take ~25 min.

## 3. Scope

In: OI-137 items (2), (3), (8), (9), (11); OI-135 as a MEASUREMENT (a
parallel runner behind an explicit flag, compared with a serial gate), after
which the user decides whether parallel local gates replace the "one heavy
run at a time" rule.

Out (stay registered): OI-137 (1), (4)-(7), (10); OI-136 (slow CI tier,
before phase 1); OI-127 (phase 0c); OI-128 and OI-132 (phase 0b sub-plan);
the inference-layer items OI-125, OI-130, OI-131, OI-134. No `src/` change.

## 4. Decisions for the user

**DECIDED 2026-12-01: G-1 (a), G-2 (a); G-3 deferred to after Batch 2 as
planned.** The options are kept below as the record.

- **G-1, timeout clock.** (a) *recommended:* runcap's timeout and its
  reported seconds use `time.monotonic()` (awake time; a laptop sleep no
  longer counts; CI is unaffected because runners do not sleep). (b) keep the
  wall clock and only document it.
- **G-2, a blind watchdog** (`ps` fails or no longer shows the running main
  child). (a) *recommended:* warn on the first blind scan; after 10
  consecutive blind scans (5 s) kill the tree and exit 137 with
  `KILLED: watchdog blind` (fail closed: a run without its memory cap is what
  runcap exists to prevent). (b) warn only, and keep running uncapped.
- **G-3, parallel local gates (OI-135).** This plan only BUILDS and MEASURES
  (§5 Batch 2). Adopting it as the default is a separate decision after the
  measurement, because it changes the "one heavy run at a time" rule.

## 5. Batches

### Batch 1: runcap and gate-script fixes (S)

**runcap (G-1, G-2, and the plan review's majors 1-3):**
- **Clock (G-1).** The timeout and the reported seconds use
  `time.monotonic()`. The exit-line format `[runcap] exit N, peak RSS M MB, Ts`
  is unchanged (`make_durations.py:44` parses it). The docstring
  (runcap.py:15) and the `file_timeouts.txt` header stop saying "wall clock".
- **`ps` can fail in three ways; all count as a BLIND scan.** `scan()` catches
  `OSError` from starting `ps` (missing binary, fork failure under memory
  pressure), gives `ps` a timeout (`communicate(timeout=10)`, killing a hung
  `ps`), and a scan whose output does not list the main child's pid while
  `Popen.poll()` says it is alive is blind too. (An exited, unreaped child is
  still listed by macOS `ps`, so a child exiting between `poll()` and `scan()`
  is not blind; the review checked this.)
- **Fail closed (G-2).** On the first blind scan, log
  `[runcap] WARNING: watchdog blind (<cause>)`. The word KILLED must not appear
  in a warning: `run_suite.sh:76`, `aggregate.py:84-87` and `compare.py:44`
  match it. After 10 consecutive blind scans (about 5 s or more), kill and exit
  137 with `[runcap] KILLED: watchdog blind`.
- **A kill path that does not depend on `ps`.** `kill_tree` finds its targets
  only through `scan()` (runcap.py:132-155), so with `ps` unusable it kills
  nothing. Every kill path (timeout, RSS, signal, blind, unexpected exception,
  leftover pass) first sends SIGKILL to the child's process group
  (`os.killpg(child.pid, SIGKILL)`; the child is a session and group leader
  through `os.setsid()`), then runs the `ps`-based `kill_tree` for descendants
  that left the group (new sessions, orphans), skipping it with a logged
  message if the scan is blind. The leftover pass and `_cleanup` log when they
  had to fall back (review minor 7).

**Gate scripts:**
- `run_suite.sh`: the `mkdir -p` moves after the linked-worktree refusal.
- **Provenance (`source.txt`, OI-137 (8)).** run_suite writes
  `$OUT/source.txt` at START and appends at END: `git -C "$TREE" rev-parse
  HEAD`, the branch, a hash of `git -C "$TREE" diff HEAD` plus the names and
  contents of untracked files under `tests/` and `scripts/`, and a hash of the
  INSTALLED package (the files under the pixi env's
  `site-packages/phasic/`, which is what the tests import; the source tree is
  not, per CLAUDE.md). `rerun.sh` appends its own record with the rerun files.
- `rerun.sh`: removes a file's status line with
  `awk -F'\t' '$1 != ENVIRON["F"]'` (fixed string; `ENVIRON`, not `-v`,
  because `-v` interprets backslash escapes).
- `compare.py`: prints each directory's `source.txt` lines ONLY when the file
  exists, so the `--old-compare` line-for-line check in `selftest_tools.py`
  (lines 108-111) still holds for old directories. PASS/FAIL logic unchanged.

**Self-tests, each shown to FAIL on the old tools first.** Mechanism: extract
the old tools with `git archive 4e4c0047 scripts/gate | tar -x -C <tmp>`; every
new case runs against a tools directory given by env `SELFTEST_TOOLS`
(default: the current `scripts/gate`), extending the existing
`SELFTEST_RUNCAP`; the failing output on the old tools is pasted into the
findings.
- (i) `ps` broken: a `ps` shim on `PATH` that exits 1, and a `PATH` with no
  `ps` at all. Expected: exit 137, `KILLED: watchdog blind`, nothing left
  running (the review reproduced the old runcap crashing with
  `FileNotFoundError` and leaving the child running with ppid 1).
- (ii) clock: a `sitecustomize.py` on `PYTHONPATH` that makes `time.time()`
  jump by +3600 s once 1 s of REAL time has passed (not after a call count;
  a constant offset does not trip the old code). Child `sleep 2`, timeout
  10 s. Old: `KILLED: timeout`; new: exit 0. (Patching `time.time` does not
  touch `time.monotonic`.)
- (iii) a throwaway git repo with its own linked worktree, `--tree` pointing
  at it, and an `--out` inside that worktree whose PARENT does not exist:
  refused, and no directory created (old: the parent is created).
- (iv) `rerun.sh` with a `pixi` shim on `PATH` and a real regex collision
  (status lines for `tests/pytest/test_a.py` and `tests/pytest/test_aXpy`):
  only the rerun file's line is replaced.
- (v) `source.txt` written at start and end, appended by `rerun.sh`, printed
  by `compare.py`; the `--old-compare` check still passes.
- (vi) a hung `ps` (a shim that sleeps): blind after its 10 s timeout,
  warning logged, no crash.

**Batch 1 gate:**
- `selftest_tools.py`: 0 failed checks; (i)-(vi) fail on the old tools
  (output in the findings).
- A partial local gate on ~10 files (`run_suite.sh --files ...`, scratch out
  dir outside worktrees) compared with `.gate_p0a_final` using `--subset`.
  "Identical" means: compare.py PASS, zero "other outcome changes", and equal
  passed / failed / skipped counts. A killed-file probe runs SEPARATELY with
  `--file-timeout 5` on a sleeping test (no tracked file edited); it must end
  `KILLED: timeout` with nothing left running.
- CI (user push + dispatches): `mode=suite` green; one `mode=derisk` dispatch,
  because `selftest_tools.py` runs in CI only in the derisk-only
  `linux-probes` job (native-tests.yml:241-254), so the new runcap behaviour
  is otherwise never self-tested on Linux; and phase 0a probe cycle 6 (a file
  killed by its timeout) repeated on a throwaway branch. Cycles 2, 3 and 5 do
  not exercise runcap's timing or kill paths beyond what the self-tests cover,
  and are not repeated.
- Rollback: Batch 1 is scripts-only; revert its merge commit.

### Batch 2: parallel local gate, measured (M) — design v2, needs its own review

The plan review (majors 7-9, minors 8-10) found the v1 design unsafe; this is
the revised design. **Before it is built, this section gets one more focused
review** (it is new design; Batch 1 does not depend on it).

- **One process tree under one runcap.** `run_parallel.sh` itself runs under
  runcap with the machine budget as its cap (default 12 GB; on macOS the RSS
  watchdog is the only cap). runcap already follows `setsid` children and
  orphans, traps SIGINT/SIGTERM/SIGHUP and, after Batch 1, kills by process
  group without `ps`. So lanes cannot outlive an interrupted launcher (the
  phase 0a M1 failure mode). Inside, each file still runs under its own
  per-file runcap, as in run_suite.
- **Admission by predicted peak, not a kill-everything race.** A scheduler
  starts the next file only if the sum of the predicted peaks of the running
  files plus its own fits the budget. Predicted peaks come from
  `scripts/gate/peaks.json` (per-file peak RSS from a macOS serial gate,
  generated like `durations.json` from the runcap "peak RSS" lines; files
  missing from it count as heavy, i.e. run alone; it goes stale as phase 0b
  changes memory and is regenerated with each new baseline). The outer runcap
  cap remains as the last resort. Peaks reconciled first: the plan's 4954 MB
  (gate `.gate_p0a_final`) vs OI-135's 6.9 GB (an older gate) — use the max
  of recent gates per file.
- **Shared state.** Files that wipe or write shared caches run in an
  EXCLUSIVE slot (nothing else running): at least
  `test_svgd_correctness.py` (deletes `~/.phasic_cache/traces` and the JAX
  cache at import, lines 41-65), files calling `phasic.clear_caches()`
  (e.g. `test_slurm_multi_node_ffi.py:311`), and `test_pull_push_cache.py`
  (fixed `/tmp` path, line 508). The list is found by a grep recorded in the
  findings and kept in `scripts/gate/exclusive_files.txt`. Alternative if the
  list proves long: a per-lane `HOME` and cache directories; decide from the
  grep.
- **Threads.** Both the parallel run and its serial baseline use the SAME
  `OMP_NUM_THREADS` (e.g. 3), so a difference cannot come from thread count.
  XLA's own thread pools are not limited by it; the measurement records CPU
  load, and any pytest-timeout hit is reported, not hidden.
- **Merge step.** Lanes write into `DIR/lane<k>`; the merged directory is
  built by COPYING (rerun.sh runs `rm -f`/`mv` there): `status.tsv` (order
  irrelevant; compare.py keys by file), xml and log files, `untracked.txt`,
  `source.txt`, the `.run_suite_out` marker, and `DONE` only when every lane
  has `DONE` and the outer runcap did not fire. `DIR` itself gets the marker
  and the linked-worktree refusal.
- **Measurement and gate.** A fresh SERIAL baseline on the same commit and
  installed build with the same thread setting, then the parallel run, then
  the parallel run again (determinism). "Identical" as in Batch 1. Record wall
  time, the heavy files' critical path, peak total RSS, `pixi run` start-up
  contention, and watchdog CPU cost. Then the user decides G-3.

### Records and review

- Findings in `plans-and-findings/gate-hardening-findings.md`; OI-137 items
  (2), (3), (8), (9), (11) and OI-135 updated or closed in `OPEN-ITEMS.md`;
  `scripts/README.md` updated.
- Batch 1: implementation review folded into the Batch 2 design review, or one
  short review of its own if Batch 2 is deferred.
- One Opus implementation review after Batch 2 (not alongside any test run).
- Merge to master with `--no-ff` when the user permits; the user pushes.

## 6. Risks

- A monotonic timeout lets a run continue across a sleep: intended. It fixes
  only runcap's clock: pytest-timeout's 600 s per-test net
  (`pyproject.toml:102`) may still count a sleep and fail a test that slept
  through it [not tested]; avoid sleeping the machine during gates, or
  extend this later.
- A blind-watchdog kill could hit a healthy file if `ps` is unavailable for
  about 5 s; accepted (G-2: a run without its memory cap is worse).
- Parallel lanes change CPU contention: timing-sensitive tests may differ;
  the Batch 2 gate requires identical outcomes against a same-settings serial
  baseline, and reports any difference.

## 7. Review dispositions

- v1 → v2 (2026-12-01): one Opus plan review, verdict SIGN OFF WITH CHANGES
  (9 majors, 10 minors, 5 nits; report kept at
  `plans-and-findings/gate-hardening-plan-review.md`). Majors 1-6 and minors
  1-7 folded into Batch 1; majors 7-9 and minors 8-10 redesigned Batch 2,
  which gets its own review before it is built; nits 1-5 folded (contention,
  watchdog CPU, rollback, "about 5 s or more", the honest clock caveat).
