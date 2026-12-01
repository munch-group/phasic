# Gate hardening before phase 0b (OI-137 items, OI-135 measurement)

Status: **DRAFT v1, 2026-12-01, not signed off.** Base: master `4e4c0047`
(phase 0a merged and closed out). Worktree:
`/Users/kmt/phasic/.claude/worktrees/gate-hardening`, branch
`worktree-gate-hardening`.

## 0. Copy-paste prompt for a fresh session

> Read `plans-and-findings/gate-hardening-plan.md` (this file),
> `OPEN-ITEMS.md` rows OI-135 and OI-137, `scripts/README.md`, and the end of
> `plans-and-findings/core-ssot-p0a-findings.md` (the review and close-out
> sections). Then implement the batch named in §5 that is not yet DONE, in the
> worktree named above (enter it with EnterWorktree path=...). Rules: memory-cap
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

Changes:
- runcap: `time.monotonic()` for the timeout and the reported seconds (G-1);
  blind-watchdog handling per G-2. The docstring states both.
- `run_suite.sh`: the `mkdir -p` moves after the linked-worktree refusal; it
  writes `$OUT/source.txt` with `git rev-parse HEAD`, the branch, and a hash
  of `git status --porcelain` (plus "dirty"/"clean").
- `rerun.sh`: fixed-string match on the first field (awk `$1 != f`).
- `compare.py`: prints both directories' `source.txt` (or "unknown" for older
  runs) above the verdict; no change to the PASS/FAIL logic.
- `selftest_tools.py`: new cases, each shown to FAIL on the old code first:
  (i) a `ps` shim on `PATH` that fails makes runcap exit 137 with
  `KILLED: watchdog blind` and leaves nothing running (needs runcap to call
  `ps` by name, which it does); (ii) runcap's timeout uses the monotonic
  clock (checked by running runcap with a `sitecustomize.py` on `PYTHONPATH`
  that makes `time.time()` jump forward by an hour: with the fix, no kill; on
  the old code, a timeout kill);
  (iii) `run_suite.sh --out` inside a linked worktree creates no directory;
  (iv) `rerun.sh` on a path containing `.` replaces only its own status line;
  (v) `source.txt` is written and printed by `compare.py`.

Gate:
- `selftest_tools.py`: 0 failed checks; the new cases fail on `4e4c0047`.
- A partial local gate (`run_suite.sh --files` on ~10 files incl. the probe
  of a killed file via `file_timeouts.txt`, in a scratch out dir) compared
  with the same files of `.gate_p0a_final`: identical outcomes.
- CI (user push + dispatch): `mode=suite` green, and a repeat of phase 0a
  probe cycle 6 (a file killed by its timeout) on a throwaway branch, since
  runcap's kill path changed. Cycles 2, 3, 5 do not exercise runcap's timing
  and are not repeated.

### Batch 2: parallel local gate, measured (M)

- New `scripts/gate/run_parallel.sh --out DIR --lanes N` (default N=3):
  - files whose recorded peak RSS (new field in `durations.json`? no: a
    separate `scripts/gate/peaks.json`, generated like `durations.json` from
    a serial gate) is above 2 GB run in ONE serial "heavy" lane; the rest are
    split over N lanes by duration (reuse `suite_files.py`);
  - each lane is an ordinary `run_suite.sh` into `DIR/lane<k>`;
  - a global guard (a small Python watchdog) sums the RSS of all lanes and
    kills everything above a total cap (default 12 GB), exit 137;
  - `OMP_NUM_THREADS` per lane = cores / (lanes + 1);
  - a merge step writes `DIR/merged/` (status.tsv, xml, logs, DONE) so
    `compare.py` reads it as one run.
- Measurement: one full parallel gate on master content, compared with
  `.gate_p0a_final`; record wall time, peak total RSS, and any outcome change.
  Repeat once to check determinism.
- Gate: identical outcomes to the serial gate (compare.py PASS with no
  allowed changes); total RSS never above the cap; selftest cases for the
  merge step and the global guard.
- Then the user decides G-3 (adopt as the default local gate, keep opt-in, or
  drop).

### Records and review

- Findings in `plans-and-findings/gate-hardening-findings.md`; OI-137 items
  (2), (3), (8), (9), (11) and OI-135 updated or closed in `OPEN-ITEMS.md`;
  `scripts/README.md` updated.
- One Opus implementation review after Batch 2 (not alongside any test run).
- Merge to master with `--no-ff` when the user permits; the user pushes.

## 6. Risks

- A monotonic timeout lets a run continue across a sleep: intended.
- A `ps` hiccup could now kill a healthy file (G-2 (a)); 10 consecutive
  blind scans (5 s) makes a transient failure very unlikely to trigger it.
- Parallel lanes change timing and CPU contention: timing-sensitive tests
  may behave differently; the Batch 2 gate requires identical outcomes, and
  any difference is reported, not hidden.
