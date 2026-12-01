# scripts/

Build, docs and test-infrastructure scripts. The test-gate tools below were
added in refactor phase 0a
([plan](../plans-and-findings/core-ssot-p0a-prerequisites-plan.md)).

## Suite gate (`scripts/gate/`)

Run the suite one memory-capped pytest process per file, and compare two runs
per test.

```bash
# full suite (-m "not slow"), results OUTSIDE any linked worktree
bash scripts/gate/run_suite.sh --out /path/outside/worktrees/.gate_mytag
# compare a candidate run with a baseline run
pixi run python scripts/gate/compare.py BASELINE_DIR CANDIDATE_DIR [--new-file F ...]
# rerun some files into an existing result directory
bash scripts/gate/rerun.sh --out RESULT_DIR tests/pytest/test_x.py
```

- `run_suite.sh`: `--out` is required and is refused inside a linked
  worktree (git-ignored results are deleted with the worktree); nothing is
  created before that check. It replaces an existing directory only if that
  directory carries its marker. Options:
  `--shard I/N --durations FILE`, `--file-timeout S` (default 3000),
  `--mb N` (default 8000), `--list` (print the plan only), `--files F ...`.
  Per-file limits: `file_timeouts.txt`.
- `source.txt` in every output directory (`provenance.py`): the commit,
  branch, a hash of the tree diff (plus untracked files under `tests/` and
  `scripts/`) and a hash of the INSTALLED package the tests import, written at
  the start and the end of `run_suite.sh` (the end record says what changed
  since the start) and appended by every `rerun.sh` call. `compare.py` prints
  it when present.
- `runcap.py`: the memory and time cap around each file. It tries
  `RLIMIT_DATA` and reports `rlimit not applied` where the OS refuses (always
  on macOS, where only the 0.5 s RSS watchdog protects). The time limit and
  the reported seconds use a monotonic clock, so a machine sleep does not
  count (pytest-timeout's 600 s per test may still count it). If `ps` fails,
  hangs (10 s) or stops listing the running child, the watchdog is blind:
  runcap warns at once (`WARNING: watchdog blind`) and, once the episode has
  lasted 5 s and at least 2 scans, kills the tree and exits 137 with
  `KILLED: watchdog blind`. Every kill signals the child's process group (no
  `ps` needed) as well as the descendants `ps` finds outside it; when `ps` is
  blind, every descendant seen earlier that is still in its recorded session
  is killed by pid (no `ps` needed). Only a descendant that left the group and
  was never seen by a working scan can escape.
- `compare.py`: the per-test comparison; `--subset`, `--allow-change NODEID`.
- `sweep.py`: run test node ids once per seed offset (seeding forced on).
- `suite_files.py`, `make_durations.py` / `durations.json`: file list,
  sharding, durations.
- CI pieces: `ci_matrix.py` (mode and matrices), `aggregate.py` (one reason
  line per file), `collect_files.py` (collection plugin), `exit5_allow.txt`,
  `sweep_tests.txt`, `reward_sample_sites.txt`.
- `selftest_tools.py`: synthetic self-test of all the above (no suite run;
  in CI only in the `mode=derisk` `linux-probes` job). `--only NAME,...`
  selects cases; env `SELFTEST_TOOLS=DIR` tests another tools directory, e.g.
  old tools from `git archive <commit> scripts/gate | tar -x -C TMP`, to show
  that a new case fails on them.

## Test seeding

`tests/pytest/_seeding_plugin.py` seeds Python `random` and `np.random` per
fixture and per test body (on by default; `PHASIC_TEST_SEEDING=0` turns it off;
`PHASIC_TEST_SEED_OFFSET` shifts every seed). `scripts/list_sample_sites.py`
checks for unseeded numpy generators and lists the sampling test files.

## Notebooks and docs

- `nbscan.py`: which docs notebooks contain code a phase touches
  (`--src ROOT`, `--patterns FILE`).
- `nbsmoke.py`: execute notebooks on throwaway copies with a pinned library
  and kernel, compared with a baseline library (`--env`, `--baseline-env`).
  It never writes under `--src`.
- `check_md_links.py`: broken relative links in the project Markdown.
