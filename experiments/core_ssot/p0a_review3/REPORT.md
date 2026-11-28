# Phase 0a sub-plan, review round 3 (Opus, 2026-11-27/28, plan v3 at 468c5236)

**VERDICT: CHANGES REQUIRED.** 0 blockers, 2 majors, 10 minors. The report
was delivered as the reviewer's final message and saved by the main
session.

(The brief named `c14d5a34`; that was the pre-amend hash. The reviewer
correctly reviewed the real v3, `468c5236`.)

Probes are in this directory:
- `hp/` and `hookprobe_v3.log`;
- `seed_in_fixture_scan.*`;
- `reap_probe.*`;
- `linkcheck_v3rule.*`;
- `exit5/` and `exit5_probe.log`.

## Part A: round-2 findings in v3

- **Resolved:** M-A (the seeding prototype passes all three design gates
  on pytest 9.1.1), M-B, M-C (in principle), M-D (in text), M-F.
- **Mostly resolved:** M-E.
- **Resolved in structure:** M-G, but see MAJOR 1.
- **Round-2 minors** resolved, except: minor 1 (the count is 39) and
  minor 9 (the gate is vacuous).
- **Round 1:** nothing undone.

## MAJOR

1. **The file-list pathspec drops 151 of 206 test files.** Without the
   `:(glob)` prefix, `**/` needs at least one more directory level, so
   `git ls-files 'tests/pytest/**/test_*.py'` lists 55 files: inference/
   only. The union check is circular, because it compares against the same
   list, so it passes anyway.
   Fix: use `':(glob)tests/pytest/**/test_*.py'`; assert the count equals
   `find`'s; cross-check against `pytest --collect-only`.
   (Confirmed by the main session: 55 / 206 / 206.)
2. **The push/PR path of `python-suite` is unspecified and never tested.**
   `inputs` is empty on push and PR events, so a condition like
   `mode == 'suite'` is false there and those runs could never fail.
   Suite mode's matrix is undefined: does seeding=0 run on every push?
   Every ci-probe cycle uses `-f mode=suite`.
   Fix: set `mode = inputs.mode || 'suite'`; give each mode an explicit
   matrix through a setup job; condition the aggregate per mode; one probe
   cycle with no mode input, or a PR, which must fail.

## MINOR

1. Links: 39 broken, not 38 (one more bare `](.git)` link). The atlas
   links are better fixed by dropping the `plans-and-findings/` prefix.
2. `os._exit(5)` leaves no xml, so it fails through "no usable result".
   Test the allow-list with an empty test file instead.
3. As a Linux subreaper, `waitpid(-1)` can reap the main child (measured:
   rc 3 became 0). Reap only seen orphans by pid.
4. runcap scan:
   - `lstart` is locale-dependent: use `LC_ALL=C` and `maxsplit=4`;
   - the STOP step needs a loop with rescans;
   - signal only pids with a matching start time;
   - VSZ is meaningless on macOS (488 GB for bash): record it on Linux
     only;
   - overhead is fine (about 4% of a core);
   - the macOS orphan gate needs the orphan to sleep first.
5. Eight files seed inside module fixtures. Those seeds no longer reach
   test bodies; list them as expected changes. Also state the teardown
   stream and the unseeded `default_rng()` rule.
6. CI YAML:
   - keep the `native-tests-` prefix in the concurrency group;
   - `overwrite: true` on uploads;
   - the aggregate condition should be `!cancelled()` plus mode and event;
   - sweep needs its own artifact names;
   - gate the CTest and equivalence jobs to suite or non-dispatch runs.
7. Sweep logistics: the test list needs an input or a committed file; loop
   the offsets inside one job per test; §4 is missing the Batch 4 push and
   the tip dispatch.
8. nbsmoke:
   - 57 tracked notebooks: 52 with a python3 kernelspec, 5 with none; 7
     without ids;
   - the notebook set is undefined;
   - no notebook loads the popgen `.cpp` files, and includes resolve
     through the installed package. A symlink tree to `--src` would make
     the baseline compile non-master C: drop it;
   - only model-hub needs the network;
   - set a per-cell timeout.
9. The sample-site gate is vacuous under a global hook. Redefine it:
   no unseeded `default_rng`, `RandomState` or `Generator`, plus a manual
   list of reward-path sites.
10. The seeding test file cannot pass with seeding=0, and it is a new
    file. The cross-process gate needs a plugin module loaded with `-p`.
    State the suite's `--mb` on Linux, where D-4(b) would change Batch 1,
    and that test data depend on node ids.

## Verified fine

- Seeding prototype details: `param_index`, `getfixturevalue`, lazy
  fixtures, hook signatures.
- No hidden RNG sources in the library.
- The concurrency expression's syntax.
- Temporary-HOME isolation of the jupyter directories.
- Dispatching on a branch is valid.
- The decisions are referenced where needed, apart from D-4.
- The DoD, the batch gates and §6 agree, apart from minors 1 and 10.
