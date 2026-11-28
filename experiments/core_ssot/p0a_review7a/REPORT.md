# Phase 0a sub-plan v7, independent review A: implementability (Opus, 2026-11-28, ea4f8d19)

**VERDICT: SIGN-OFF.** No blockers, no majors; 10 minors. The report was
delivered as the reviewer's final message and saved by the main session.

Probes:
- `collect_full.*`, `plug/collect_files.py`: a working collection-plugin
  prototype;
- `links.*`: 37 links confirmed;
- `importdraws.*`;
- `ps_self_probe.*`.

## MINOR

1. **Batch 0.2 needs runner tools that only Batch 1 builds.** `gate2.sh`
   writes inside the tree (and `.git/` paths are refused in isolated
   sessions). Build `run_suite.sh`, `runcap.py` and `sweep.py` uncommitted
   first, or move them ahead.
2. **Batch 2 has no mechanism for "3 of 3" reruns or for reruns without the
   rlimit.** Fix: runcap `--no-rlimit`, plus a `rerun` dispatch mode taking
   node ids, listed in §4.1.
3. **runcap's kill loop never converges:** each rescan's own `ps` shows up
   as a new child (`ps_self_probe.log`). Exclude runcap's own `ps` pid;
   define descendants as the closure from {runcap, main child} ∪ every pid
   seen so far.
4. **The reaping safeguard is tested only on macOS,** where the bug cannot
   occur. Add "rc preserved with orphans" to the Linux probes, and place the
   Linux probes in a named workflow step.
5. **In-process design tests skip on the literal environment variable,**
   so they stay skipped in Batch 3, and `compare.py` fails on "new tests not
   passing". Skip on the EFFECTIVE value. Reword the Batch 1 "forces seeding
   on" sentence.
6. **`compare.py` needs `--subset`** (filter the baseline to the
   candidate's files) **and `--allow-change NODEID`.**
7. **`aggregate.py`:**
   - rc 1 with no junit failure → `unusable`;
   - define how module-skips are detected per file;
   - add a disjointness check across shards.
8. **nbsmoke:**
   - one runcap per notebook;
   - compare exception type and message, and count unverified cells per
     notebook (with `allow_errors`);
   - fresh copies for each run;
   - define the cell-key gate's comparison;
   - `all` must use a `:(glob)` pathspec (else 56 of 57).
9. **`run_suite.sh` should warn about untracked `test_*.py` files.**
10. **Smaller decisions:**
    - the provisional `durations.json`: who builds it, and its format;
    - `run_suite.sh --list`;
    - synthetic probe files must be git-tracked;
    - `--out` compared by realpath;
    - bash 3.2 compatibility (JSON handled in python3).

## Verified fine

- The collection plugin design (prototype: 8 s, 414 MB).
- No duplicate basenames.
- The 206-file pathspec.
- The 37-link count.
- The seeding design: no import-time draws, no addresses in node ids, no
  xunit seeders, C `rand()` only in the six samplers, no unseeded
  generators, the hookwrappers nest correctly.
- OI-060 titles.
- importorskip dependencies present.
- Triggers.
- The base difference touches only `OPEN-ITEMS.md`.
- Note: the gates must use a worktree environment after `install-dev`.
  The main checkout's installed phasic predates Plan A.
