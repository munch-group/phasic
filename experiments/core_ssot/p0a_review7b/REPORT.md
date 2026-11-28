# Phase 0a sub-plan v7, independent review B: CI, gates, scope (Opus, 2026-11-28, ea4f8d19)

**VERDICT: SIGN-OFF.** No blockers, no majors; 8 minors. The report was
delivered as the reviewer's final message and saved by the main session.

Probes:
- `native-tests.draft.yml`: a draft of the workflow, which PyYAML parses
  (`yaml_parse.log`). actionlint is not available offline.
- Read-only `gh`: master's native-tests runs are green; `install-dev` takes
  42 s on the runner.

## MINOR

1. **Cycle 5 must explicitly require a red aggregate and a printed
   resolved mode `suite`.** `aggregate.py` prints the mode first, and fails
   closed on an unknown or empty mode.
2. **Cycle 3:** pixi may return 137 for a signalled child on Linux, where
   it returned 247 on macOS. Key `killed` on runcap's KILLED marker ONLY;
   drop "or rc 137".
3. **rc 1 with an all-green junit** (or rc 0 with failures) gets no reason
   line. Add both to `unusable`.
4. **No explicit timeouts.** Set a step-level `timeout-minutes` (e.g. 330)
   below the job limit of 360 min, so the `if: always()` upload still runs,
   and set the job's `timeout-minutes` explicitly. In derisk mode the
   5400 s file limit times several hangs could exceed the job limit.
5. **The sweep aggregate does not check the expected test count.** Print
   "missing table: <test>" (record only).
6. **Artifact names and paths need sanitising:** a collision-free sweep
   slug (sanitised node id plus crc32); no node ids in file names; offset
   subdirectories named by offset only.
7. **Gate mapping gaps:**
   - the post-fix link state is not gated in Batch 4 or §6;
   - nbsmoke's per-cell timeout, network skip list and `skip-execution`
     handling are not gated in Batch 1;
   - the dispatch-aware concurrency key is never exercised: dispatch the
     cycles back to back;
   - the provisional `durations.json` (from `.gate_master_p0a` junit,
     committed in Batch 1) is never named.
8. **Scope and records:**
   - state that 0a's affected-notebook list is empty, and record the
     nbscan output (master §0);
   - list the deletion of the local probe branches in §4.4;
   - the 422 fallback implies a user push of master;
   - §6: the final `suite` dispatch must run on the exact commit that is
     merged.

## Verified fine

- Mode resolution (`|| 'suite'`).
- A job-level `if:` before an empty `fromJSON` matrix.
- `fail-fast: false` and `!cancelled()`.
- The concurrency expression, with no collisions.
- Triggers: `stage*` matches; `ci-probe/*` and `refactor/*` trigger
  nothing; no other workflows fire.
- Dispatch on a branch.
- Artifacts: unique names with `overwrite`; pattern downloads; within
  limits.
- Cycles 2, 3, 5 and 6 each pass only for their stated reason (with
  minors 1 and 2 applied).
- All 40 `importorskip` sites resolve on linux-64.
- §4 lists every user action, and no assistant GitHub write is hidden.
- Scope: row 0a is fully delivered; nothing leaks from 0b, 0c or 1.
