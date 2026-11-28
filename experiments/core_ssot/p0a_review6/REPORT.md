# Phase 0a sub-plan, review round 6 (Opus, 2026-11-28, plan v6 at 671508ab)

**VERDICT: SIGN-OFF.** No blockers, no majors; 7 minors. The report was
delivered as the reviewer's final message and saved by the main session.

Probes are in this directory:
- `probeA/`, with `probeA.log` and `probeA_design.log`;
- `killcodes.log`;
- `importorskip_scan.log`;
- `lock_linux64.log`;
- `atlas_links.py` and `atlas_links.log`.

## Part A

All round-5 findings are resolved. Coherence residue:
- Batch 1 still has the "If D-4(b)" sentence;
- §3 lists D-6 before D-5;
- §2.6 has a line-wrap orphan;
- the atlas backtick fixes at lines 47 and 102 hide nothing;
- "Size S" is stale (minor 6).

## MINOR

1. **The in-process seeding design gates cannot be implemented as
   written.** Turning seeding on inside a test (`monkeypatch.setenv`) comes
   too late for session fixtures, and comparing a whole-file run with an
   isolated run needs two runs (`probeA_design.log`).
   Fix: skip those tests unless `PHASIC_TEST_SEEDING=1` is set from
   outside; run the cross-run properties as subprocess pytest runs against
   the real conftest; the Invocations gate is the authoritative check of
   session seeding.
2. **Aggregate reason lines are not defined as one per file.** A killed
   file is also "unusable". runcap's kill gives rc 137 with a KILLED line;
   a SIGKILL from inside the test gives rc 247 with none
   (`killcodes.log`).
   Fix, a classification order: `killed` > `unusable` > `module-skipped` >
   `exit5-not-allowed` > `failed`, one line per file; drop "timed-out" as
   a separate category.
3. **`aggregate.py` has no local gate.** Add a synthetic gate in Batch 1.
4. **The post-fix link gate cannot see links still hidden by a stray
   backtick.** Assert that markdown-it renders 24 atlas links; drop the
   fixes at lines 47 and 102.
5. **pytest-timeout's marker takes no `reason` keyword**
   (`_parse_marker`: TypeError). Put the reason in a comment next to the
   marker. Cycle 6's sleeper should sleep about 300 s.
6. **Proportionality** (the user decides). "Size S" is stale: about 12
   scripts, 3 CI modes, 6 probe cycles, about 10 user actions. With minor 3
   in place, cycles 1 and 4 can move to the local synthetic gate. Relabel
   the phase M, or trim. Consider a generous derisk file timeout of about
   5400 s.
7. **Nits:**
   - the six exact sampler names match 30 files; the regex finds 31,
     including `sample_path_conditioned_ffi`, which takes an explicit
     seed;
   - select sentinels by node id, not `-k`;
   - shard 1 was chosen arbitrarily;
   - `sweep.py` must set `PHASIC_TEST_SEEDING=1` itself.

## Verified fine

- The global registration from the non-root conftest: 10 invocation
  variants, identical seeded draws in all of them.
- `timeout(0)` disables pytest-timeout.
- A runcap kill hits only that file's process (rc 137, KILLED).
- Every importorskip dependency is in the linux-64 lock.
- The 3 exit-5 files contain no tests.
- The link targets; 37 broken links.
- Master is current.
