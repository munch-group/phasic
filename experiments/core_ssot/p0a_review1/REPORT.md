# Phase 0a sub-plan, review round 1 (Opus, 2026-11-27, plan v1 at e5a038ad)

**VERDICT: CHANGES REQUIRED.** Probes are in this directory:
`patchid_probe.sh/.log`, `linkcount.py/.log`, `seed_probe.py/.log`. The
report was delivered as the reviewer's final message and saved by the main
session.

## BLOCKER

**B1. The Batch 0.3 Linux de-risk cannot run.**
- A workflow file that exists only on a branch cannot be dispatched, and
  pushes trigger only `master` and `stage*`.
- "Today's tools" call an absolute local path, so they cannot run on a
  runner.
- Fix: put the de-risk job into `native-tests.yml` on the branch and run
  `gh workflow run native-tests.yml --ref <branch>` (a user action). Move
  the tooling first.

## MAJOR

- **M1.** The autouse fixture does not seed fixtures with a wider scope
  than one test (module, class, session):
  - `test_log_likelihood_zero_inflated.py:71-79`;
  - `test_log_prob_unified_bit_identity.py:161-185`.

  It also overrides module-level seeds (`test_graph_rewards.py:11`,
  `test_graph_discretize.py:12`).
  Fix: add a `pytest_fixture_setup` hookwrapper; list the module-seeded
  files; make DoD 4 checkable.
- **M2.** OI-121's test takes its data from an unseeded module fixture, so
  it may be OI-061 class rather than pure noise; seed it in 0a and
  re-measure. The rewarded test may stay non-deterministic until 0b
  (OI-022/015).
- **M3.** `rand()` differs between glibc and Apple libc, so seeded data are
  platform-specific. Record outcomes on both platforms.
- **M4.** "10/10" only checks determinism once a test is seeded. Run a seed
  sweep (about 20 seeds) and record pass rates; run determinism checks
  in-suite as well as isolated.
- **M5.** The runcap fix aims at the wrong problem. Linux enforces
  `RLIMIT_AS`, and JAX/OpenMP reserve gigabytes of virtual memory. Use
  `RLIMIT_DATA` only, track the descendant tree by ppid, and record VSZ.
- **M6.** nbsmoke as designed:
  - kernels escape the cap (`start_new_session=True`);
  - relative inputs break (csv and cpp files next to the notebooks);
  - `skip-execution` tags are not honoured;
  - there is no master baseline;
  - the user's modified notebooks are never smoked (needs `--src`).
- **M7.** Shard count and the 35 min target are fixed before anything is
  measured. Single tests of 344-376 s run against a 600 s timeout.
- **M8.** A union-of-shards assertion is needed. The pass/fail step must
  be tested on a failed file, a killed file and an exit-5 file.
- **M9.** The deliberate-failure check never runs: only the tip of a push
  is tested, and `cancel-in-progress` cancels earlier runs.
- **M10.** The link checker's target is unmeetable as stated. There are 14
  more broken links in root files: 9 into `.git/claude-scratch/` that fail
  inside worktrees, 4 `tmp.md`, and 1 untracked `test.py`.

## MINOR

1. §1 figures: the new baseline takes 76.5 min wall, and its peak is
   6009 MB.
2. `set_c_seed` has 6 call sites, not 2.
3. 29 test files call `.sample(` and 11 import `random`.
4. D-3 has 48 candidates, not 54. Exclude master, the current branch and
   the kept worktrees' branches. `origin/*` branches: state their scope.
   Check each tag against the branch tip; keep tags local.
5. Tool equivalence holds only modulo timing. Use synthetic result
   directories that hit each FAIL branch; the renamed hint text breaks
   "byte-identical".
6. The output directory still defaults to inside the tree. Make `--out`
   explicit, outside the tree, and guard the `rm -rf`.
7. Use `LC_ALL=C sort`.
8. Where the baseline was run: the findings say a detached worktree, the
   plan says the main checkout. Reconcile.
9. Strict xfail only for deterministic failures, conditioned on platform.
10. OI-060: assert the exact title ("HPD" also matches "KDE HPD").
11. `scripts/README.md` does not exist: say "create".
12. Note for 0b: seeded data on reward-transformed graphs change there.

## Verified fine

- CI facts: the build takes about 1.5 min.
- `ps -g` semantics on both platforms.
- The seeding mechanism (`seed_probe.log`).
- No xdist, hypothesis or randomly plugins.
- OI-060's cause.
- The four flaky tests are unseeded.
- The patch-id procedure: 15 of 16 unmerged branches match a squash
  commit; `derisk/batchH-final-epoch` does not.
- `.gate_master_p0a` is usable as the baseline.
- No scope leak from 0b, 0c or 1.

## Decisions

The reviewer agrees with D-1(a), D-2(a), D-3(a) and D-4(a), each with the
conditions above.
