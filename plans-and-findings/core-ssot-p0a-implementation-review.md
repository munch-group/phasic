# Phase 0a implementation review (branch refactor/p0a-prerequisites, tip 39631e2d)

**Verdict: CHANGES REQUIRED.** One major finding with a small fix (runcap does not
clean up when it is itself interrupted). No blockers. 12 minors and 10 nits. The
CI pipeline itself held up: I found no way for a suite run to go green while a
test file failed, was killed, never ran, ran twice or produced no usable result.

Scope checked: `git diff master...39631e2d`. `git diff master -- src/` is empty
(verified). Read: the plan sections §2, §4, §5, §6 and §11; the findings to the
end; the register rows; scripts/README.md; every gate script; the workflow; the
seeding plugin, conftest and design test; and every changed test. Checks I ran:
`selftest_tools.py` (0 failed), synthetic aggregate cases (scratch
`agg_cases.py`), run_suite's two refusals, `check_md_links.py` (0 broken),
`list_sample_sites.py` (0 problems), a durations-vs-git-list check (207 = 207),
read-only `gh run view` on 46521843288 and the four r3 probe runs, and the CI
artifacts in `.ci_p0a_balance/46486769112`.

Provenance key: **[read]** = read from source at the cited line; **[run]** =
reproduced by a command; **[guess]** = inference, not verified.

---

## Blockers

None.

## Majors

### M1. runcap leaves its capped child running, with no watchdog, when runcap itself gets SIGINT or SIGTERM
- **Where:** `scripts/gate/runcap.py:62` (`os.setsid()` puts the child in its own
  session) and `:172-188` (the watch loop). No signal handler anywhere in the
  file. [read]
- **Failure scenario:** a user presses Ctrl-C during a local
  `run_suite.sh`/`rerun.sh`/`sweep.py`/`nbsmoke.py` run, or a parent sends
  SIGTERM (for example `timeout`, or an agent's harness). The terminal's SIGINT
  reaches bash and runcap, but not the pytest/pixi child, because that child is
  in its own session. runcap dies with `KeyboardInterrupt` and the loop stops.
  The child is re-parented to launchd and keeps running with no RSS watchdog. On
  macOS that watchdog is the ONLY memory cap, so this reopens the 38 GB-crash
  class that runcap exists to prevent.
  - [run]: `runcap.py --mb 100 --timeout 60 -- sleep 51`, then SIGINT to runcap.
    runcap exits with -2, and `ps` shows `10967 1 sleep 51` still alive.
  - The same happens with SIGTERM (`sleep 48`, ppid 1).
  - CI is not affected: the runner kills orphan processes at job end [guess,
    based on the "Cleaning up orphan processes" line in the job log].
- **Fix:** install handlers for SIGINT, SIGTERM and SIGHUP that run
  `kill_tree(me, child.pid, seen)`, print `[runcap] KILLED: signal N`, and exit
  128+N. Wrap the main loop in `try/finally` so an unexpected exception also
  kills the tree. Add one self-test case: SIGINT to runcap leaves nothing
  behind. Per plan §6, a commit after group 2 needs a new `suite` dispatch.

---

## Minors

### m1. Records claim the suite runs "on every push"; it runs only on pushes to master and `stage*`
- `.github/workflows/native-tests.yml:18-19` has `push: branches: [master, "stage*"]`. [read]
- Three records contradict it:
  - the same file's header comment, lines 11-13, says "run on every push, pull request and dispatch";
  - OPEN-ITEMS.md:275 (OI-062) says "now run on every push, pull request and dispatch";
  - findings §Batch 4 says "CI on push/PR".
- **Failure scenario:** a reader trusts that a feature-branch push is gated. It
  is not: the green run 46521843288 was a `workflow_dispatch` [run]. The
  behaviour matches plan §2.5 ("push and PR events"), which never promised every
  branch.
- **Fix:** reword the records ("pushes to master/stage*, every PR, dispatch").

### m2. The Linux strict xfails, and the OI-125 pin, accept ANY exception; the Linux discretize pins are vacuous as regression gates
- `test_gate_discretize_pins.py:33-35` (`LINUX_ULP_XFAIL`, applied to 20 of 22
  cases plus `test_epoch_output_matches_record`). [read]
- `test_fd_domain_steps.py:42-49`. [read]
- `test_svgd_correctness.py:271` (OI-125 pin). [read]
- None of these use `raises=`.
- **Failure scenarios:**
  - **(a) Discretize pins.** A real discretize regression on Linux fails these
    21 bit-exact pins exactly as the 1-ulp difference does. It is reported
    XFAIL, so CI is green. These are refactor equivalence gates, and on Linux CI
    they now check nothing; only the macOS local gate guards them. `raises=`
    cannot fix this, because both failures are AssertionErrors. Only a
    per-platform record or a tolerance can, which is the open OI-128.
  - **(b) OI-125 pin.** An API break (for example an `ExpStepSize` rename), a
    pytest-timeout firing inside a hang, or any other exception also counts as
    the expected xfail. The pin goes vacuous silently.
  - The CI evidence cannot show WHY the Linux pin fails. The junit xml and the
    `-rA` log of run 46486769112, shard 3, record only
    `XFAIL ... - <reason>` (193 s). So the findings' "the Linux pin is checked
    by the suite dispatch" proves only that it raised something.
- **Fix:**
  - add `raises=AssertionError` to the OI-125 pin;
  - have the pin print mean/sd before asserting, so the log shows the numbers;
  - add `raises=` with the compile error's exception type to the class-A
    markers;
  - state in OI-128 that Linux CI gives no regression coverage for those 21
    tests until it is resolved.

  The marker classes themselves were decided by the user; this concerns only
  their precision.

### m3. The two front-door SVGD tests now run in no gate at all
- `inference/test_exact_grad_callback_mode.py:311-317` and
  `test_exact_grad_formula_mode.py:336-341` say the tests run "in slow-tier
  runs", and OI-134 repeats it. [read]
- No such tier exists:
  - CI runs only `-m "not slow"` (`run_suite.sh:20`, `MARK="not slow"`;
    workflow line 160 passes no `--marker`);
  - the local gate uses the same default;
  - the sweep list does not include them.
- **Failure scenario:** the batch-E-lesson tests (real particle initialisation)
  can regress unnoticed indefinitely.
- **Fix:** register an explicit open item for a slow-tier run (or a periodic
  `--marker slow` dispatch), or change the comments to "run only by hand".

### m4. The §6 local gate was not rerun on the final content, and the findings do not say so
- `.gate_p0a_b4/status.tsv` shows `test_exact_grad_callback_mode.py ... 14 passed`
  and `formula ... 15 passed`, so it predates both `bde9a648` and `39631e2d`
  (which mark 2 tests slow). [run]
- A compare of the final tip against `.gate_master_p0a` would report 2
  "tests disappeared" without `--allow-change` for those node ids.
- Plan §6 requires the local gate with "nothing beyond the listed and resolved
  changes".
- **Fix:** record the two deselections as approved changes (the node ids plus
  `--allow-change`), and either rerun the gate on the merge commit or state
  explicitly why the tests-only delta does not need one.

### m5. The findings stop before the final round
- `core-ssot-p0a-findings.md:527-528` ends with "Next: a new suite dispatch on
  the new tip, then all four probe cycles again (*-r3)". [read]
- The results that satisfy §6's CI items are not recorded:
  - the green suite run 46521843288 on 39631e2d;
  - the r3 cycles 46527176901 (c2: `exit5-not-allowed` plus the listed
    `collection-mismatch`), 46527197067 (c3: `unusable`), 46527167201 (c5, push
    event: mode suite, `failed`) and 46527211850 (c6: `killed`).
- All four r3 cycles pass their reason-line criterion, and each probe commit's
  parent is 39631e2d. [run]
- **Fix:** add a "Batch 4 rerun round 2 (base 39631e2d)" section.

### m6. The OI-129 register row is stale
- OPEN-ITEMS.md:270 says "FIXED on branch `fix/oi129-mpfr-snprintf` ... closes
  when merged to master". [read]
- master already has the fix (`9a5b8ca7`), and this branch merged it (`175e3e35`).
- **Fix:** move it to Closed with the merge hash.

### m7. The empty affected-notebook list required by §11.11 is not recorded in the findings
- Plan §11.11: "its affected-notebook list is EMPTY; the nbscan.py output proving
  it goes into the findings".
- The findings mention nbscan only as a Batch 1 tool gate (line 201). [read]
- **Fix:** run `nbscan.py` against the branch diff and paste its (empty) output.

### m8. `aggregate.py` misattributes problems in derisk mode when a whole seeding group is missing
- `aggregate.py:114-115`: the groups are inferred from the artifacts present,
  and `per_group = expected // len(groups)`. [read]
- [run] (scratch case `derisk_s0_missing`): with all s0 artifacts absent and
  `--expected-shards 4`, it prints `missing-shard: suite-derisk-s1-shard3/4`
  (shards that never existed) and no s0 line.
- Record-only mode, so no false green, but the record is misleading.
- **Fix:** take the groups from the mode (`suite` → {1}, `derisk` → {0,1}), not
  from the artifacts.

### m9. `list_sample_sites.py` checks a narrower set than the plan states
- `scripts/list_sample_sites.py:30`: `UNSEEDED = (default_rng|RandomState|Generator)\(\s*\)`. [read]
- It misses:
  - `default_rng(None)` and `default_rng(seed=None)`;
  - `RandomState(None)`;
  - multi-line calls;
  - `Generator(PCG64())`.
- The `Generator()` arm can never match real code, because Generator requires a
  bit generator. Plan §2.4 says "`Generator(...)`".
- No such site exists in `tests/` today (grep [run]), so the check is currently
  right by luck.
- **Fix:** an AST walk; flag any `default_rng`, `RandomState` or `SeedSequence`
  call whose first argument is missing or literal `None`, and any
  `Generator(<BitGen>())` with an unseeded bit generator.

### m10. `_SharedForward`'s cache key ignores `times` and `rewards`
- `inference/test_log_prob_unified_bit_identity.py:218-222`: the key is
  `np.asarray(theta).tobytes()` only. [read]
- Today both sides call `model(theta_t, svgd.observed_data, rewards=rewards)`
  with identical arguments (reference line 89; production `svgd.py:7068`), so
  no collision occurs, and the wrapper still tests what it claims: the summation
  and zero-inflation arithmetic, with the native forward excluded.
- **Failure scenario:** a future production change that evaluates the model
  twice at one theta with different `times` (for example a zero-time probe)
  would silently get the first call's array, and the test would compare two
  wrong numbers.
- **Fix:** key on `(theta bytes, id(times), None if rewards is None else
  np.asarray(rewards).tobytes())`, or assert that `times is svgd.observed_data`.

### m11. run_suite's untracked-file warning differs from §11.2, unrecorded
- §11.2: "warns (stderr, plus a line in status)".
- `run_suite.sh:63-66` writes `untracked.txt` and stderr, not a status line. [read]
- A status line would actually break `aggregate.py`/`compare.py` parsing, so the
  implementation is the better choice. It is just not recorded as a deviation.
- **Fix:** one sentence in the findings.

### m12. The master plan row says "sub-plan v7 SIGNED OFF"; the signed-off version is v8
- `plans-and-findings/core-engine-ssot-plan.md` §5, row 0a. [read]
- master `de10c4d0` is "Phase 0a sub-plan v8: two independent reviews (7a, 7b)
  both SIGN-OFF". The text predates this branch, but the branch edits this row.
- **Fix:** v7 → v8.

---

## Nits

1. `run_suite.sh:45`: `mkdir -p "$(dirname "$OUT")"` runs BEFORE the
   linked-worktree refusal (lines 47-56). A nested `--out` inside a worktree can
   leave empty directories there. Move the mkdir after the check.
2. `rerun.sh:37`: `grep -v "^$f	"` uses the path as a regex (unescaped `.`).
   Use `grep -vF` with a tab-joined fixed string, or awk with `$1 != f`.
3. `test_svgd_divergence_robustness.py:72-74`: the comment says "deterministic
   in 9 of 9 reruns". The OI-130 evidence is 6 of 6 (rlimit off), plus 2 of 2 in
   derisk (rlimit on); 9 of 9 was classes A, B, E, F and G.
4. `compare.py:44` accepts rc 1 with no failing testcase as usable, while
   `aggregate.py:87` calls it `unusable`. Inherited by design (line-for-line
   equivalence), but the two gates disagree on that case.
5. `native-tests.yml:50,92`: CTest and the equivalence gates are also skipped on
   `rerun` dispatches; plan §2.5 names only derisk and sweep. Harmless and
   sensible, but unrecorded.
6. `native-tests.yml:230`: `$NODEIDS` is word-split, so a node id containing a
   space (a parametrize id) would break into two. None exists today.
7. `slug()` is duplicated in `ci_matrix.py:29` and `sweep.py:30`. Artifact
   names depend on them agreeing; import one from the other.
8. A run_suite output records no commit or tree hash, so `compare.py` cannot
   show which commit a gate directory belongs to (m4 had to infer it from test
   counts). Write `git rev-parse HEAD` plus a `git status --porcelain` hash into
   the output.
9. `runcap.py:76-96`: if `ps` fails or prints nothing, the watchdog sees 0 RSS
   and stays silent. On macOS that silently disables the only cap. Log after N
   consecutive empty scans.
10. OI-125 pin (`test_svgd_correctness.py:298-312`): the "exact posterior"
    assumes a Gamma(2,1) prior, while SVGD uses N(0, 10²) on phi. At n=200 the
    difference is about 1% of the mean, far inside 3 sd, so the verdict is
    unaffected. Say "conjugate reference" rather than "exact".

---

## Checked and found sound (no finding)

- **aggregate.py**
  - The reason precedence matches §2.5: killed > unusable > module-skipped >
    exit5-not-allowed > failed (lines 77-95).
  - Exactly one reason per file.
  - A file in two shards gives `union-mismatch`.
  - A file in no shard, or not in the git list, gives `union-mismatch`, checked
    only when no shard is missing; the missing shard itself still fails.
  - A shard without DONE, or absent, gives `missing-shard`.
  - A missing collection json gives `collection-missing`.
  - An empty or unknown mode fails closed.
  - `--expected-shards 0` with no artifacts still fails via union/collection [run].
  - `int('')` for a missing setup output is an argparse error, exit 2, so red.
- **Workflow**
  - A suite run can be green only if every shard job and the aggregate succeed.
  - `run_suite.sh` always writes DONE, so the aggregate is the real gate.
  - `needs.setup.result == 'success'` plus `!cancelled()` are correct.
  - Artifact names are unique per shard, and `overwrite: true` handles re-run
    attempts: an attempt-2 shard that uploads nothing leaves attempt 1's
    artifact, but the job is then red anyway.
  - The concurrency key isolates dispatches.
  - Push and PR events resolve to `suite` (the c5 push run printed `mode: suite`) [run].
  - Fork PRs: no secrets and no `pull_request_target`; nothing to leak.
  - Empty sweep/rerun matrices are skipped by `run_*` outputs; probe evidence
    shows the dispatches worked.
- **run_suite.sh, suite_files.py, make_durations.py**
  - pytest stdin is `/dev/null`, so the plan pipe cannot be consumed.
  - Sharding is deterministic and disjoint, and its union equals the git list
    (self-test).
  - `durations.json` covers exactly the 207 git-listed files [run].
  - The refusal of a linked-worktree path and of an unmarked out dir both work [run].
  - `--wall` parses runcap's exit line correctly and skips KILLED files.
- **runcap.py**
  - Exit code preserved (3 with orphans; a signalled child gives 247 per plan).
  - KILLED marker printed.
  - Kill loop terminates.
  - Own `ps` processes excluded.
  - Start-time pid-reuse guard.
  - macOS orphans that exit within 0.5 s of their parent can escape; this is
    documented in plan §5 Batch 1.
- **Seeding plugin**
  - Key = crc32(baseid::argname::param_index) + offset; no repr or hash.
  - The fixture state is saved and restored in a `finally`.
  - The body is seeded from the node id in `pytest_runtest_call`.
  - Registered once as a global plugin in `pytest_configure`, so session and
    package fixtures are covered.
  - Higher-scope fixtures are seeded once when built and cached afterwards, so
    whole-file and isolated runs agree (design test property 2).
  - Parametrized fixtures differ by `param_index`.
  - Teardown continues the body stream (documented).
- **OI-126 R-hat**
  - Same formula as `MCMC.rhat` (`src/phasic/mcmc.py:941-960`), on
    `(chains, samples, dim)`.
  - Sorting is valid because the transform is monotone.
  - W = 0 gives nan, which fails closed.
- **OI-125 pin** reproduces `test_basic_convergence`'s data path exactly:
  - no random draws before `generate_test_data` (lines 145-164);
  - `np.random.seed(42)` inside `generate_test_data` (line 133);
  - the C sampler is seeded from `random`, which the pin seeds with
    crc32(node id) + offset;
  - identical SVGD settings (lines 214-224).
- **OI-060** asserts exact titles, plus `startswith("MAP")` for the line test.
- **OI-133** attaches a handler to the module logger (CI green).
- **Linux marker ids** are unchanged (explicit `id=` reproduces the old `ids=`).
- **The `slow` markers** match the user's decision.
- **Links:** `check_md_links.py` reports 0 broken.
- **`src/` diff:** empty.

---

## §6 / plan conformance checklist

| Requirement | Status |
|---|---|
| §2.1 gate tools in `scripts/gate/`, `--out` required, linked-worktree refusal, marker-guarded `rm -rf` | Met [run] |
| §2.1 `:(glob)` git list; files missing from durations assigned | Met |
| §2.1 collection cross-check plugin (collected / module_skipped / errored) | Met (CI and local) |
| §2.1 runcap spec (RLIMIT_DATA only, getrlimit check, subreaper, pid+lstart, STOP-loop then KILL, no `waitpid(-1)`, VSZ on Linux) | Met. Gap: no cleanup on its own interruption (**M1**) |
| §2.1 `LC_ALL=C` throughout | Met for text tools; pytest keeps the caller's locale (documented in run_suite.sh:16-17) |
| §2.2 nbscan / nbsmoke | Met per findings Batch 1 (not re-verified here; outside this review's priority list) |
| §2.3 OI-060 exact titles | Met |
| §2.4 seeding hooks, offset, off-switch, global registration, design gates | Met |
| §2.4 `list_sample_sites.py` covers `Generator(...)` | Partially: the regex is narrow (**m9**) |
| §2.4 acceptance: ≥19/20 or fix/report | Met (OI-126 fixed 20/20 on macOS and Linux; OI-125 reported and pinned) |
| §2.5 CI mode resolution, matrices, `fail-fast: false`, upload names, aggregate rules, concurrency | Met. Records overstate "every push" (**m1**) |
| §2.5 empty sweep list → no sweep job | Met (self-test) |
| §2.6 links 0 broken, 24 atlas links | 0 broken [run]; 24-link count per findings (not recounted) |
| §2.7 `git diff master -- src/` empty | Met [run] |
| §2.7 local gate vs baseline, only listed changes | Met at 1bd8cbf4; **not rerun on the final tip** (**m4**) |
| §2.8 records: OI-060/061/062/067/113 updated; OI-111 updated (after merge); OI-121 re-scoped; Linux failures registered; 0b note | Met, except the stale OI-129 row (**m6**) and the "every push" wording (**m1**) |
| §4.2 green suite dispatch on the tip | Met: 46521843288 on 39631e2d [run]; not in the findings (**m5**) |
| §4.3 cycles 2, 3, 5, 6 from the same clean base, one probe commit each, expected line only | Met: r3 runs, parents 39631e2d [run]; not in the findings (**m5**) |
| §4.4 delete probe branches on GitHub (user) | Pending (after merge) |
| §5 Batch 1 gate: `--out` refusals tested | Not in `selftest_tools.py`; I verified both by hand [run]. Minor test gap, folded into M1's self-test addition |
| §5 Batch 2 Linux probes, reruns 3 of 3, no-rlimit rerun | Met (findings) |
| §5 Batch 3 seeding on by default; changes resolved | Met |
| §5 Batch 4 OI-113, records, review | Met; OI-111 after merge |
| §6 implementation review: no blocker or major open | **Not yet: M1 open** |
| §6 a commit after group 2 needs a new suite dispatch | Applies to the M1 fix and any record edits that touch tracked files |
| §11.2 untracked warning "plus a line in status" | Deviation (`untracked.txt`), unrecorded (**m11**) |
| §11.5 aggregate details | Met (derisk attribution: **m8**) |
| §11.6 timeouts 330/350, slugs, linux-probes job | Met |
| §11.7 rerun mode | Met |
| §11.11 nbscan empty affected list in the findings | **Missing** (**m7**) |
| §11.11 delete local probe branches after Batch 4 | Pending |
