# Phase 0a sub-plan, review round 2 (Opus, 2026-11-27, plan v2 at a7aedd6c)

**VERDICT: CHANGES REQUIRED.** 0 blockers, 7 majors, 10 minors. The report
was delivered as the reviewer's final message and saved by the main
session. Probes are in this directory:

- `hookprobe/` and `hookprobe.log`, `hookprobe2.log`;
- `param_scan.py` / `.log`;
- `rlimit_set_probe*`, `rlimit_data_probe*`;
- `tprobe/` and `timeout_probe.log`;
- `linkcount_rerun.log`.

## Part A: round-1 findings in v2

**Resolved:** B1 (in principle), M2, M7 (for the shard count), and minors
1-3, 5 and 7-12.

**Partially resolved:**
- M1: the seeding hook design is wrong (M-A).
- M3: the Linux seed sweep is not scheduled (M-C).
- M4: "5 of 5 in the suite" is undefined.
- M5: no rlimit can be set on macOS, and orphans escape the tree (M-D).
- M6: which library, the baseline and isolation (M-E).
- M8: the killed case is impossible, the union check is tautological, and
  fail-fast is not set (M-F, M-G).
- M9: four cases are needed, and the deliberate commits would land in
  master.
- M10: the checker's verdict differs between checkouts.
- Minors 4 and 6.

## MAJOR

- **M-A, seeding.** The design is not keyed the way the plan says, and
  it is not deterministic (`hookprobe`).
  - The hook reseeds before every function fixture, so a test body runs
    on its LAST fixture's seed: tests that share `tmp_path` share a
    stream.
  - `repr(param)` contains memory addresses (object params, parametrized
    functions), so seeds change between runs. 49 such sites in 25 files.

  Fix: key fixtures on `(baseid, argname, param_index)`; save and restore
  the RNG state around each fixture; seed the test body in a
  `pytest_runtest_call` hookwrapper keyed on the node id; add gates for
  both properties.
- **M-B.** The two de-risk dispatches cancel each other
  (`concurrency: native-tests-${{github.ref}}`, `cancel-in-progress`).
  Fix: one dispatch with a matrix, or a concurrency key on
  `run_id` for dispatches.
- **M-C.** The Linux seed sweep is never scheduled. Fix: an offset or
  sweep mode, or drop Linux from the sweep.
- **M-D, runcap.**
  - On this Mac, `setrlimit` of any finite DATA/AS/RSS limit fails with
    EINVAL (also outside runcap, and with `ulimit -d`); runcap swallows the
    error. So macOS has no hard cap; only the 0.5 s RSS poll remains.
  - Linux `RLIMIT_DATA` (kernel 4.7 and later) counts private writable
    mappings (analysis only).
  - The ppid tree loses orphans reparented to init or launchd.

  Fix: verify `getrlimit` and report "not applied"; on Linux use
  `PR_SET_CHILD_SUBREAPER`; keep a set of seen pids (with start times);
  SIGSTOP everything, then SIGKILL; rerun Linux-only memory errors without
  the rlimit before registering them; do the JAX-under-cap gate on Linux.
- **M-E, nbsmoke.**
  - Which library the kernel and the baseline import is unspecified; the
    baseline must vary the LIBRARY on the SAME notebook files.
  - `~/.phasic_cache` is shared, and `model-hub` unlinks cache files and
    pulls them from the network.
  - 4 notebooks have no cell ids, and removed cells shift the indices.
  - "Section directory" is ambiguous (`getting_started.ipynb` sits at the
    docs root; `.cpp` files include `../../../phasic/api`).

  Fix: name both libraries; per-run `HOME` and `PHASIC_CACHE_DIR`; pin the
  kernel to `sys.executable`; key cells by id or source hash; define the
  section as the parent directory, with a rule for the docs root.
- **M-F.** pytest-timeout fails only the test, it does not kill the file
  (`timeout_probe.log`), so the "killed" case cannot happen. Fix: a short
  runcap timeout, SIGKILL, or allocating past the cap.
- **M-G.** Matrix fail-fast defaults to true; artifact names must be
  unique; no job aggregates the shards; the union check over the same
  `find` list is tautological. Fix: `fail-fast: false`; uniquely named
  uploads with `if: always()`; an aggregate job; the union asserted
  against `git ls-files`.

## MINOR

1. The link checker's verdict differs: 24 broken in the main checkout, 38
   in the worktree. Resolve links from the linking file's directory, and
   count a target as present only if git-tracked.
2. The `--out` refusal would reject `.gate_master_p0a`, which is inside the
   main checkout. Refuse linked worktrees only. Gate both the refusal and
   the marker-guarded `rm`.
3. The deliberate CI commits would land in master. Use a throwaway branch
   and list all four cycles.
4. Define "5 of 5 in the suite" as file runs. The seeding=0 equality gate
   can flip on the OI-061 tests and costs 76 min.
5. D-3 needs `-D` for squash-merged branches. Recompute the list at run
   time and exclude branches checked out in a worktree.
6. Moving a test to `slow` is a user decision taken beforehand, and it
   makes tests "disappear" in the gates.
7. The OI-110 row in `OPEN-ITEMS.md` is stale. OI-111 is updated, not
   closed.
8. The `[runcap]` output line changes (VSZ added). The Linux watchdog probe
   is undefined.
9. Seeded draws on reward-transformed graphs are still address-dependent
   (phase 0b). `prior.sample` matches must be classified separately.
10. That dispatch inputs are validated against the `--ref` version is
    unverified. State the fallback (land the inputs on master first). Note
    that CTest and the equivalence jobs also run on every dispatch.

## Verified fine

- Repository public; default branch master.
- The exit-5 files really have no tests.
- OI-060 and its titles.
- The unseeded module fixtures.
- The library's RNG fallbacks.
- No import-time sampling.
- 38 = 24 + 9 + 5 (in a worktree).
- 48 deletion candidates, 15 patch-id matches.
- No scope leak.
