# Refactor phase 0d: `load_cpp_builder` disabled (D19)

**Status: v3.1, 2026-12-14. Three adversarial review rounds (Opus,
read-only): round 1 (v1 `9c2223d1`) CHANGES REQUIRED, 0 blockers, 4 majors;
round 2 (v2 `a9a4eb43`) CHANGES REQUIRED, 0 blockers, 1 major; round 3 (v3
`9bedaba2`, narrow) PASS, 0 blockers, 0 majors, 6 minors. All folded in
(§10); v3.1 adds only round 3's minors and decision D-4 (OI-152). SIGNED
OFF by the user 2026-12-14 ("ok"), D-1 .. D-4 all as recommended: D-1 (a)
keep the old pybind body, D-2 (a) leave `docs/api/Graph.qmd` (OI-090), D-3
(a) amend the master plan's pre-D19 wording in Batch 2, D-4 (b) OI-152 into
0d (probe, then fix if confirmed).**

This is a sub-plan of [core-engine-ssot-plan.md](core-engine-ssot-plan.md)
v2.17, §5 row 0d:

> `load_cpp_builder` raises a clear `NotImplementedError` (message points to
> `pmf_from_cpp` and to phase 12); the docstring says so; a test pins the
> error and message; nothing is compiled or loaded by that route until
> phase 12. Size S.

User decision D19 (2026-11-26, master plan §2) moved all work on this route to
phase 12 and disabled it from 0d. Tracker rows: OI-089 and OI-116. It is also
the first refactor phase gated on the SLURM cluster (cluster plan Batch 6
item 2, [cluster-dev-environment-plan.md](cluster-dev-environment-plan.md)).

## 0. Copy-paste prompt for the implementing session

> Implement refactor phase 0d from
> `plans-and-findings/core-ssot-p0d-load-cpp-builder-plan.md` (read it
> whole, and the master plan's §5 row 0d and D19). The session runs in a
> walls box on a SLURM compute node: every build, test and gate is a job
> through the box's sbatch, with `--mem` and runcap
> (`scripts/README.md`, cluster gate). Work on branch
> `refactor/p0d-load-cpp-builder` from master in worktree
> `.claude/worktrees/p0d`. Do not push; do not merge without my word;
> never edit notebooks. Stop and ask on any behaviour decision not in §5.

## 1. State snapshot (2026-12-14)

- master `1c857868` (feat/scale-tier merged). Phases Plan A, 0a, 0b, 0c
  merged. Stored cluster base for setup A:
  `/home/kmt/phasic/.gate_a2_base_1c857868/base` (12 shards, the wide shard,
  two scale jobs; tools `2f6f3281` on `feat/cluster-gate-runner`).
- Not yet on master: `feat/cluster-gate-runner` (`c9d0f0e7`) and
  `plan/cluster-gate` (`134a6b52`). The gate tools run from the gate-runner
  worktree either way. Its head `c9d0f0e7` differs from the base's tools
  `2f6f3281` only in `scripts/README.md`; `gate_match.py` compares the tools'
  content, so the base should still match (inference; `gate_submit.sh`
  refuses before submitting if it does not, and the remedy is then a setup-B
  gate).

## 2. Facts this plan rests on (read from source at `1c857868`)

1. Two entry points:
   - `phasic.load_cpp_builder` (`src/phasic/__init__.py:13457-13514`), a
     module-level Python function. It resolves the path, raises
     `FileNotFoundError` when missing, and calls the pybind function.
   - `phasic.phasic_pybind.load_cpp_builder` (`src/cpp/phasic_pybind.cpp:5136`,
     lambda body to `:5272`, docstring `:5277-5296`), importable on its own.
     It reads the file, writes `/tmp/ptd_wrapper_<hash>.cpp` (deleted after
     the compile, `:5203`/`:5208`), compiles `/tmp/ptd_builder_<hash>.so`
     when that file does not exist, `dlopen`s it and returns a builder
     closure. The hash is `std::hash` of the user's source text only.
   - `__init__.py:333` does `from .phasic_pybind import *`, so the pybind
     function first lands in `phasic.*`, and the Python def at `:13457`
     replaces it. No other route: no `.pyi` stub, no `__all__`, no lazy
     `__getattr__` entry, no `docs/cpp_api` page, no test (review, grep
     over py/cpp/h/qmd/md/txt/toml/yml/ipynb).
   - Nothing runs at import: `m.def` only registers the lambda.
2. Why it must not run (OI-089, master plan D19): the library path is
   predictable and shared, so an existing `/tmp/ptd_builder_<hash>.so`,
   planted by another user or left by an older phasic, is loaded without
   compiling. Its structs then cross between two compiled copies of phasic
   (`:5262` copies through the pointer; memory corruption on any layout
   change). On a fresh compile it does not build at all (review 12,
   `experiments/core_ssot/review12/p_today_compile.log`). Disabling only the
   Python function would leave the pybind function reachable, so both are
   disabled.
3. Users of the route: no test, no notebook under `docs/pages/`
   (`docs/**/*.ipynb`: none), no example (`examples/user_models/` does not
   exist). Mentioned in `Graph.pmf_from_cpp`'s docstring (`__init__.py:4735`,
   "use load_cpp_builder() instead", and `:4797`) and in the generated
   `docs/api/Graph.qmd` (`:2032`, `:2084`).
4. Precedent for disabling an API: `Graph.pmf_from_graph_parameterized`
   raises `NotImplementedError` at the top and keeps the old implementation
   below the raise, unreachable, for revival (CLAUDE.md, "Disabled paths").
5. pybind11 is 3.0.3 in the environment, floor `>=2.10` (`pyproject.toml:6`);
   it has no built-in `NotImplementedError` wrapper. `PyErr_SetString(...)`
   plus `throw py::error_already_set()` works on every version from 2.10
   (`py::set_error` needs 2.12). CMake sets no `-Werror` or `-Wall`
   (`CMakeLists.txt:10-15`), so the unreachable old body compiles without
   error (inference for Clang on macOS; CI confirms).
6. The master plan still carries pre-D19 text that contradicts 0d (D-3):
   row 3 (`:702`) gates phase 3 on "`pmf_from_cpp` and `load_cpp_builder`
   still compiling and loading on macOS and Linux"; R7 (`:133-138`, `:149`,
   `:237`, `:267-268`, `:281`) says the `load_cpp_builder` fixes land in 0d;
   `:175` ("recorded as a known limit in the 0d test"), `:391` ("load
   RTLD_LOCAL with hidden visibility (0d)") and `:462` ("0d's rewritten
   `load_cpp_builder` compile command") give 0d the compile work; `:595` and
   `:618` say 0d changes `load_cpp_builder`'s return type; row 1 (`:700`)
   wants "tests and a measured baseline for `pmf_from_cpp` /
   `load_cpp_builder` (after 0d)", impossible for a route that raises; row 12
   (`:713`) says a pybind getter for the epoch fields "may be added in 0d"
   and that "0d's reader and wrapper avoid `Graph` assignment"; `:767-768`
   ("R7: `load_cpp_builder` hands over bytes"); the scope table's "User C++
   models" row (`:565`) lists the route under phases "0d, 3, 12". OPEN-ITEMS
   OI-116 (`:114`) says "before the phase-1 baseline freezes it". OI-152
   (`:302`, written after D19) asks for a fix of the daisy-chain FFI batch
   check "when phase 0d or the daisy path is next touched" (D-4). The D19 note (`:1142`) says
   these were updated. `:1008` ("phase 3 keeps the 0d binding's exceptions")
   already matches 0d.

## 3. Goal and definition of done

1. Calling `phasic.load_cpp_builder` with any argument, or
   `phasic.phasic_pybind.load_cpp_builder` with any `str`, `bytes` or
   `bytearray`, raises
   `NotImplementedError` with the message in §4.1 before anything is read,
   written, compiled or loaded. (Any other type to the pybind function is
   refused by pybind's own `TypeError` before the lambda runs; nothing is
   read then either. Tested.) "Before anything is read" is guaranteed by the
   raise being the lambda's and the function's first statement, checked in
   the implementation review; the tests pin the exception.
2. Both docstrings, and `pmf_from_cpp`'s two mentions, say the route is
   disabled until refactor phase 12 and point to `Graph.pmf_from_cpp`; the
   sentence "use load_cpp_builder() instead" is gone.
3. A test file pins 1 and 2 (§4.3).
4. The cluster gate passes against the stored base with only the new test
   file as a change (§7).
5. Records:
   - OPEN-ITEMS: both OI-089 rows (Tier-3 priority row `:113` and the detail
     row `:118`) and both OI-116 rows (`:114`, `:117`) say the route is
     disabled since 0d and the fix belongs to phase 12; OI-090 lists the
     stale `docs/api/Graph.qmd` lines (`:2032`, `:2084`) for the next
     regeneration.
   - The master plan: row 0d marked done; the amendment of D-3 if signed
     off.
   - CLAUDE.md "Disabled paths": an entry for `load_cpp_builder`.

## 4. The change

### 4.1 The message (one string, both entry points)

```
load_cpp_builder is disabled until refactor phase 12 (user C++ models,
OI-089): it loaded a library from a predictable /tmp path and passed graph
structs between two compiled copies of phasic, which can corrupt memory.
For C++ models use Graph.pmf_from_cpp(cpp_file), which compiles and
evaluates the model inside its own library.
```

### 4.2 Code

- Python (`__init__.py`): a module constant `_LOAD_CPP_BUILDER_DISABLED` with
  the message, and `raise NotImplementedError(_LOAD_CPP_BUILDER_DISABLED)` as
  the first statement of `load_cpp_builder`, the original body kept below it
  (unreachable), as in fact 4. Docstring: a first paragraph saying it is
  disabled, why, and what to use; the old text kept below under "Former
  behaviour (phase 12)".
- pybind (`phasic_pybind.cpp`): the lambda's first statements are
  `PyErr_SetString(PyExc_NotImplementedError, kLoadCppBuilderDisabled);
  throw py::error_already_set();`, with a one-line comment pointing to the
  master plan's row 12 and OI-089/OI-116; the original body stays below it
  (D-1). Docstring rewritten as for Python.
- `pmf_from_cpp`'s docstring: `:4735` and `:4797` reworded (no code change).
- Signatures unchanged.
- The test compares the Python and the C string, so the two copies of the
  message cannot drift.

### 4.3 Test (`tests/pytest/test_load_cpp_builder_disabled.py`)

Each case below fails on today's code (old outcome in brackets). The model
text in cases 2 and 6 carries a per-run `uuid4` comment, so its `std::hash`,
and with it the library name the old code would `dlopen` from `/tmp` without
compiling (`phasic_pybind.cpp:5161-5165`, `:5225`), cannot be planted ahead of
the run, also if a future change stops raising first (round 2 major 1). It
is not fully safe on the old code: the old code writes
`/tmp/ptd_wrapper_<same hash>.cpp` before compiling (`:5169-5170`), so
during a compile the hash is visible and a racing plant before the `dlopen`
is possible. Hence the old build never runs cases 2 and 6 (§7 item 3). The test functions for cases 2 and 6, and only those, have
`model_file` in their names; no other test name, parametrize id, class or
file path contains it (`-k` matches all of these, case-insensitively), so
`-k "not model_file"` deselects exactly 2 tests. The test reads
`_LOAD_CPP_BUILDER_DISABLED` inside the test functions, never at module
level, so the file collects on the old build (which lacks the constant).

1. Python, missing path: `NotImplementedError`, message equal to the constant
   [`FileNotFoundError`].
2. Python, an existing C++ file implementing `build_model` (in `tmp_path`):
   same [a compile attempt under an unpredictable name, then `RuntimeError`].
3. Python, a non-string (`42`): same [`TypeError` from `pathlib`].
4. pybind, missing path: same [`RuntimeError("Cannot open file")`].
5. pybind, a directory (in `tmp_path`): same [`fopen` succeeds on a
   directory, the read fails, the source is empty: `RuntimeError("C++ file
   must implement ...")`, `:5155-5157`].
6. pybind, an existing model file: same [a compile attempt under an
   unpredictable name].
7. pybind, `42`: `TypeError` from pybind's argument conversion (the stated
   exception in §3 item 1; unchanged by the fix, pinned so a future binding
   change is noticed). `bytes` and `bytearray` are accepted by pybind's
   string caster (pybind11 3.0.3 `cast.h:596-615`) and reach the raise
   (case 4 run once with each, missing paths).
8. The two message copies are equal: `str(excinfo.value)` of the pybind
   error, called with a missing path, == the Python constant, compared with `==` (not
   `pytest.raises(match=...)`, the message holds regex characters).
9. Docstrings (skipped when `sys.flags.optimize >= 2`): both entry points'
   docstrings contain "disabled until refactor phase 12" and
   "Graph.pmf_from_cpp"; `Graph.pmf_from_cpp.__doc__` does not contain "use
   load_cpp_builder() instead" and does contain "disabled".

No check of `/tmp` contents: the old code deletes its wrapper and, failing
to compile, writes no library, so such a check could not fail; on a shared
`/tmp` it could fail for unrelated files (review major 1).

## 5. Decisions for the user

- **D-1: keep the old pybind body below the raise, or delete it.**
  (a) keep it (recommended): matches the Python precedent, phase 12 starts
  from it, and the master plan's row 12 cites its lines; (b) delete it.
- **D-2: the generated `docs/api/Graph.qmd`.** (a) leave it to the next API
  regeneration and list its two stale lines under OI-090 (recommended);
  (b) regenerate now with `pixi run api` (rewrites unrelated pages).
- **D-3 (new, review major 3): amend the master plan's pre-D19 text** (fact
  6). (a) in Batch 2, amend: row 3's gate keeps `pmf_from_cpp` compiling and
  loading and asserts that `load_cpp_builder` still raises (matching `:1008`);
  R7's and `:595`/`:618`'s 0d mentions of the compile fix, OI-116, the bytes
  hand-off and the return type point to phase 12; row 12's "a pybind getter
  may be added in 0d" becomes "in phase 12"; the phase-1 refusal matrix
  records `load_cpp_builder` as "raises `NotImplementedError`" (recommended:
  wording only, no scope moves, every change already follows from D19);
  (b) leave the master plan and open an OPEN-ITEMS row for the next master
  plan revision. Under (a) the full list of passages is fact 6: also
  `:175`, `:391`, `:462`, row 1 (`:700`: the phase-1 baseline records
  `load_cpp_builder` as "raises `NotImplementedError`"), row 12's
  `Graph`-assignment clause, `:767-768`, and OI-116's "before the phase-1
  baseline freezes it".

- **D-4 (new, round 3 m6): OI-152**, a probable out-of-bounds read in the
  daisy-chain FFI handlers on a direct batched call with mismatched batch
  sizes 0 and >0 (read from source, not probed; reachable only by a direct
  call, not through `jax.vmap`). Its row asks for a fix "when phase 0d or the
  daisy path is next touched". (a) defer it to the next change of the daisy
  path, since 0d touches only the `load_cpp_builder` lambda; (b) take it into
  0d as Batch 1 item 7: a capped probe job first; if confirmed, the fix with
  `ptd_ffi_check_batch_sizes` and `_explicit_batch` as for the five handlers
  in review 8 M1, plus a test; if not confirmed, record and close.
  Recommended: (b). It is small, the helpers and the pattern exist, it is a
  memory-safety defect, and 0d is the phase its row named; it adds one
  change to the gate and one item to the implementation review.

0d adds no pybind getter for epoch fields (row 12's "may be added in 0d");
under D19 it belongs to phase 12.

## 6. Pushing and GitHub actions

Kasper pushes (`walls push`); no branch is pushed by the session. Linux and
macOS CI (`suite` dispatch) runs once Kasper pushes the implementation
branch, before the merge.

## 7. Batches

### Batch 1: implementation (`refactor/p0d-load-cpp-builder`)

1. Worktree `.claude/worktrees/p0d` from master; its own environment as a
   job (`pixi install --frozen`, then `pixi run install-dev`, which rewrites
   `pyproject.toml` and `pixi.lock`: restore both with `git checkout` after
   the build, so the lock hash equals the stored base's).
2. The change of §4.2 and the test of §4.3; rebuild as a job.
3. The new test file alone, as a job (2 CPUs, 4G). Then once on the old
   build: the main checkout's interpreter
   (`/home/kmt/phasic/.pixi/envs/default/bin/python -m pytest`, master
   `1c857868` installed) running
   `/home/kmt/phasic/.claude/worktrees/p0d/tests/pytest/test_load_cpp_builder_disabled.py`
   with `-k "not model_file"` (cases 2 and 6 excluded, so the old build is
   never asked to compile or load a library; 2 deselected), run as a capped
   job (2 CPUs, 4G, runcap) with working directory
   `/home/kmt/phasic/.claude/worktrees/p0d`. Just before it, check that the
   main environment still holds master's build (installed `__init__.py`
   equal to master's, no newer `.so`); another session's install-dev could
   change it. Every remaining case except 7 must fail, each with the old
   outcome in its brackets (case 8 fails on the missing constant).
4. Commit the change and the test file (`gate_collect.sh:118-126` refuses
   untracked test files, but only after the whole gate has run).
5. Cluster gate, setup A, as in `scripts/README.md` (gate-runner worktree):

   ```bash
   T=/home/kmt/phasic/.claude/worktrees/gate-runner/scripts/gate/slurm
   COMMON=(--cpus 2 --mem 14G --time 00:40:00 --constraint gen5
     --durations $T/durations_cluster.json
     --wide tests/pytest/test_daisy_chain_c_path.py --wide tests/pytest/test_exposure_daisy_chain.py
     --scale 2:8G:6000:tests/pytest/test_scale_joint_prob.py,tests/pytest/test_scale_coalescent.py
     --scale 2:40G:38000:tests/pytest/test_scale_limits.py,tests/pytest/test_scale_two_locus.py,tests/pytest/test_scale_two_island.py)
   RS=(-- --mb 12000 --file-timeout 2400 --split tests/pytest/inference/test_model_selection.py=5)
   bash $T/gate_submit.sh --gate /home/kmt/phasic/.gate_p0d_b1 \
     --side cand=/home/kmt/phasic/.claude/worktrees/p0d \
     --base /home/kmt/phasic/.gate_a2_base_1c857868/base --shards 12 "${COMMON[@]}" "${RS[@]}"
   bash $T/gate_collect.sh /home/kmt/phasic/.gate_p0d_b1 -- --new-file tests/pytest/test_load_cpp_builder_disabled.py
   ```

   Pass: `GATE PASS` (compare.py's default rule: nothing passed before stops
   passing, nothing disappears, the new file passes), AND the printed list
   of other outcome changes (every change from a non-passed outcome, e.g.
   failed->passed) is read by hand and is empty or each entry is explained. `--expect-change` is not
   used: setup A runs the sides at different times, and a flaky test should
   be explained, not fail the gate silently. The resources report is read
   (no change expected).
6. (Only under D-4 (b).) OI-152: probe as a capped job; fix and test if
   confirmed, before the gate of item 5 (the gate then covers both).
7. Notebook scan: `scripts/nbscan.py --src /home/kmt/phasic` with
   `scripts/nbscan_patterns/core_ssot.py` (its P12 entry covers
   `load_cpp_builder`); expected: no notebook calls it (fact 3).

### Batch 2: records, implementation review, CI, merge

1. Records (§3 item 5, and D-3 if signed off); findings in §9.
2. One implementation review (Opus, adversarial, read-only).
3. Kasper pushes; `suite` CI on Linux and macOS.
4. Merge into master on Kasper's word (`--no-ff`); a new stored base for the
   merged master.

## 8. Risks

- The pybind module does not rebuild (stale install): cases 4-6 and 8 catch
  it.
- A downstream user relies on `load_cpp_builder`: none known in the
  repository. The route did not compile when review 12 measured it, so a
  working user is unlikely, though one with an old library already in `/tmp`
  could have one; the message tells them what to use instead.

## 9. Findings

Batch 1, 2026-12-14, commit `e4384efa` on `refactor/p0d-load-cpp-builder`.

1. **OI-152 probe (D-4), on master `1c857868`** (job 12888288,
   `.jobs/p0d/probe152.py`, one process per case, glibc heap checks on).
   Direct batched calls, theta batch : initial_ipv batch:

   | call | joint-probs handler | sojourn handler |
   |---|---|---|
   | 2:2, 2:1 | correct | correct |
   | 2:0 | segfault | segfault |
   | 0:2 | empty result | empty result |
   | 2:3 | refused | heap corruption ("double free or corruption") |
   | 3:2 | (refused by the 2:3 rule) | NaN third row, no error |

   Worse than the OI-152 row said: the daisy SOJOURN handler had no batch
   check at all, and its wrapper sized the result from theta's batch.
   Fixed in both handlers (`ptd_ffi_check_batch_sizes` and
   `ptd_ffi_check_result_size`, as in phase 0c review 8 M1) and both
   wrappers (`_explicit_batch`). Behaviour change, as in phase 0c for the
   other handlers: a batch of 0 next to one above 0 is now refused (it
   returned an empty result before), and so is a batch of 0 next to a
   size-1 broadcast operand, which the production `custom_vmap` rules pass
   (`initial_ipv` as `(1, n)`) if they are ever called with an empty batch
   (vmap axis size 0, or no unique exposure values; `__init__.py:5647`,
   `:5979`, `:5998`). The implementation review found no realistic path to
   that (zero particles or observations), but it was not traced upstream;
   noted for the merge decision.
2. **Tests** (job 12894360): on the 0d build both new files pass (11 +
   28 cases). On master's build (main checkout, `-k "not model_file"`, 2
   deselected) 8 cases fail, each with the predicted old outcome, and case 7
   passes. One deviation: case 8 fails there with "Cannot open file", before
   it reaches the missing constant; it fails as it should.
3. **Gate** `.gate_p0d_b1` (setup A against `.gate_a2_base_1c857868/base`,
   jobs 12894458-61; every setting matched the base): 3541 passed, 2 failed,
   39 new tests all passing. GATE FAIL on one regression:
   `test_scc_parallelism_smoke::test_cpu_time_exceeds_wall_time_on_warm_path`
   (CPU/wall ratio 1.15 against a required 1.3). Reruns in isolation (job
   12896019, 10 runs per build, 2 CPUs, gen5): it fails on master's build too
   (2 of 10) and on the 0d build (5 of 10), with ratios about 1.0 (the runs
   were sequential, base then candidate, not interleaved). 0d touches no code
   the SCC smoke test runs (its C++ edit is in the daisy-chain handlers).
   Disposition: a pre-existing flaky test, new OI-162; not caused by 0d. The
   other failure is OI-157 on both sides. No other outcome changed.
   **This is an exception to §7 item 5's pass rule (GATE PASS), for Kasper
   to accept or refuse at the merge.** The alternative is to fix OI-162
   first and rerun the gate.
4. **Resources:** three cppimport files showed +350 to +390 MB peak in the
   gate; in isolation both builds peak at the same 285 / 285 / 547 MB, so it
   was not reproducible (node noise or a first compile).
5. **Notebooks** (`scripts/nbscan.py`, P12 pattern): 9 cells in 5 notebooks,
   all R benchmark notebooks under `docs/pages/benchmarks/R/` that compile
   `.cpp` files with Rcpp; no notebook calls `load_cpp_builder` or
   `pmf_from_cpp`. Nothing to list for the user.
6. **Records (Batch 2 item 1):** master plan v2.18 (D-3 wording, row 0d);
   OPEN-ITEMS (OI-089 and OI-116 both rows, OI-090, OI-152 closed, OI-162
   new); CLAUDE.md "Disabled paths".
8. Implementation review (Opus, adversarial, read-only, head `a6ae8ced`):
   PASS, 0 blockers, 0 majors, 6 minors, all folded in: G6 in the master
   plan still required `load_cpp_builder` to compile in phase 3 (reworded);
   the OI-089 / OI-116 updates sat in an extra table cell (moved inside);
   the handler tests' match text also matched the old joint-probs message
   (now the full new text); the empty-batch behaviour change (item 1); §9
   item 3's wording and the explicit gate exception; the message constant
   split at word boundaries. OI-162 gains the review's likely cause
   (`os.cpu_count()` counts the whole node).
7. CRLF: `graph_builder_ffi.cpp` and `ffi_wrappers.py` are stored with CRLF
   line endings; the edits keep them (a first attempt converted the whole
   files and was redone).
9. OI-162 fixed before the merge (Kasper's choice over the gate exception,
   2026-12-14). Probe (jobs 12942325/27): one warm compose call takes 20-40
   ms, the parallel path works (median CPU/wall 1.65 on 2 CPUs, 2.4 on 4),
   and a single call's ratio sometimes drops to about 1.0. The test now sums
   20 warm calls and skips by the affinity mask. Validation (job 12942385):
   25 of 25 runs pass; a serial-compose control fails at 0.99. Gate rerun
   on `945b472e` (`.gate_p0d_b2`, setup A against the stored base of
   `1c857868`, every setting matched, jobs 12945013-16): **GATE PASS**.
   3542 passed against the base's 3503, the 39 new tests all pass, the one
   failure is OI-157 on both sides, no peak-memory or time changes. The
   gate exception in item 3 is no longer needed.

## 10. Review dispositions

### Round 1 (Opus, adversarial, read-only, v1 at `9c2223d1`): CHANGES REQUIRED

0 blockers, 4 majors, 6 minors. Confirmed: every §2 line number, no other
route, nothing at import, the raise mechanism.

- M1 the `/tmp` check could not fail and could be flaky: dropped; case 5
  (unreadable path) added (§4.3).
- M2 docstring checks partly passing today ("pmf_from_cpp" already present):
  distinctive substrings, the removed sentence, `-OO` skip (§4.3 case 9; §3
  item 2).
- M3 master plan contradicts 0d in pre-D19 text: fact 6, new decision D-3.
- M4 two rows each for OI-089 and OI-116: both updated (§3 item 5).
- m5 gate command incomplete: literal command (§7 Batch 1 item 4); tools
  match noted (§1).
- m6 promised non-string tests missing: cases 3 and 7.
- m7 raise mechanism correct: fact 5; comment at the raise (§4.2).
- m8 epoch getter "may be added in 0d": not done in 0d (§5), wording under
  D-3.
- m9 notebook scan: `docs/pages`, `--src`, the existing P12 pattern (§7).
- m10 message accurate: kept.

### Round 2 (Opus, adversarial, read-only, narrow, v2 at `a9a4eb43`): CHANGES REQUIRED

0 blockers, 1 major, 6 minors. Confirmed: old outcomes of cases 1, 3, 4, 9;
case 8 implementable; the gate command matches the stored base on every key
`gate_match.py` checks (tools hash covers `scripts/gate` only, durations,
wide CPUs, scale specs, lock hash); OPEN-ITEMS line numbers; round-1 folds
except M3.

- M1 cases 2 and 6 on the old build would use the planted-library route this
  phase disables: per-run `uuid4` in the model text (§4.3), and the old-build
  run excludes cases 2 and 6 (§7 item 3).
- m2 round-1 M3 incomplete, seven more master-plan passages and OI-116's
  wording: fact 6 and D-3 (a).
- m3 case 5's old outcome wrong (directory opens; "must implement" error):
  corrected; "nothing read" is pinned by code review, not the test (§3).
- m4 pybind's string caster accepts `bytes`: §3 item 1, case 7.
- m5 the pass rule was stricter than compare.py's default: stated, with the
  hand-read list of other changes (§7 item 5).
- m6 commit before submitting: §7 item 4.
- m7 "the base worktree" ambiguous: interpreter and path named (§7 item 3).
- Note: case 8 also catches a stale install (§8).

### Round 3 (Opus, adversarial, read-only, narrow, v3 at `9bedaba2`): PASS

0 blockers, 0 majors, 6 minors, all folded in as v3.1 without another round
(the stopping rule: a round with no blockers and no new majors). Confirmed:
case 5's corrected old outcome; the bytes case and cases 1, 3, 9 fail on the
old build and case 7 passes; the pass rule matches compare.py; §7 item 4; the
old-build run resolves to the installed master build (rootdir, conftest,
seeding plugin, no shadowing `phasic/` in the main checkout).

- m1 the nonce defeats only planting ahead of the run; the wrapper file leaks
  the hash during an old compile: wording (§4.3), and the old build never
  runs cases 2 and 6.
- m2 a module-level import of the new constant would break collection on the
  old build, and "must fail" accepted any failure: constant read inside the
  tests; each failure must match its bracketed old outcome (§7 item 3).
- m3 `-k` also matches parametrize ids: naming rule and the count of 2
  deselected (§4.3).
- m4 the old-build run was not a capped job and the shared environment could
  change: capped job, working directory, a recheck just before (§7 item 3).
- m5 `bytearray` also passes pybind's caster; case 8's argument: §3 item 1,
  cases 7 and 8.
- m6 two more 0d mentions (master plan `:565`, OPEN-ITEMS OI-152): fact 6;
  OI-152 as decision D-4.
