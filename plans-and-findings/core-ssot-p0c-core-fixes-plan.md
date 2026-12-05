# Refactor phase 0c: cheap core fixes

**Status: v1 DRAFT, 2026-12-05. Not reviewed, not signed off. No library
code changed.** Decisions D-1 .. D-10 (§5) are open for the user.

This is a sub-plan of [core-engine-ssot-plan.md](core-engine-ssot-plan.md)
v2.17, §5 row 0c:

> the header hash written into the installed `phasiccpp.cpp` (the G5 piece,
> early), so cppimport modules rebuild when phases 0c-2 edit `phasiccpp.h` /
> `phasic.h` (e.g. the OI-118 fix) before the full guard exists; OI-088
> factorial; OI-118 the `phasic::Vertex` / `Graph` copy-assignment segfault;
> OI-089's source and cache parts for `pmf_from_cpp` per R7 (the complete JIT
> source set installed, one source-resolution rule with `PHASIC_SOURCE_DIR`
> as override, a cache key over every compiled source file and the flags, a
> secure cache directory; tests on `pmf_from_cpp`: a changed source tree
> recompiles, it works on a non-editable install); OI-033 C++ discretize
> checks; OI-019/020 discrete reward transform; today's serialize reader
> treats unknown versions or keys as a cache MISS for graph-cache entries (a
> clear error elsewhere), after enumerating every producer of dicts fed to
> `from_serialized`.

Size: S relative to 0d, M in absolute terms (master plan). This draft finds
three of the seven items smaller than the master plan assumed (OI-033 is
already fixed; the secure directory exists; there is no cross-process
library cache to key) and one larger (installing the JIT sources turns 43
skipped tests on Linux CI into running tests, §2.4). It also adds OI-127,
which the `pmf_from_cpp` work cannot avoid (§2.4).

The master plan's rule R6 (no deliberate numeric change during the
refactor) applies. This phase changes numbers only where a result is wrong
today (OI-088, OI-019); each such change is a listed change for the user to
approve (D-1, D-6). Anything else that changes a number stops the batch.

Labels used below, in plain words:
- **R6**: no deliberate numeric change. **R7**: the master plan's rule for
  the two user-C++ routes (`pmf_from_cpp` keeps working; `load_cpp_builder`
  is disabled from 0d until phase 12).
- **G5**: requirement 5 of the phase-3 cppimport guard (decision D20):
  header or layout-option changes force cppimport to rebuild the docs
  modules without editing them.
- **Plan A**: the FD-domain-steps plan; its `model_refuses()` says which
  models refuse a negative probe.
- **OI-019**: the discrete reward transform skips validation of
  zero-reward vertices. **OI-020**: its `vertices` array and a misleading
  "Failed to clone edge" error. **OI-033**: C++ `discretize` checks.
  **OI-088**: `moments(k)` wrong for k >= 13. **OI-089**: the user-C++
  routes' source set, cache key and directory. **OI-118**: `phasic::Vertex`
  copy-assignment segfault. **OI-127**: the JIT compile fails on Linux
  (`clock_gettime`).
- D-1 .. D-10: this plan's decisions (§5).

## 0. Copy-paste prompt for the implementing session

> Read `plans-and-findings/core-ssot-p0c-core-fixes-plan.md` in full
> (including §12 and any `experiments/core_ssot/p0c_review*/REPORT.md`),
> then `plans-and-findings/core-engine-ssot-plan.md` §2 (R6, R7, R13 with
> D20's G1-G8), §4 and §5, `OPEN-ITEMS.md` (Priorities, rows OI-019,
> OI-020, OI-033, OI-088, OI-089, OI-118, OI-127), `scripts/README.md` and
> `CLAUDE.md`. The plan, its decisions as the user made them (§5) and its
> evidence live on branch `plan/p0c-core-fixes` (worktree
> `/Users/kmt/phasic/.claude/worktrees/p0c-plan`). Implementation runs on
> branch `refactor/p0c-core-fixes` in worktree
> `/Users/kmt/phasic/.claude/worktrees/p0c-core-fixes`, from the plan
> branch. Check that master has not moved past the plan's base (§1); if it
> has, rebase and retake the baselines if `src/` or `tests/` changed.
> Implement phase 0c batch by batch (§7), gating each batch (§8) before the
> next. Batch 0 runs in worktree
> `/Users/kmt/phasic/.claude/worktrees/p0c-derisk` on branch
> `derisk/p0c-core-fixes` (from the plan branch), is never merged, and
> writes its findings to `plans-and-findings/core-ssot-p0c-findings.md`.
> Batches 1-4 are re-evaluated from those findings, and the Batch 0.9 items
> go to the user BEFORE Batch 1 starts. Keep every gate result directory
> outside worktrees, under `/Users/kmt/phasic/.gate_*`. Memory-cap every
> run with `scripts/gate/runcap.py` (on macOS only its RSS watchdog
> protects); one heavy run at a time; never run a reviewer alongside a test
> run. Run `pixi run install-dev` after every source change; never commit
> `pyproject.toml` or `pixi.lock` unless intended. Never `git add -A`;
> commit named paths. Never edit notebooks: list cells for the user.
> Ground every code claim (file:line, or say it is a guess). Any numeric
> change outside the approved listed changes (D-1, D-6) stops the batch and
> goes to the user. One Opus implementation review for the phase. GitHub
> (§6): the assistant may push branches other than master/main and run
> `gh workflow run`; it never pushes master/main, never takes a
> destructive GitHub action (no deleting branches, tags, runs, artifacts,
> PRs or issues; the user deletes branches), and merges into master with
> `--no-ff` only when the user says so.

## 1. State snapshot (2026-12-05)

- **master** = `d13ec650` (merge of phase 0b, determinism), pushed by the
  user. CI on the push: run 47556603186 in progress when this draft was
  written (to be checked before Batch 0). The last completed master runs:
  46886818386 (`7be49b8f`) green; run 47546173613 on the 0b tip
  `5634c690` green, no outcome change.
- **Phase 0b** merged and closed: R14 (index order) in the four C
  functions, the duplicate-edge check, the iterative SCC search, the
  heap-perturbation harness (`tests/pytest/_heap_perturb.py`).
- **Plan branch** `plan/p0c-core-fixes` from `d13ec650`, worktree
  `/Users/kmt/phasic/.claude/worktrees/p0c-plan` (no pixi environment of its
  own; plan probes ran in the main checkout's environment, whose installed
  package is the user's last `install-dev`, read-only use).
- **Main checkout** `/Users/kmt/phasic`: the user's uncommitted notebook
  edits and untracked files. Not touched by this phase.
- **Evidence** (`experiments/core_ssot/p0c_plan/`):
  `probe_dph_reward_transform.py` + `.log` (OI-019, §2.5),
  `nbscan_p0c.log` (§9), pattern file
  `scripts/nbscan_patterns/core_ssot_p0c.py`.
- **Baselines available.** Local full gate on `74e7f30e` (`src/` and
  `tests/` identical to master `d13ec650`; to be verified by diff in Batch
  0.1): `/Users/kmt/phasic/.gate_p0b_b3`. Linux: CI run 47546173613
  (`5634c690`, same `src/` and `tests/`), merged per-test results in
  `/Users/kmt/phasic/.gate_p0b_linux_b3/merged`.

## 2. Facts this plan rests on

Read from source on `d13ec650` unless marked measured or guess.

### 2.1 G5: cppimport modules do not see header changes

- The extension build installs `phasic.h`, `phasic_hash.h`,
  `phasic_log.h` into `phasic/include/c`, `phasiccpp.h`, `scc_graph.h`,
  `user_model.h`, `scc_graph.cpp` and `phasiccpp.cpp` into
  `phasic/include/cpp` (`CMakeLists.txt:365-386`).
- The docs modules list only the installed `phasiccpp.cpp` as a source
  (`docs/pages/tutorial/cpp_state_spaces.cpp:95`,
  `cpp_callback_construction.cpp:112`), no `cfg["dependencies"]`. The test
  fixture `tests/pytest/_cpp_add_epoch_fixture.cpp:193-199` adds
  `phasiccpp.cpp` and `phasiccpp.h` as dependencies;
  `_cpp_from_callback_fixture.cpp:97` does not.
- cppimport's checksum covers `cfg["dependencies"]`, the extra sources and
  the module file itself (`cppimport/checksum.py`, `checksum_save`). So a
  change to `phasiccpp.h` or `phasic.h` alone leaves the docs modules'
  cached `.so` in place, compiled against the old layout (read from
  source).
- Layout options in the installed headers: only `PHASIC_B3_VALIDATORS`
  (`phasic.h:263`, `:476`; `phasiccpp.h:540`). It is a PRIVATE compile
  definition of the extension (`CMakeLists.txt:327`); cppimport modules
  never see it. Phase 3 (G2) fixes that with an installed
  `phasic_build_config.h`; 0c only records the setting in the fingerprint.
- `phasiccpp.cpp` and the headers use CRLF line endings (`file`), so the
  generated copy must keep them byte-for-byte below its fingerprint line.

### 2.2 OI-088: factorial

- `static int fac(int n)` (`src/cpp/phasic_pybind.cpp:82-88`), used once:
  `res[i] = fac(i + 1) * rewards2[0]` in `_moments` (`:266`). 13! overflows
  a 32-bit `int`. Bound as `moments` (`:1832`). `expectation`, `variance`
  and `covariance` call `_moments` with power 1 or 2 only (`:279`, `:352`,
  `:376-425`), so only `moments(k)` with k >= 13 is wrong (measured by
  review 1: 13th moment of Exp(1) 1.93e9 instead of 6.23e9).
- The C++ API has its own copy: `phasic::Graph::moments` uses a `long`
  factorial (`api/cpp/phasiccpp.h:762-766`), exact to 20! and wrong from
  k = 21 (read from source; 21! > 2^63). The master plan's phase-4 row
  already names "gates at k >= 13 and k >= 21".
- `GraphBuilder::factorial` (`src/cpp/parameterized/graph_builder.cpp:636-642`)
  is a sequential double product, the FFI path's rule.
- **Bit identity below the overflow.** Every n! with n <= 18 is an exact
  double (18! < 2^53), so replacing the `int`/`long` product by the
  sequential double product gives the same factor bits for k <= 12 (pybind)
  and k <= 18 (C++), hence identical results there. Changes: pybind k >= 13
  and C++ k >= 21 (from wrong to right) (reasoning, to be measured in
  Batch 0.7).
- Notebooks call `moments(k)` with k <= 10 only (§9).

### 2.3 OI-118: `Vertex` copy-assignment

- `Vertex::operator=` (`phasiccpp.h:2008-2013`) does
  `graph = Graph(o.graph.rf_graph)`. That temporary is built by the private
  constructor `Graph(struct rf_graph*)` (`:1909-1912`), which does NOT
  allocate its own `rf_graph` struct: it shares `o.graph`'s and bumps the
  reference count. `Graph::operator=` (`:1837-1890`) copies from it
  correctly, but the temporary's destructor then frees "this instance's
  rf_graph struct (each copy allocates its own)" (`:353-354`), which is
  `o.graph`'s struct. `o` is left with a dangling `rf_graph`: a
  use-after-free on its next use or destruction (read from source; matches
  the measured segfault, `experiments/core_ssot/review12/p_vertex_assign_crash.log`,
  reproducer `model_crash.cpp`: `prev = v`).
- `:2010` is the private constructor's only use (searched `api/cpp`,
  `src/cpp`).
- `Edge::operator=` and `ParameterizedEdge::operator=` (`:2125-2131`,
  `:2195-2202`) assign `graph = o.graph` (the correct public copy
  assignment). The likely fix is the same line in `Vertex::operator=`
  (D-2).
- `phasiccpp.h` is compiled into every cppimport module, hence G5 first.

### 2.4 OI-089 and OI-127: `pmf_from_cpp`'s JIT

- **Directory: already secure.** `_secure_artifact_dir()`
  (`src/phasic/__init__.py:623-643`) is a per-process `mkdtemp` (0700,
  unguessable). `_compile_wrapper_library` writes the library there
  (`:1175`). The predictable `/tmp` path of OI-089 is `load_cpp_builder`'s
  (`phasic_pybind.cpp:5164`), which 0d disables.
- **Cache: in-process only.** `_lib_cache` (`:331`) is keyed on the user
  file's stem, an 8-hex md5 prefix of its text, and `discrete`
  (`:4684-4685`); every new process recompiles (fresh `mkdtemp`). The key
  ignores the phasic sources, the flags, the compiler and any file the
  user's file includes; the two `discrete` keys compile the same wrapper
  twice into the same path (`lib_name` has no `discrete`, and the second
  compile unlinks the first library, `:1178-1179`, while it is loaded;
  harmless on POSIX, read from source).
- **Source rule.** `_get_package_dir()` (`:606-616`): `PHASIC_SOURCE_DIR` if
  set, else `Path(__file__).parent.parent.parent`, which is a real tree
  only under an editable install. On this repo's installs (a copy in
  `site-packages`) it resolves to `.../lib/python3.13`, so every JIT route
  needs `PHASIC_SOURCE_DIR` (measured in the main environment).
- **Three JIT callers share `_compile_wrapper_library`:** `pmf_from_cpp`
  (`:4687`), the `pmf_from_graph` C++ wrapper (`:4538`) and
  `moments_from_graph(use_ffi=...)`'s generated wrapper (`:8260`). A new
  source rule changes all three.
- **Sources compiled** (`:1197-1205`): `phasiccpp.cpp`, `scc_graph.cpp`,
  `phasic.c`, `phasic_hash.c`, `phasic_log.c`, `scc_synthetic.c`,
  `scc_compose.c`. They include each other by RELATIVE paths:
  `src/c/phasic.h` and `src/cpp/phasiccpp.h` are one-line shims
  (`#include "../../api/c/phasic.h"`), and the C files include
  `../../api/c/phasic_hash.h`. An installed JIT source set must therefore
  keep the repo's `api/{c,cpp}` + `src/{c,cpp}` layout; flattening it into
  `include/c` breaks the includes (read from source).
- **Flags** (`:1249-1261`): C with `cc -O3 -fPIC -std=c11`, C++ with
  `g++ -O3 -fPIC -std=c++14`. CMake builds C++17 (`CMakeLists.txt:4`) and
  C with the compiler's default dialect (no `C_STANDARD` set). Strict
  `-std=c11` hides POSIX `clock_gettime` on glibc, which is OI-127
  (`phasic.c:76`; Linux CI run 46309140849). macOS's headers expose it
  regardless.
- **Tests that depend on the sources** (measured, Linux CI run
  47546173613): 43 tests SKIP today because the sources are not on disk —
  26 in `inference/test_jax_integration.py`, 11 in
  `test_gate_trace_ffi_equivalence.py`, 5 in
  `inference/test_moments_from_graph_vmap.py`, 1 in
  `test_weight_mode_probe_and_guards.py`. Seven test functions in
  `test_fd_domain_steps.py` carry a strict Linux xfail for OI-127
  (`LINUX_JIT_XFAIL`, `:42-45`), reached because
  `_fd_golden_cells._ensure_source_dir()` sets `PHASIC_SOURCE_DIR`
  (`tests/pytest/_fd_golden_cells.py:41-44`).
- **Unexplained (Batch 0.4):** run alone, `test_jax_integration.py` skips
  locally too (measured: "sources not on disk"), yet the local 0b gate log
  shows it RUNNING (9 failed, 7 passed, 10 skipped,
  `/Users/kmt/phasic/.gate_p0b_b3/tests_pytest_inference_test_jax_integration.py.log`).
  Something in the gate's environment provides the sources; it must be
  found before the skip-to-run flip can be gated.

### 2.5 OI-019 / OI-020: the discrete reward transform

- `ptd_graph_dph_reward_transform` (`src/c/phasic.c:6907`) validates only
  vertices with reward > `REWARD_EPSILON` (`:6913-6928`). Zero-reward
  vertices are eliminated by `_ptd_graph_reward_transform` without a check.
- **Measured (this plan,
  `experiments/core_ssot/p0c_plan/probe_dph_reward_transform.log`, main
  environment):** a zero-reward vertex with row sum 1.5 returns a clean pmf
  (no error); a NEGATIVE weight on a zero-reward vertex also returns a
  clean pmf (no error). OI-019 confirmed; its scope includes negative
  weights.
- **OI-020 as recorded is stale and one part is a new defect.** The
  success path frees `vertices` (`:6988`, since 2020). The bug-4 fix
  (`800bd220`, 2026-11-24) added `free(vertices)` to the error path of the
  second check (`:7007-7012`), which runs AFTER `:6988`: a double free
  whenever that check fails (read from source). The probe's reward-2 case
  did not reach it (the merged row stayed valid); Batch 0.3 builds a case
  that does, under ASan. The "Failed to clone edge" message
  (`phasic.c:1344`) was not reproduced by the probe's negative-weight case
  (it returned a pmf instead); Batch 0.3 finds the path that gives it.
- Python: `Graph.reward_transform` dispatches on `is_discrete` to the
  binding `reward_transform_discrete` (`__init__.py:3646-3657`), which
  accepts only INTEGER rewards: a float array raises a pybind `TypeError`
  (measured). Not in scope; recorded for OI follow-up (§11).
- Master plan §4 lists 0c among the phases that move a refusal ("0c
  (discrete reward-transform validation)"): any route that calls this
  function per theta (to be enumerated in Batch 0.3) changes what Plan A's
  `model_refuses()` must say.

### 2.6 OI-033: already fixed

- The scalar rate check is finite and > 0 (`phasiccpp.cpp:492-500`,
  `discretize_check_rate`); the "(0, 1)" rule was removed (header comment
  `phasiccpp.h:1120-1122`). The callback overload rejects non-finite and
  negative rates (`phasiccpp.cpp:633-639`) and an empty callback
  (`:679-680`). Both landed in `fcd70289` (C++ discretize at parity,
  merged 2026-10-15).
- `joint_prob_graph`'s rate coefficient (the former `mutation_rate`) is
  checked: a real number, finite and > 0 (`__init__.py:11310-11320`).
- Pins exist for discretize messages (`tests/pytest/_discretize_pins.py`,
  `test_discrete_row_sum.py`); none found for `event_rate_coefficient`
  (searched `tests/`). 0c adds the missing pins and closes the row.

### 2.7 The serialize reader

- `serialize()` writes 16 keys and no version: `states`,
  `vertex_indices`, `edges`, `start_edges`, `param_edges`,
  `start_param_edges`, `constant_edges`, `param_length`, `state_length`,
  `n_vertices`, `dyn_ordering`, `is_discrete`, `was_dph`, `is_aux`,
  `weight_mode`, `weight_formula_tape` (`src/phasic/_graph_serialize.py`,
  `serialize`, incl. `:248-253`).
- `from_serialized` (`:257`) requires 8 keys (`:323-331`), reads the rest
  with `.get` defaults (`:643`, `:698-734`) and ignores any other key.
- Callers: `graph_cache.py:347` and the retired
  `hierarchical_trace_cache.py` (`:442`, `:730`, `:758`, `:864`; deleted in
  phase 2). The master plan's producers to enumerate:
  `serialize_scc_synth` (`distributed_scc.py:77`), `compute_repository`,
  `_apply_weight_callback` (`__init__.py:965`), plus the graph cache's own
  entries.
- **The graph cache is already loud.** A load checks a format constant
  (`graph_cache.py:322-326`, `GRAPH_CACHE_FORMAT`) and turns any
  `from_serialized` failure into `GraphCacheLoadError` with "ways out"
  (`:341-353`, `_LOAD_WAYS_OUT` `:67-71`); nothing catches it
  (`__init__.py:1981`). That is the graph-cache-stale fix's design
  (plans-and-findings/bug5-graph-cache-plan.md). The master plan's 0c row
  says "cache MISS" for unknown keys; the two disagree (D-9).

## 3. Goal and definition of done

0c is done when, on a merge to master:

1. **G5.** The installed `phasiccpp.cpp` starts with a fingerprint line
   covering every installed header and the `PHASIC_B3_VALIDATORS` setting;
   a header-only change rebuilds the docs modules and the test fixtures on
   next import, and an unchanged install does not (tested).
2. **OI-088.** `moments(k)` is right for k >= 13 through pybind and for
   k >= 21 through the C++ API (D-1), bit-identical below; tests at
   k = 12, 13, 20, 21, 25 against closed forms.
3. **OI-118.** `prev = v` in C++ works (cppimport fixture and CTest), under
   ASan with no error.
4. **OI-089 (`pmf_from_cpp` part) and OI-127.** The complete JIT source set
   is installed in the repo layout; one source rule (installed tree,
   `PHASIC_SOURCE_DIR` override); the in-process cache key covers the user
   source, every compiled source and header, the flags and the compiler
   identity; the JIT compiles on Linux. Tests: a changed source tree
   recompiles; `pmf_from_cpp` works with `PHASIC_SOURCE_DIR` unset on a
   non-editable install; its forward values are bit-identical to today's
   (FD golden cells).
5. **OI-019 / OI-020.** The discrete reward transform validates every row
   before eliminating; the double free is gone; the error names the vertex
   and the bad weight. Refusal changes listed and approved (D-6), Plan A's
   `model_refuses()` updated if a per-theta route is affected.
6. **OI-033.** Pins for the remaining checks; row closed.
7. **Serialize.** `from_serialized` rejects unknown keys (and a `version`
   key it does not know) with a clear error; the graph cache follows D-9.
8. **Gates (§8):** local suite no new failures against the base baseline;
   Linux CI no new failures against master; the tests that change from
   skip to run (§2.4) are accounted for per test (D-7); notebooks of §9
   smoke-tested; one Opus implementation review.
9. **Records:** OPEN-ITEMS rows OI-019, OI-020, OI-033, OI-088, OI-118,
   OI-127 closed or updated, OI-089 narrowed to its 0d/12 parts; master
   plan row 0c; findings file.

## 4. The change (design)

### 4.1 G5 fingerprint (build only)

A CMake step generates `${CMAKE_BINARY_DIR}/generated/phasiccpp.cpp`:
line 1 `// phasic-api-fingerprint: sha256=<hex> validators=<0|1>`, line 2
`#line 1 "phasiccpp.cpp"`, then the source bytes unchanged (CRLF kept).
The hash covers the installed headers in a fixed order (`phasic.h`,
`phasic_hash.h`, `phasic_log.h`, `phasiccpp.h`, `scc_graph.h`,
`user_model.h`) and `scc_graph.cpp`. The `install(FILES ...)` for
`phasic/include/cpp` installs the generated file instead of
`src/cpp/phasiccpp.cpp`. Regeneration: an `add_custom_command` whose
`DEPENDS` lists the hashed files (or `CMAKE_CONFIGURE_DEPENDS`; Batch 0.5
picks the one scikit-build-core actually reruns). The JIT tree (§4.3)
keeps the raw source. `#line 1` keeps compiler diagnostics on the original
line numbers.

### 4.2 Native fixes

- **OI-088 (D-1):** one `static inline double phasic_factorial(int n)`
  (sequential double product, as `GraphBuilder::factorial`) used by
  `_moments` and `phasic::Graph::moments`; `fac()` deleted.
- **OI-118 (D-2):** `Vertex::operator=` assigns `graph = o.graph;`; the
  private constructor `Graph(struct rf_graph*)` is deleted (its only use
  goes).
- **OI-019 / OI-020 (D-6):** at the top of `ptd_graph_dph_reward_transform`,
  `ptd_dph_check_vertex` on every vertex except absorbing ones (the
  starting vertex included only if Batch 0.3 shows its row is held to the
  same rule elsewhere, e.g. `ptd_dph_validate_row_sums`, `phasic.c:6898`,
  checks all vertices). The `free(vertices)` in the second check's error
  path (`:7010`) is removed. The error message is the existing
  `ptd_dph_check_vertex` one.

### 4.3 The JIT source set and rule (D-3, D-4, D-5)

- **Install:** `phasic/include/jit/` mirrors the repo layout:
  `api/c/{phasic.h,phasic_hash.h}`, `api/cpp/{phasiccpp.h,scc_graph.h,scc_graph.cpp,user_model.h}`,
  `src/c/{phasic.c,phasic_hash.c,phasic_log.c,phasic_log.h,phasic.h,scc_synthetic.c,scc_compose.c}`,
  `src/cpp/{phasiccpp.cpp,phasiccpp.h}` (raw copies). `include/c` and
  `include/cpp` stay as they are (D20 depends on them).
- **Rule:** `_jit_source_root()` returns `PHASIC_SOURCE_DIR` if set
  (developer override, logged once at INFO), else
  `Path(phasic.__file__).parent / "include" / "jit"`; missing files raise
  the existing `RuntimeError` naming both. `_get_package_dir()`'s
  `__file__`-relative default goes (an editable install has the installed
  tree too, Batch 0.4 checks).
- **Key:** the in-process `_lib_cache` key becomes sha256 over (the
  wrapper code, which embeds the user file's absolute path; the user file's
  bytes; every compiled source and every header in the JIT tree; the exact
  compile and link argument lists; `cc --version` and `g++ --version`
  output, read once per process). `lib_name` gets `discrete` folded in so
  the two variants stop sharing a path. Scope: per process, as today
  (D-4).
- **Flags (D-5):** C without `-std=c11` (the compiler's default dialect,
  as CMake builds it) or `-std=gnu11`; C++ `-std=c++17` as CMake. Batch 0.4
  checks `pmf_from_cpp` forward values bit-identical against the FD golden
  cells on macOS and that Linux compiles.

### 4.4 Serialize reader (D-9)

`from_serialized` keeps a module constant `_KNOWN_SERIALIZE_KEYS` (the 16
of §2.7 plus any extra key Batch 0.6 finds a producer writing) and raises
`ValueError` naming the unknown keys, with a sentence that the dict may
come from a newer phasic. A `version` key is unknown today and so rejected
(phase 5 introduces it). The graph cache already wraps that error
(`GraphCacheLoadError`); D-9 decides whether it stays loud or becomes a
miss.

## 5. Decisions for the user

Each with options; the recommendation first.

- **D-1 OI-088 scope.** (a) Fix both factorials (pybind k >= 13, C++ API
  k >= 21) with one shared double-product helper (recommended: the same
  defect class, one rule, the C++ fix rides on G5 anyway). (b) Fix only the
  pybind `fac()` (the OI row's literal scope); the C++ k >= 21 defect gets a
  new OI row and waits for phase 4. Listed change either way: `moments(k)`
  values for k >= 13 (pybind) [and k >= 21 (C++)], wrong today.
- **D-2 OI-118 fix.** (a) `graph = o.graph;` and delete the private
  aliasing constructor (recommended: matches `Edge`/`ParameterizedEdge`,
  removes the only way to alias an `rf_graph` struct). (b) Keep the
  constructor but make it allocate its own struct (keeps a constructor
  nothing else uses).
- **D-3 Where the JIT sources live.** (a) A mirrored tree
  `phasic/include/jit/` with the repo layout (recommended: the relative
  includes work unchanged, `include/c` and `include/cpp` untouched).
  (b) Flatten into `include/c` / `include/cpp` and rewrite the relative
  includes (touches every C file's include lines and the two shims).
- **D-4 Library cache.** (a) Keep the per-process compile; extend the
  in-process key (recommended: no new on-disk artifact, no new trust
  question; each process pays one compile, as today). (b) Add a persistent
  per-user cache keyed on the full key (faster repeat processes; adds a
  directory-ownership and planting surface, i.e. the OI-089 problem in a
  new place).
- **D-5 OI-127 fix.** (a) JIT flags mirror CMake's dialects (C default or
  `gnu11`, C++17) (recommended: no change to the extension's build; the
  same rule the master plan's phase 1 (D15) wants: the JIT compiles like
  the extension). (b) `#define _POSIX_C_SOURCE 199309L` at the top of
  `phasic.c` (changes the extension's translation unit too; R6 risk is
  nil but it is a change to every build).
- **D-6 OI-019 refusal change.** (a) Validate every non-absorbing row
  before the transform (recommended): graphs that today return a pdf from
  an invalid row (measured: row sum 1.5 and a negative weight) raise the
  existing `ptd_dph_check_vertex` error instead. Listed change: those
  models now refuse; if a per-theta route calls this function (Batch 0.3),
  Plan A's `model_refuses()` changes in the same commit. (b) Validate only
  zero-reward rows (same refusals; one more branch). (c) Leave as is and
  reword OI-019 (keeps a silent wrong answer).
- **D-7 Tests that change from skip to run (§2.4).** Installing the
  sources makes 43 Linux tests run (and possibly local ones, Batch 0.4).
  Some fail today when they run (locally 9 in `test_jax_integration.py`,
  all "needs a parameterized model" `ValueError`s, i.e. stale tests, not
  JIT faults). (a) Every test that starts running is classified in Batch 0:
  passes, or fails for a pre-existing reason, which gets an OI row and a
  strict xfail naming it, in the same commit (recommended: the suite gate
  stays "no new failures" and every hidden defect is registered). (b) Keep
  the skip conditions keyed on `PHASIC_SOURCE_DIR` so nothing changes
  outcome (hides the installed route from the suite: the definition of
  done 4 test would be the only one exercising it). (c) Fix the stale tests
  in 0c (scope growth).
- **D-8 Notebook check.** (a) An nbsmoke run of the §9 notebooks with
  C2/C4 hits (discrete reward transforms; the cppimport notebook),
  base vs tip (recommended: the cppimport rebuild and the new refusal are
  the two user-visible changes). (b) All notebooks (killed by memory
  pressure in 0b). (c) None.
- **D-9 Unknown serialize keys.** (a) `from_serialized` raises
  `ValueError`; the graph cache keeps its loud `GraphCacheLoadError` with
  ways out (recommended: matches the graph-cache-stale fix's design and
  the no-silent-fallbacks rule; a rolled-back build stops with a clear
  message instead of recomputing silently). The master plan's 0c row
  ("cache MISS") is amended to match. (b) As the master plan says: a cache
  entry with unknown keys is a miss (logged warning, recomputed,
  overwritten); a clear error elsewhere.
- **D-10 OI-033.** (a) Close with pins: a CTest calling the C++ API
  (`discretize(NaN)`, `discretize(0.0)`, `discretize(2.0)` accepted, a
  callback returning NaN or a negative rate) and a pytest pin for
  `event_rate_coefficient` (recommended). (b) Close by reference to the
  existing pins only.

## 6. Pushing and GitHub actions

Per the project rule (memory, 2026-12-05): the assistant pushes
`derisk/p0c-core-fixes` and `refactor/p0c-core-fixes` itself and
dispatches CI with `gh workflow run native-tests.yml --ref <branch> -f
mode=suite` (or `derisk` / `rerun`), then reads the run. It never pushes
master/main and takes no destructive GitHub action; the user deletes
remote branches. The merge into master is `--no-ff`, on the user's word.

## 7. Batches

### Worktrees and environments (all batches)

- Batch 0: worktree `/Users/kmt/phasic/.claude/worktrees/p0c-derisk`,
  branch `derisk/p0c-core-fixes` from the plan branch, own pixi
  environment (`pixi install`, `pixi run install-dev`). Never merged.
- Batches 1-4: worktree `/Users/kmt/phasic/.claude/worktrees/p0c-core-fixes`,
  branch `refactor/p0c-core-fixes` from the plan branch, own environment.
- A base environment for A/B: the 0b plan's `p0b-base` worktree is gone;
  Batch 0.1 creates `/Users/kmt/phasic/.claude/worktrees/p0c-base`
  (detached at `d13ec650`, own environment) for nbsmoke and bit-identity
  A/B; removed at the end of the phase.
- Every gate result directory: `/Users/kmt/phasic/.gate_p0c_*`.

### Batch 0: de-risk (`p0c-derisk`, never merged)

- **0.1 Baselines.** Confirm `git diff 74e7f30e d13ec650 -- src tests` is
  empty; if so, `.gate_p0b_b3` (local) and CI run 47546173613 (Linux) are
  the base baselines; otherwise retake the local gate on `p0c-base`.
  Confirm master CI run 47556603186 green.
- **0.2 OI-118.** Reproduce `model_crash.cpp`'s `prev = v` as a cppimport
  module and as a CTest under ASan on the base build; prototype D-2 (a);
  ASan clean; the existing cppimport tests pass.
- **0.3 OI-019 / OI-020.** (i) Enumerate every caller of
  `ptd_graph_dph_reward_transform` (pybind, `phasic::Graph`, GraphBuilder /
  FFI, samplers) and whether any runs per theta. (ii) Build a case that
  reaches the second check's error path (`:7007`) and show the double free
  under ASan; build the "Failed to clone edge" case. (iii) Prototype D-6 (a)
  and run it over every discrete model the suite builds (the suite's
  discrete files, plus fresh `joint_prob_graph` results, discrete by
  default, and `discretize()` results): count new refusals; any refusal of
  a model the suite treats as valid stops and goes to the user.
- **0.4 JIT.** (i) Find what gives the local 0b gate the sources (§2.4,
  unexplained) and list, per environment (local macOS, Linux CI), the tests
  whose outcome depends on source availability. (ii) Prototype §4.3
  (install tree, rule, key, flags). (iii) Locally and on Linux (CI
  dispatch on the derisk branch, mode `derisk` or `suite`): which tests
  change outcome, each classified for D-7. (iv) `pmf_from_cpp` forward
  values bit-identical to the FD golden cells (macOS) and the Linux xfails
  of OI-127 XPASS. (v) Editable install (`pip install -e .` in a scratch
  copy, if scikit-build-core supports it here): the installed tree exists.
- **0.5 G5.** Prototype §4.1; show (i) after `install-dev` with a changed
  comment in `phasiccpp.h`, `import` of `cpp_state_spaces` (a read-only
  copy) and the two test fixtures rebuilds, (ii) a second import does not,
  (iii) the generated file is byte-identical to the source below line 2.
  Pick the regeneration mechanism that scikit-build-core reruns.
- **0.6 Serialize producers.** Run every producer of §2.7 on every graph
  kind (linear, log, formula, callback; continuous, native DPH, was_dph,
  joint, epoch; with and without rewards) and on existing graph-cache
  entries under `~/.phasic_cache` (read-only listing of keys; never
  modified): record the key sets; the known set is their union.
- **0.7 Factorial.** Measure k = 1..25 on Exp(1) and an Erlang(3) through
  `moments` and the C++ API (CTest): bit-identical to today for k <= 12
  (pybind) and k <= 18 (C++), equal to the closed form within 1e-12
  relative for larger k after the fix.
- **0.8 Findings.** `plans-and-findings/core-ssot-p0c-findings.md`: each
  item's result, the D-7 table (test, platform, outcome before/after,
  reason, proposed OI), the refusal count of 0.3, the producer key sets,
  and the re-evaluated Batches 1-4.
- **0.9 To the user before Batch 1:** the D-7 table, any refusal of 0.3,
  any producer key outside §2.7, and anything that contradicts §2.

### Batch 1: native fixes (`refactor/p0c-core-fixes`)

G5 fingerprint (§4.1) first, then OI-088, OI-118, OI-019/020 (§4.2) with
their tests: pytest (moments closed forms at k = 12, 13, 20, 21, 25; the
discrete-transform refusals and messages; a cppimport fixture doing
`prev = v`), CTest (C++ moments, `prev = v`, OI-033 pins of D-10), the G5
rebuild test. Plan A `model_refuses()` updated in the same commit if 0.3
found a per-theta route.

### Batch 2: the JIT (`refactor/p0c-core-fixes`)

§4.3: install tree, rule, key, flags; the OI-127 xfail markers removed in
the same commit; the D-7 outcome of every test that starts running (OI rows
+ strict xfails, or passes); new tests: a changed source tree recompiles
(copy the JIT tree to a temporary `PHASIC_SOURCE_DIR`, change a comment in
`phasic.c`, expect a new library path); works with `PHASIC_SOURCE_DIR`
unset; two `discrete` variants get two libraries.

### Batch 3: serialize reader and pins

§4.4 with tests (unknown key, `version` key, every producer's dict accepted);
the graph-cache behaviour of D-9 with its test; OI-033 pytest pin.

### Batch 4: records, notebooks, review, final CI, merge

OPEN-ITEMS rows; master plan row 0c; CLAUDE.md only if a rule changed (the
JIT source rule is worth one paragraph); findings; D-8 nbsmoke; one Opus
implementation review (not alongside a test run); final local gate and CI
on the tip; then to the user for the merge.

## 8. Gate plan

| After | Local | Linux CI | Other |
|---|---|---|---|
| Batch 0 | targeted probes; ASan runs | one dispatch on the derisk branch (0.4) | findings to the user |
| Batch 1 | full gate vs base (`run_suite.sh --out /Users/kmt/phasic/.gate_p0c_b1`) | `suite` dispatch, per-test compare vs master | CTest locally |
| Batch 2 | full gate vs base | `suite` dispatch | D-7 table matches the observed changes exactly |
| Batch 3 | targeted (serialize, graph cache) | — | — |
| Batch 4 | full gate on the reviewed tip | `suite` dispatch on the final tip | nbsmoke (D-8); review |

Comparisons use `scripts/gate/compare.py` with `--new-file` for new test
files. "No new failures" is the rule; every outcome change must be in the
D-7 table or a listed change. Bit identity: the FD golden cells (which
include `pmf_from_cpp`) stay bitwise; `moments` k <= 12 bitwise. No
benchmark gate: no hot path changes, except the added row check in the
discrete reward transform, which is O(edges) once per call; Batch 0.3
measures it at ~60k vertices and reports if it exceeds 5% of the
transform's time.

## 9. Affected notebooks (generated; never edited)

From `experiments/core_ssot/p0c_plan/nbscan_p0c.log` (scan of the main
checkout's `docs/pages`, patterns `scripts/nbscan_patterns/core_ssot_p0c.py`):

- **C1 `moments()` (OI-088):** 9 cells in 4 notebooks; every call uses
  k <= 10 (checked by parsing the cells), so unaffected.
- **C2 reward transforms (OI-019):** 31 cells in 11 notebooks, among them
  `tutorial/discrete.ipynb` [13, 29, 37, 45, 50] (discrete), and
  `tutorial/properties.ipynb`, `parametrization.ipynb`,
  `state-lumping.ipynb`, `svgd-multi-feature.ipynb`,
  `time-inhomogeneous.ipynb`, `vignettes/uranium_decay.ipynb`, and R
  benchmarks (the scan cannot tell discrete from continuous). A cell
  changes only if its graph is discrete AND has an invalid row.
- **C3 `pmf_from_cpp` / `load_cpp_builder`:** none.
- **C4 cppimport:** `tutorial/state-space.ipynb` [49, 51, 56, 57]: its
  modules rebuild once after install (G5) and compile the OI-118 fix.
- **C5 discretize / `joint_prob_graph` (OI-033 pins only):** 46 cells in 15
  notebooks; no behaviour change expected.
- **C6 serialize / graph cache:** none.

## 10. Risks

- **The skip-to-run flip hides more than it shows.** 43 Linux tests start
  running; some fail for reasons unrelated to 0c. Mitigation: D-7 (a), the
  table in Batch 0.
- **G5 regeneration not rerun by scikit-build-core** leaves a stale
  fingerprint. Mitigation: Batch 0.5 proves the mechanism with a
  header-only edit.
- **Whole-graph validation refuses a model the suite or users treat as
  valid** (fresh joint graphs; rows at 1 + tolerance). Mitigation: Batch
  0.3 runs it over every discrete model the suite builds; refusals go to
  the user.
- **The JIT flag change moves a `pmf_from_cpp` number.** Mitigation: FD
  golden cells bitwise; a change stops the batch.
- **Installed sources make the wheel larger** (phasic.c is large).
  Accepted; the size is recorded in the findings.
- **The cppimport rebuild in the docs** costs one compile per module after
  each install: intended (that is G5).

## 11. Out of scope

- `load_cpp_builder` (0d disables it; phase 12 rebuilds it): its `/tmp`
  path, compile, OI-116.
- The full cppimport guard (phase 3: G1-G4, G6-G8, `phasic_build_config.h`).
- D15 (`-ffp-contract=off`, phase 1).
- A persistent JIT library cache (D-4 (b)).
- The discrete reward transform's integer-only binding (§2.5): new OI row
  proposed in Batch 4.
- Any version key WRITTEN by `serialize()` (phase 5).

## 12. Review dispositions

(none yet)
