# Refactor phase 0c: cheap core fixes

**Status: v8, 2026-12-06. v8 adds decision D-11 (explicit 2-D theta into
six FFI wrappers writes past the output buffer; found by review 6 m6,
investigated in `experiments/core_ssot/p0c_ffi_batch/FINDINGS.md`; user
decision 2026-12-06: fix it in Batch 1, and an explicit 2-D theta returns
the batch; §4.5, §5 D-11). v6 SIGNED OFF by the user 2026-12-06 (all ten
recommendations, D-1 .. D-10 option (a)); Batch 0 complete (findings on
`derisk/p0c-core-fixes`). v7 folds in review 6 (Opus, adversarial, the
remaining Batches 1-4 against the Batch 0 findings and the prototype; 0
blockers, 1 major, 6 minors; user decision 2026-12-06: fold in as an
amendment, no further review round, and build the real G5 rebuild test).
v7 changes no decision; it narrows D-6 (a)'s description of the
continuous-misuse change to what the code does (§12 round 6, m4). No
library code changed yet.** Five
adversarial review rounds (Opus): round 1 of v1 at `b513683a` (CHANGES
REQUIRED, 1 blocker, 6 majors, 15 minors); round 2 of v2 at `e10b11c6`
(CHANGES REQUIRED, 0 blockers, 3 majors, 10 minors; the pointer-member
design found sound); round 3 of v3 at `76668d0e` (CHANGES REQUIRED, 0
blockers, 1 major, 8 minors; the major is procedural: how Plan A's grid is
rerun); round 4 of v4 at `fd8ac4d3`, narrow, round-3 changes only (CHANGES
REQUIRED, 0 blockers, 1 major, 4 minors; the major again procedural: the
grid's tip run had no JIT sources); round 5 of v5 at `c685233f`, narrow,
round-4 changes only (PASS, 0 blockers, 0 majors, 2 minors). All folded in
(§12; v6 adds only round 5's two minors and its implementer note); reports
`experiments/core_ssot/p0c_review{1,2,3,4,5}/REPORT.md`. Decisions D-1 .. D-10
(§5): all option (a), user sign-off 2026-12-06 ("yes, approve all
recommendations").

**Read first: decision D-2 (the `phasic::Vertex` copy-assignment fix).**
Review 1 found that v1's fix (`graph = o.graph;`, the same line `Edge` uses)
would make `a = b`, with `a` and `b` from two DIFFERENT graphs, silently
turn `a`'s whole graph into a second handle on `b`'s graph (measured), and
that `Edge` assignment already does exactly that today. `Vertex::graph` and
`Edge::graph` are references to the user's `Graph` object, so assigning
"through" them assigns the user's graph. The plan (since v2) recommends making those members
pointers, so assignment rebinds and never touches a graph.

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

Master plan §4 adds: 0c "checks against Plan A's Batch 0 grid" (the
refusal grid) and "makes TODAY's serialize reader reject unknown versions
and keys".

Size: S relative to 0d, M in absolute terms. Against the master plan's
assumptions: OI-033 is already fixed (pins only); the secure directory
exists; there is no cross-process library cache. Larger than assumed: the
copy-assignment fix is a small API redesign (D-2); the JIT source rule
moves 36 skipped Linux tests to running (§2.4) and needs a gate-tool
extension to check that exactly (§8); OI-127 joins (the Linux JIT
compile, without which `pmf_from_cpp` cannot be tested on Linux); a
negative-reward segfault joins the reward-transform item (§2.5).

The master plan's rule R6 (no deliberate numeric change during the
refactor) applies. This phase changes numbers only where a result is wrong
today (OI-088) and changes refusals only where a model is invalid today
(OI-019, negative rewards); each is a listed change for the user to approve
(D-1, D-6). Anything else that changes a number or a refusal stops the
batch.

Labels used below, in plain words:
- **R6**: no deliberate numeric change. **R7**: the master plan's rule for
  the two user-C++ routes (`pmf_from_cpp` keeps working; `load_cpp_builder`
  is disabled from 0d until phase 12). **D15**: the approved build-wide
  `-ffp-contract=off`, applied in phase 1, not here. **D20**: the cppimport
  route is kept as a guarded same-install route; **G5** is its requirement
  that header or layout-option changes rebuild the docs modules unedited.
- **Plan A**: the FD-domain-steps plan; its `model_refuses()` says which
  models refuse a negative probe; its Batch 0 refusal grid records, per
  cell, whether the forward refuses and with which message.
- **was_dph**: the C flag of graphs made by `discretize()` or
  `joint_prob_graph` (rows may be un-normalised; auto-normalised per theta).
  **Native DPH**: a discrete graph built directly with probabilities.
- **OI-019**: the discrete reward transform skips validation of
  zero-reward vertices. **OI-020**: its `vertices` array and a misleading
  "Failed to clone edge" error. **OI-033**: C++ `discretize` checks.
  **OI-088**: `moments(k)` wrong for k >= 13. **OI-089**: the user-C++
  routes' source set, cache key and directory. **OI-118**: `phasic::Vertex`
  copy-assignment segfault. **OI-127**: the JIT compile fails on Linux
  (`clock_gettime`).
- D-1 .. D-11: this plan's decisions (§5; D-11 added in v8).

## 0. Copy-paste prompt for the implementing session

> Read `plans-and-findings/core-ssot-p0c-core-fixes-plan.md` in full
> (including §12 and `experiments/core_ssot/p0c_review*/REPORT.md`), then
> `plans-and-findings/core-engine-ssot-plan.md` §2 (R6, R7, R13 with D20's
> G1-G8), §4 and §5, `OPEN-ITEMS.md` (Priorities, rows OI-019, OI-020,
> OI-033, OI-088, OI-089, OI-118, OI-127), `scripts/README.md` and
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
> outside worktrees, under `/Users/kmt/phasic/.gate_*`. Run every local
> gate with `PHASIC_SOURCE_DIR` UNSET, base and tip alike (§8); the one
> exception is Plan A's grid on a tree without the installed JIT tree,
> which sets it to that worktree (Batch 0.3 (ii)). Memory-cap
> every run with `scripts/gate/runcap.py` (on macOS only its RSS watchdog
> protects); one heavy run at a time; never run a reviewer alongside a test
> run. Run `pixi run install-dev` after every source change; never commit
> `pyproject.toml` or `pixi.lock` unless intended. Never `git add -A`;
> commit named paths. Never edit notebooks: list cells for the user.
> Ground every code claim (file:line, or say it is a guess). Any numeric or
> refusal change outside the approved listed changes (D-1, D-6, D-11) stops the
> batch and goes to the user. One Opus implementation review for the
> phase. GitHub (§6): the assistant may push branches other than
> master/main and run `gh workflow run`; it never pushes master/main, never
> takes a destructive GitHub action (no deleting branches, tags, runs,
> artifacts, PRs or issues; the user deletes branches), and merges into
> master with `--no-ff` only when the user says so.

## 1. State snapshot (2026-12-05)

- **master** = `d13ec650` (merge of phase 0b, determinism), pushed by the
  user. CI on the push: run 47556603186 (to be confirmed green in Batch
  0.1). Run 47546173613 on the 0b tip `5634c690` (same `src/` and
  `tests/`) is green with no outcome change against master.
- **Phase 0b** merged and closed (index order in the four C functions,
  the duplicate-edge check, the iterative SCC search, the heap-perturbation
  harness `tests/pytest/_heap_perturb.py`).
- **Plan branch** `plan/p0c-core-fixes` from `d13ec650`, worktree
  `/Users/kmt/phasic/.claude/worktrees/p0c-plan`, pushed. No pixi
  environment of its own; plan and review probes ran with the main
  checkout's environment (read-only use) or a standalone ASan build of a
  source copy.
- **Main checkout** `/Users/kmt/phasic`: the user's uncommitted notebook
  edits and untracked files. Not touched by this phase.
- **Evidence:** `experiments/core_ssot/p0c_plan/`
  (`probe_dph_reward_transform.py` + `.log`, `nbscan_p0c.log`; pattern
  file `scripts/nbscan_patterns/core_ssot_p0c.py`);
  `experiments/core_ssot/p0c_review1/` (`REPORT.md`, the ASan
  `probe_vertex_assign*`, `probe_wholegraph_rows*`,
  `probe_dlopen_same_path*`, `probe_factorial_exact*`);
  `experiments/core_ssot/p0c_review2/` (`REPORT.md`,
  `probe_mv_ffi_invalid_row*`, `probe_ref_vs_ptr_layout*`,
  `probe_cppimport_trailer.log`, `probe_cppimport_copy_stale*`).
- **Baselines.** Linux: CI run 47546173613, merged per-test results in
  `/Users/kmt/phasic/.gate_p0b_linux_b3/merged` (no `PHASIC_SOURCE_DIR` on
  CI). Local: `/Users/kmt/phasic/.gate_p0b_b3` was taken WITH
  `PHASIC_SOURCE_DIR` set (the 0b gate rule), so it is NOT the 0c base;
  Batch 0.1 retakes the local base without it.

## 2. Facts this plan rests on

Read from source on `d13ec650` unless marked measured or guess.

### 2.1 G5: cppimport modules do not see header changes

- The extension build installs `phasic.h`, `phasic_hash.h`,
  `phasic_log.h` into `phasic/include/c`, and `phasiccpp.h`,
  `scc_graph.h`, `user_model.h`, `scc_graph.cpp`, `phasiccpp.cpp` into
  `phasic/include/cpp` (`CMakeLists.txt:365-386`), next to the extension
  (`:359`).
- The docs modules list only the installed `phasiccpp.cpp` as a source
  (`docs/pages/tutorial/cpp_state_spaces.cpp:95`,
  `cpp_callback_construction.cpp:112`), no `cfg["dependencies"]`. The test
  fixture `tests/pytest/_cpp_add_epoch_fixture.cpp:193-199` adds
  `phasiccpp.cpp` and `phasiccpp.h` as dependencies;
  `_cpp_from_callback_fixture.cpp:97` does not.
- cppimport's checksum covers `cfg["dependencies"]`, the extra sources and
  the module file (`cppimport/checksum.py`, `checksum_save`; confirmed by
  review 1). A change to a header alone leaves the docs modules' cached
  `.so` in place.
- The only layout option in the installed headers is
  `PHASIC_B3_VALIDATORS` (`phasic.h:263`, `:476`; `phasiccpp.h:540`), set
  privately on the extension and on libphasic / libphasiccpp
  (`CMakeLists.txt:45-46`, `:71-72`, `:327`). Phase 3 (G2) makes it
  visible to modules; 0c only records it in the fingerprint.
- Line endings: `phasic.h` LF, `phasiccpp.cpp` mixed CRLF/LF (review 1);
  `phasiccpp.cpp` has NO final newline (measured, review 2 m7).
- **G5 holds per environment.** cppimport stores the ABSOLUTE dependency
  paths in each `.so` trailer and re-hashes those files on import
  (`checksum.py:13-31`, `:65-81`; `release_mode` is set nowhere). The cached
  docs modules list the MAIN environment's `phasiccpp.cpp`
  (`p0c_review2/probe_cppimport_trailer.log`), and nbsmoke copies sibling
  files including the `.so` (`scripts/nbsmoke.py:87-89`), so a smoke run in
  another environment validates against the main environment's files and
  can load a module built elsewhere (`probe_cppimport_copy_stale.log`).
  `__FILE__` appears in the error macros `phasic.h:1558`, `:1575`, so a
  `#line` directive would change printed messages.
- `pyproject.toml` sets no scikit-build-core build directory, so each
  `pip install` (hence `install-dev`) configures in a fresh temporary
  directory and any generation step reruns (review 1 m6; Batch 0.5
  confirms).

### 2.2 OI-088: factorial

- `static int fac(int n)` (`src/cpp/phasic_pybind.cpp:82-88`), used once in
  `_moments` (`:266`), bound as `moments` (`:1832`). `expectation`,
  `variance`, `covariance` call `_moments` with power 1 or 2 only (`:279`,
  `:352`, `:376-425`). 13! overflows `int`: only `moments(k)`, k >= 13, is
  wrong (review 1 of the master plan measured 1.93e9 for the 13th moment
  of Exp(1), true 6.23e9).
- The C++ API copy, `phasic::Graph::moments`, uses a `long` factorial
  (`api/cpp/phasiccpp.h:762-766`): wrong from k = 21 on Linux/macOS (64-bit
  `long`) and from k = 13 on Windows (32-bit `long`).
- `GraphBuilder::factorial` (`graph_builder.cpp:636-642`) is a sequential
  double product.
- **Bit identity (measured, `p0c_review1/probe_factorial_exact.log`):**
  every n! up to 22! is exact as a sequential double product, and
  `(double)` of the exact integer equals it, so the double helper gives
  identical results for pybind k <= 12 and C++ k <= 20 (64-bit `long`).
- Other factorial copies left for phase 4: `__init__.py:8210` (the
  `moments_from_graph` generated wrapper), `ptd_dph_factorial`
  (`phasic.c:11685`), `d_factorial` (`graph_builder.cpp:804`),
  `math.factorial` in Python.
- Notebooks call `moments(k)` with k <= 10 only (§9).

### 2.3 OI-118: `Vertex` copy-assignment (corrected by review 1)

- `Vertex::graph`, `Edge::graph` (inherited by `ParameterizedEdge`) are
  REFERENCES to the user's `Graph` object: `Graph &graph;`
  (`phasiccpp.h:2053`, `:2069`). Assigning through them calls
  `Graph::operator=` on the user's graph; it never rebinds the member.
- `Vertex::operator=` (`:2008-2013`) does
  `graph = Graph(o.graph.rf_graph);`. The temporary is built by the private
  constructor `Graph(struct rf_graph*)` (`:1909-1912`), which shares the
  source graph's `rf_graph` struct instead of allocating one. When `prev`
  and `v` belong to the same graph `g`, `Graph::operator=` (`:1837-1890`)
  runs with `this->rf_graph == temporary.rf_graph`: it frees the struct
  (`:1862`) and then reads it (`:1868`), a heap-use-after-free (measured
  under ASan, `p0c_review1/probe_vertex_assign_orig.log`); the
  temporary's destructor (`:353-354`) would free it again. That is the
  segfault (`experiments/core_ssot/review12/p_vertex_assign_crash.log`).
- `:2010` is the private constructor's only use.
- `Edge::operator=` / `ParameterizedEdge::operator=` (`:2125-2131`,
  `:2195-2202`) do `graph = o.graph;`. Within one graph that is `g = g`, a
  no-op. Across two graphs it makes the left graph a handle on the right
  graph; if that was the last reference to the left graph's data, the data
  is destroyed (`:1849-1860`) and every `Vertex`/`Edge` still held from it
  dangles, with no error. Measured for v1's proposed `Vertex` fix
  (`probe_vertex_assign_B.log`: g1 goes from 2 vertices to g2's 3); the
  same holds for `Edge` today (read from source).
- `Edge::operator=` and `ParameterizedEdge::operator=` also never copy
  `_edge` (`:2125-2131`, `:2195-2202`): after `e1 = e2`, `e1.weight()`
  reports e2's weight but `e1.update_weight()` writes e1's OLD C edge (read
  from source, review 2 m1).
- **The pointer design is layout-neutral (measured, review 2,
  `probe_ref_vs_ptr_layout.log`, macOS arm64 clang):** `Vertex` 16 bytes,
  graph member at offset 8; `Edge` 32; `ParameterizedEdge` 40, identical
  with a reference or a pointer (the reference slot holds the address).
  Member uses are confined to `phasiccpp.h` / `phasiccpp.cpp`; construction
  sites `phasiccpp.cpp:83, 101, 189, 193, 271, 281, 288, 292`,
  `phasiccpp.h:2215` and the bound constructors
  (`phasic_pybind.cpp:4163`, `:4622`, `:4704`); nothing relies on
  reference semantics (review 2).
- Copy assignment is reached implicitly by standard containers (`erase`,
  `insert`, `sort`, `swap`) on `std::vector<Vertex>` (the standard
  library's contract).
- A related leak, not a crash (review 1 m12): each `Graph` copy holds its
  own copies of the four lazily created context pointers (`:255-266`,
  `:1867-1878`); a context created on one copy leaks unless that copy is
  the last reference. Recorded as a new OI row (Batch 4); out of scope.

### 2.4 OI-089 and OI-127: the JIT

- **Directory: already secure.** `_secure_artifact_dir()`
  (`src/phasic/__init__.py:623-643`), a per-process `mkdtemp`. The
  predictable `/tmp` path of OI-089 is `load_cpp_builder`'s
  (`phasic_pybind.cpp:5164`), which 0d disables.
- **Live JIT callers of `_compile_wrapper_library` (`:1168`):**
  `pmf_from_cpp` (`:4687`, in-process `_lib_cache` keyed on the user file's
  stem + an 8-hex md5 of its text + `discrete`, `:4684-4685`) and
  `moments_from_graph(use_ffi=...)`'s generated wrapper (`:8260`, NO cache:
  compiles on every call to `moments_<sha256(wrapper)[:16]>`, `:8259`). The
  third call site (`:4538`) is inside `pmf_from_graph_parameterized`,
  which raises at `:4422`: dead code.
- **Same path, old code (measured, macOS,
  `p0c_review1/probe_dlopen_same_path.log`):** a library rebuilt at the same
  path inside one process loads the OLD code (glibc is documented to behave
  the same; not measured). `_compile_wrapper_library` unlinks and rebuilds
  at the same path (`:1175-1179`), so any key not embedded in the file name
  can serve stale code in-process.
- **Source rule.** `_get_package_dir()` (`:606-616`): `PHASIC_SOURCE_DIR`
  if set, else `Path(__file__).parent.parent.parent`, a real tree only
  under an editable install. On this repo's copy installs it resolves to
  `.../lib/python3.13` (measured).
- **Editable installs (guess, from scikit-build-core's documented default
  "redirect" mode; `pyproject.toml` sets no editable options):** Python
  files load from `src/phasic` while CMake-installed files (the extension,
  `include/`) stay in `site-packages/phasic`. A rule anchored on
  `phasic.__file__` would miss the installed tree; one anchored on the
  extension module's file does not (review 1 M6). Conda builds run
  `pip install .` (`meta.yaml:64`).
- **Sources compiled** (`:1197-1205`): `phasiccpp.cpp`, `scc_graph.cpp`,
  `phasic.c`, `phasic_hash.c`, `phasic_log.c`, `scc_synthetic.c`,
  `scc_compose.c`, which include each other by RELATIVE paths
  (`src/c/phasic.h` and `src/cpp/phasiccpp.h` are one-line shims to
  `../../api/...`; the C files include `../../api/c/phasic_hash.h`). The
  installed set must keep the `api/{c,cpp}` + `src/{c,cpp}` layout (~0.95 MB
  uncompressed).
- **Flags** (`:1249-1261`): C `cc -O3 -fPIC -std=c11`, C++
  `g++ -O3 -fPIC -std=c++14`. CMake builds C with the compiler default
  (GNU dialect) and C++ as gnu++17 (`CMakeLists.txt:4`, extensions on).
  Strict `-std=c11` hides `clock_gettime` on glibc: OI-127 (`phasic.c:76`;
  Linux CI run 46309140849). Under GCC, ISO dialects default to
  `-ffp-contract=off` and GNU dialects to `fast` (GCC docs, not measured);
  clang (macOS) defaults to `on` either way (guess, to be confirmed by the
  bitwise golden check, Batch 0.4).
- **Missing-files error text** (`:1207-1219`) tells users to
  `pip install -e .`, which the new rule makes wrong.
- **Why the JIT tests ran in the local 0b gate (review 1 M4).** The 0b plan
  required `PHASIC_SOURCE_DIR` set to the matching worktree for every gate
  run (core-ssot-p0b-determinism-plan.md:658). Nothing else sets it
  (`run_suite.sh`, `conftest.py`, activation scripts), and
  `scripts/gate/provenance.py` records no environment, so the gate record
  does not show it. CI never sets it.
- **Tests gated on the sources (measured, Linux CI run 47546173613):** five
  modules skip when the sources are missing: guards at
  `inference/test_jax_integration.py:30-45`,
  `test_gate_trace_ffi_equivalence.py:58-62`,
  `inference/test_moments_from_graph_vmap.py:24-31`,
  `test_weight_mode_probe_and_guards.py:43-52` and
  `inference/test_svgd_exact_moment_grad_kwarg.py:40-45` (gating
  `TestLeaf5Forwarding`, `:217`; reason "model JIT compilation requires the
  C/C++ sources on disk"). All call `_get_package_dir()` and check
  `<root>/src/cpp/phasiccpp.cpp` (some also two more files). Because the JIT
  tree mirrors the repo layout and `_get_package_dir()` becomes an alias of
  the new rule (§4.3), every guard passes WITHOUT a rewrite; removing the
  function would fail all five at collection. 36 tests change from skip to
  run on Linux: 16 + 11 + 5 + 1 + 3 (10 in `test_jax_integration.py` keep
  their own skip marks) (review 2 M3).
  Locally, with the variable set (0b gate), `test_jax_integration.py` gave 9
  failures: 4 `ValueError`s ("needs a parameterized model"), 3
  `AttributeError`s (`pdf_batch`, `dph_pmf_batch`, `moments_batch`), 2
  pybind `TypeError`s; several do not touch the JIT (review 1 m4).
- **OI-127's xfails:** `LINUX_JIT_XFAIL` (strict, `test_fd_domain_steps.py:42-45`)
  covers 11 Linux tests. They reach the JIT because
  `_fd_golden_cells._ensure_source_dir()` setdefaults `PHASIC_SOURCE_DIR`
  to the checkout (`tests/pytest/_fd_golden_cells.py:41-44`), so the golden
  cells always compile from the checkout, never from an installed tree.
  It is called five times: in `_fd_golden_cells.build` itself
  (`_fd_golden_cells.py:143`, `:147`) and inside tests in
  `test_fd_domain_steps.py` (`:203`, `:251`, `:444`) (review 3 m6).
- `pmf_from_cpp` looks up `_lib_cache` BEFORE calling
  `_compile_wrapper_library` (`:4684-4693`), whose signature (`:1168`) has
  no user-file argument; the compilers are invoked by name (`cc`, `g++`).

### 2.5 OI-019 / OI-020 and negative rewards: the discrete reward transform

- `ptd_graph_dph_reward_transform` (`src/c/phasic.c:6907`) validates only
  vertices with reward > `REWARD_EPSILON` (`:6913-6928`).
- **Measured (`p0c_plan/probe_dph_reward_transform.log`, main
  environment):** a zero-reward vertex with row sum 1.5 returns a clean pmf;
  a NEGATIVE weight on a zero-reward vertex also returns a clean pmf. Both on
  native DPH graphs (was_dph false).
- **Negative rewards segfault (measured,
  `p0c_review1/probe_wholegraph_rows_negreward.log`):** rewards [0, -1, 0]
  through the public `Graph.reward_transform_discrete` exit with -11. The
  first loop skips them (`:6913`); `calloc` gets a huge count (`:7021`),
  returns NULL, and `:7026` dereferences it. Only the FFI path rejects
  negative rewards first (`rewards_to_int_or_throw`,
  `graph_builder.cpp:786-800`). Also unchecked: the inner transform's result
  (`:6957` → `:6969`) and every `calloc` in the function.
- **The double free (read from source; confirmed by review 1).** The
  success path frees `vertices` (`:6988`, since 2020). Commit `800bd220`
  (2026-11-24) added `free(vertices)` to the error path of the second check
  (`:7007-7012`), which runs after `:6988`. OI-020's "leak on success" is
  stale. The second check reports a TRANSFORMED-graph vertex index (review
  1 m11). The "Failed to clone edge" message (`phasic.c:1344`) was not
  reproduced; Batch 0.3 finds its path or records it as unreachable.
- **The was_dph exemption (review 1 M1).** Every other whole-graph discrete
  row check skips was_dph graphs: `_validate_native_dph`
  (`phasic_pybind.cpp:336-346`, comment: they "may hold un-normalised rows
  the elimination does not depend on", bug4-discrete-rowsum-plan.md §2.3),
  `graph_builder.cpp:941-944`, `graph_builder_ffi.cpp:736`, `:812`
  (cited from review 1). Fresh `joint_prob_graph(discrete=True)` graphs
  have rows that fail the rule before `update_weights` (measured,
  `probe_wholegraph_rows_joint.log`: n=2 3 of 9 rows, max sum 3; n=3 12 of
  24, 6; n=4 48 of 78, 10), and today's transform accepts them; a
  `discretize()` result has no invalid rows
  (`probe_wholegraph_rows_discretize.log`). Validating was_dph graphs would
  refuse fresh joint graphs.
- **The starting vertex** is already checked by the existing whole-graph
  rule `ptd_dph_validate_row_sums` (`phasic.c:6898`); valid in every probe.
  Absorbing vertices pass the check (an empty row).
- **Callers (review 1 M5):** `graph_builder.cpp:955`, `:993`;
  `graph_builder_ffi.cpp:746`, `:819`, `:1020`, `:1071`; the pybind binding
  `phasic_pybind.cpp:2741`; `phasic::Graph::dph_reward_transform` and `_p`
  (`phasiccpp.h:1472-1492`). The 1-D FFI handlers validate native graphs
  whole before the transform (`graph_builder_ffi.cpp:735-738`, `:812`); the
  MULTIVARIATE handler `ComputePmfMultivariateFfiImpl` does NOT (`:1020`
  batched, `:1071` unbatched). Measured (review 2,
  `probe_mv_ffi_invalid_row.log`): a native DPH whose zero-reward vertex has
  row sum 1.5 gets a pmf `[0.3, 0.21, 0.147]` from the public
  `phasic.ffi_wrappers.compute_pmf_multivariate_ffi` (`ffi_wrappers.py:781`,
  exported `:1536`), while the 1-D `pmf_and_moments_from_graph(use_ffi=True)`
  refuses ("outgoing rate <= 1. Is '1.5'").
- A was_dph-false check also fires on a CONTINUOUS graph passed to
  `reward_transform_discrete` / `dph_reward_transform` (a misuse: rates
  above 1 fail the probability rule) (review 2 M1).
- `rewards_to_int_or_throw` (`graph_builder.cpp:796`) `static_cast<int>`s a
  double above INT_MAX: undefined behaviour (typically INT_MIN on x86,
  saturating on arm64; a guess about platforms) (review 2 m4). A NaN passes
  both of its tests (`v < 0.0` and the integrality test are false for NaN)
  and is then cast, also undefined behaviour: measured on macOS arm64, a NaN
  reward on `compute_pmf_multivariate_ffi` returns exactly the reward-0 pmf
  (`experiments/core_ssot/p0c_review3/probe_nan_reward_ffi.log`); an
  infinite reward ran 124 s to 1.55 GB and was killed (review 3 m1).
- **Plan A.** `model_refuses()` cannot change: `build_info` already returns
  refuses=True for every discrete model (`_fd_steps.py:119-131`) and
  `model_refuses` is `refuses or has_rewards` (`:134-138`). What can change
  is the MESSAGE a refusing cell gives (the transform may now refuse
  first). Master plan §4 asks 0c to check against Plan A's Batch 0 grid
  (scripts g1/g2/g3, fd-domain-steps-findings.md §3). The grid does NOT
  reach the routes where this phase changes a refusal: its 2-D cells go
  through the Python multivariate wrapper (composed, validated 1-D calls)
  and it never calls the direct transform on an invalid row (review 2 M1).
  Its `pmf_from_cpp` / `moments_from_graph` cells need the sources
  (fd-domain-steps-findings.md §9), and `run_g1.sh` / `run_g2.sh` call a
  scratch `runcap.py` outside `scripts/gate/` and overwrite committed
  `.jsonl` / `.log` files in place (review 2 m6). The scripts read and write
  their data next to themselves: `g1_refusal_grid.py:157` APPENDS to
  `HERE/g1_refusal_grid.jsonl` (`run_g1.sh` truncates only the log, so an
  in-place rerun appends to the committed rows), `g2_refusal_joint.py:143`
  appends to its jsonl in `HERE` (`run_g2.sh` deletes it first), `g3_summarise.py:5-10` reads both from `HERE`.
  So redirecting runcap's output moves only the logs, and a copy run with
  `pixi run` from under `/Users/kmt/phasic` would pick the MAIN checkout's
  environment (nearest manifest; a guess from pixi's documented lookup), so
  base and tip would test the same library (review 3 M1).
- Python: `Graph.reward_transform` dispatches on `is_discrete` to the
  binding `reward_transform_discrete` (`__init__.py:3646-3657`), which takes
  only INTEGER rewards; a float array raises a pybind `TypeError` (measured).
  Out of scope; new OI row (Batch 4).

### 2.6 OI-033: already fixed

- The scalar rate check is finite and > 0 (`phasiccpp.cpp:492-500`); the
  callback overload rejects non-finite and negative rates
  (`phasiccpp.cpp:633-639`) and an empty callback (`:679-680`); both from
  `fcd70289` (merged 2026-10-15).
- `joint_prob_graph`'s rate coefficient is checked
  (`__init__.py:11310-11320`) and pinned
  (`tests/pytest/test_event_rate_coefficient.py:77-91`: 0, -1, inf, NaN,
  bool, str, also through the deprecated alias).
- Python-level discretize messages are pinned
  (`tests/pytest/_discretize_pins.py`, `test_discrete_row_sum.py`). Missing:
  pins through the C++ API itself (CTest).

### 2.7 The serialize reader

- `serialize()` writes 16 keys (15 outside formula mode), no version:
  `states`, `vertex_indices`, `edges`, `start_edges`, `param_edges`,
  `start_param_edges`, `constant_edges`, `param_length`, `state_length`,
  `n_vertices`, `dyn_ordering`, `is_discrete`, `was_dph`, `is_aux`,
  `weight_mode`, `weight_formula_tape` (`_graph_serialize.py`, `serialize`,
  incl. `:248-253`). No key has ever been removed (review 1).
- `from_serialized` (`:257`) requires 8 keys (`:323-331`), reads the rest
  with `.get` defaults (`:643`, `:698-734`), ignores any other key.
- Readers of serialize-like dicts (review 1 m10): `from_serialized`, called
  by `graph_cache.py:347` and the retired `hierarchical_trace_cache.py`
  (phase 2 deletes it); `deserialize_scc_synth`
  (`distributed_scc.py:140-175`, its own `.get` reader of
  `serialize_scc_synth`'s SLURM work units); GraphBuilder's JSON parser
  (fed by `_apply_weight_callback`, `__init__.py:965`). `compute_repository`
  uses neither.
- **The graph cache is already loud.** A load checks `GRAPH_CACHE_FORMAT`
  (`graph_cache.py:322-326`) and turns any `from_serialized` failure into
  `GraphCacheLoadError` with "ways out" (`:341-353`, `:67-71`); nothing
  catches it (`__init__.py:1981`). That is the graph-cache-stale fix's
  design (bug5-graph-cache-plan.md); the master plan's 0c row says "cache
  MISS" (D-9).

## 3. Goal and definition of done

0c is done when, on a merge to master:

1. **G5.** The installed `phasiccpp.cpp` ends with a fingerprint line
   covering every installed header, `scc_graph.cpp` and the
   `PHASIC_B3_VALIDATORS` setting; the rest of the file is byte-identical
   to the source; a header-only change rebuilds the docs modules and the
   test fixtures on next import, an unchanged install does not (tested).
2. **OI-088.** `moments(k)` right for k >= 13 (pybind) and the C++ API
   right for k >= 21 (and k >= 13 where `long` is 32-bit) (D-1),
   bit-identical below; tests at k = 12, 13, 20, 21, 25 against closed
   forms.
3. **OI-118.** `prev = v`, cross-graph assignment of `Vertex`, `Edge` and
   `ParameterizedEdge`, `update_weight` after `Edge` assignment, and
   `std::vector<Vertex>::erase` / `sort` behave as D-2 decides: a committed
   standalone ASan build script (`scripts/asan/build_cpp_api_asan.sh`, after
   review 1's `build_vertex_assign.sh`) runs the cases, each with its own
   assertion, each in its OWN process (case chosen by argv, since ASan
   aborts at its first report), and reports PASS/FAIL per case. On the tip
   every case passes ASan-clean; on the base every case fails (positive
   control, checked PER CASE), where a failure is an ASan report OR a
   failed assertion OR an abnormal exit, whichever comes first (the
   behaviour cases, cross-graph assignment leaving the left graph unchanged
   and `update_weight` after `e1 = e2` writing e2's edge, are wrong values
   that ASan may not see, but on the base they may also trip ASan) (review
   3 m5, review 4 m3). The cppimport
   fixture runs the same cases.
4. **OI-089 (`pmf_from_cpp` part) and OI-127.** The JIT source set is
   installed in the repo layout next to the extension; one source rule
   (installed tree, `PHASIC_SOURCE_DIR` override); every live JIT caller's
   library file name embeds the full key; the JIT compiles on Linux.
   Tests: a changed source tree recompiles (`pmf_from_cpp` and
   `moments_from_graph`); both work with `PHASIC_SOURCE_DIR` deleted from
   the environment; `pmf_from_cpp` forward values bit-identical to the FD
   golden cells (macOS), the OI-127 xfails removed (Linux).
5. **Discrete reward transform.** Negative rewards rejected with a clear
   error (no segfault); invalid rows of native DPH graphs rejected before
   elimination (D-6); the double free gone; every allocation checked.
   The multivariate FFI handler validates native graphs like the 1-D
   handlers (D-6); non-finite rewards and rewards above INT_MAX refused
   on the GraphBuilder routes (the 1-D and multivariate FFI handlers,
   `graph_builder_ffi.cpp:746`, `:819`, `:1020`, `:1071`, and pybind
   `compute_pmf_and_moments`, `graph_builder.cpp:955`, `:993`), the only
   callers of `rewards_to_int_or_throw`. Plan A's grid rerun on
   base and tip with every changed cell listed under D-6, PLUS dedicated
   cells for the routes the grid does not reach (direct transform,
   multivariate FFI, continuous misuse).
6. **OI-033.** CTest pins through the C++ API; row closed.
7. **Serialize.** `from_serialized` rejects unknown keys (incl. a `version`
   key) with a clear error; the graph cache follows D-9; the SLURM work-unit
   reader's scope stated (§4.4).
8. **Gates (§8):** local suite (variable unset, base and tip) no new
   failures; Linux CI no new failures against master; `compare.py` run with
   an expected-change list built from the D-7 table and FAILING on any
   unlisted outcome change, with xfail as its own outcome class; notebooks of §9 smoke-tested
   (D-8); one Opus implementation review.
9a. **D-11 (v8).** The six FFI wrappers of §4.5 return a leading batch
   axis whenever their handler loops over a batch, so a direct call on a
   2-D theta returns one row per theta row, bitwise equal to the
   `jax.vmap` result; every affected handler refuses a result buffer whose
   size does not match before writing anything; the model-level FD
   backward refuses a 2-D theta with a clear message. The `jax.vmap` route
   is unchanged (tested).
9. **Records:** OPEN-ITEMS rows OI-019, OI-020, OI-033, OI-088, OI-118,
   OI-127 closed or updated; OI-089 narrowed to its 0d/12 parts; new rows
   (Graph context-pointer leak; integer-only discrete reward binding; the
   D-7 pre-existing failures; the remaining factorial copies for phase 4);
   master plan row 0c (and its "cache MISS" wording if D-9 (a)); findings
   file; `provenance.py` records `PHASIC_SOURCE_DIR` and the compiler path.

## 4. The change (design)

### 4.1 G5 fingerprint (build only)

A CMake step writes `${CMAKE_BINARY_DIR}/generated/phasiccpp.cpp` as the
source bytes unchanged (copied byte-exactly with `cmake -E cat` or
`file(COPY)`; the file has ~960 semicolons that CMake list handling would
mangle), a newline if the source does not end with one (it does not today),
then ONE final line
`// phasic-api-fingerprint: sha256=<hex> validators=<0|1>` (no `#line`, so
`__FILE__` and line numbers in messages are unchanged). The hash covers,
in a fixed order, `api/c/phasic.h`, `api/c/phasic_hash.h`,
`src/c/phasic_log.h`, `api/cpp/phasiccpp.h`, `api/cpp/scc_graph.h`,
`api/cpp/user_model.h`, `api/cpp/scc_graph.cpp`. `install(FILES ...)` for
`phasic/include/cpp` installs the generated file instead of
`src/cpp/phasiccpp.cpp`. Regeneration: an `add_custom_command` whose
`DEPENDS` lists the hashed files (every `install-dev` configures fresh,
§2.1). The JIT tree (§4.3) keeps raw sources.

### 4.2 Native fixes

- **OI-088 (D-1):** one `static inline double phasic_factorial(int n)`
  (sequential double product, as `GraphBuilder::factorial`) in
  `api/cpp/phasiccpp.h` (already installed, in the JIT list and in the G5
  hash; `phasic_pybind.cpp` includes it), used by `_moments` (pybind) and
  `phasic::Graph::moments`; `fac()` deleted.
- **OI-118 (D-2):** (a) `Vertex`, `Edge` and `ParameterizedEdge` hold
  `Graph *graph` instead of `Graph &graph`. Constructor PARAMETERS stay
  `Graph &` (public and bound to Python); the member stores `&graph`.
  `operator=` copies the pointer and every field, including `Edge::_edge`
  (not copied today, §2.3); no `Graph` is assigned. The private constructor `Graph(struct rf_graph*)` is deleted.
  Every member use (`graph.` → `graph->`) changes mechanically inside
  `phasiccpp.h` / `phasiccpp.cpp`; the public API (method names,
  signatures) is unchanged.
- **Discrete reward transform (D-6):** at the top of
  `ptd_graph_dph_reward_transform`: reject a negative reward (message
  naming the vertex index and state); if `!graph->was_dph`, run
  `ptd_dph_validate_row_sums` (all vertices, the starting vertex included,
  absorbing vertices pass). The multivariate FFI handler gets the same
  explicit native-graph check as the 1-D handlers, before its loop over
  features (`graph_builder_ffi.cpp` near `:1012` and `:1063`), so its error
  arises at the same point and with the same message as on the 1-D route.
  `rewards_to_int_or_throw` rejects non-finite values (NaN, +-inf; tested
  explicitly with `std::isfinite`, because NaN passes a `v > INT_MAX` test)
  and values above INT_MAX, in its existing message style. NULL checks on the inner transform's result and
  every `calloc`, each with a `ptd_err` message. The `free(vertices)` at
  `:7010` removed. The second check's message names the transformed-graph
  index as such (or maps it back via `new_graph_indices`; Batch 0.3
  decides which is possible).

### 4.3 The JIT source set and rule (D-3, D-4, D-5, D-7)

- **Install:** `phasic/include/jit/` mirrors the repo layout:
  `api/c/{phasic.h,phasic_hash.h}`,
  `api/cpp/{phasiccpp.h,scc_graph.h,scc_graph.cpp,user_model.h}`,
  `src/c/{phasic.c,phasic_hash.c,phasic_log.c,phasic_log.h,phasic.h,scc_synthetic.c,scc_compose.c}`,
  `src/cpp/{phasiccpp.cpp,phasiccpp.h}` (raw copies). `include/c` and
  `include/cpp` stay as they are (D20 depends on them).
- **Rule:** `_jit_source_root()` returns `PHASIC_SOURCE_DIR` if set
  (developer override, logged once at INFO), else
  `Path(phasic.phasic_pybind.__file__).parent / "include" / "jit"` (the
  extension's directory: right for wheel, conda and editable installs).
  Both branches return a `pathlib.Path` (`test_gate_trace_ffi_equivalence.py:59-60`
  does `_pkg / "src"`). `_get_package_dir()` becomes a thin alias of
  `_jit_source_root()`, so the five test guards and any external caller keep
  working: the mirrored layout makes each guard's existing file check pass
  unchanged; only their reason strings are updated (Batch 2) (review 3 m2).
  Missing files raise a `RuntimeError`
  naming the resolved root and `PHASIC_SOURCE_DIR`, without the
  `pip install -e .` advice.
- **Key (D-4):** one helper `_jit_key(wrapper_code, user_file, sources,
  flags)`, called by `pmf_from_cpp` (before its `_lib_cache` lookup) and by
  `_compile_wrapper_library` (which gains an optional `user_file`
  argument): sha256
  over the wrapper code (which embeds the user file's absolute path), the
  user file's bytes when there is one, the bytes of every file in the
  DEFINED source and header list (not a directory walk), the exact compile
  and link argument lists, and the resolved compiler paths
  (`shutil.which('cc')`, `shutil.which('g++')`) and their `--version`
  output (read once per process). The compile and link commands invoke
  those ABSOLUTE paths, not the names. `shutil.which` returning None, or a
  failing `--version`, raises a `RuntimeError` naming the compiler (not a
  `TypeError`). The include list drops `-I{root}/include`
  (`__init__.py:1229`), which points nowhere under the new root (review 3
  m6). The library file name embeds the key, so
  no two different builds share a path in a process. **Naming and
  concurrency (v7, review 6 M1, m1):** the name is
  `<lib_name>_<stem>_<key>.so` with the stem sanitised to `[A-Za-z0-9_]` and
  truncated to 32 characters (the full key keeps names unique; a 200-byte
  stem exceeded the 255-byte filename limit in the prototype). The link
  writes to a UNIQUE temporary in the same directory
  (`<lib_path>.<pid>.<thread id>.<random hex>.tmp`), then `os.replace`s it
  onto the final name (atomic; concurrent builders of one key write
  identical bytes, the last wins); the temporary is removed in a `finally`.
  If the link fails but the final name exists (a concurrent builder
  finished), the existing library is used. The artifact directory is shared
  with forked processes and threads by design (`_secure_artifact_dir`), and
  the prototype's fixed `<lib_path>.tmp` failed 4 of 4 forked builders
  (measured, `experiments/core_ssot/p0c_review6/probe_jit_fork_race_tip.log`;
  the base passed 4 of 4). `pmf_from_cpp`'s
  `_lib_cache` keys on the same digest; `discrete` drops out of the key (one
  library holds both functions). Files the user's model `#include`s are not
  covered: documented in `pmf_from_cpp`'s docstring.
- **Flags (D-5):** C compiled with the compiler's default dialect (no
  `-std`, as CMake); C++ unchanged (`-std=c++14`), because the user's model
  shares the wrapper's translation unit and C++17 removes features older
  user code may use (review 2 m3).
- **Tests and the golden cells (D-7):** the five skip guards keep working
  through the alias (their reason strings updated to the new rule);
  `_fd_golden_cells._ensure_source_dir()` removed together with all five
  calls (`_fd_golden_cells.py:143`, `:147`; `test_fd_domain_steps.py:203`,
  `:251`, `:444`), so the golden cells compile from the INSTALLED tree and
  their bitwise check shows the installed tree compiles to the same numbers
  on those cells (it does not prove the files equal; 0.4 (iii) adds a byte
  comparison of the installed tree with the checkout) (review 3 m8); the
  OI-127 xfail markers removed.

### 4.4 Serialize reader (D-9)

`from_serialized` keeps a module constant `_KNOWN_SERIALIZE_KEYS` (the 16
of §2.7 plus any key Batch 0.6 finds a producer writing) and raises
`ValueError` naming the unknown keys, with a sentence that the dict may
come from a newer phasic. A `version` key is unknown today and so rejected
(phase 5 introduces it). The nested `weight_formula_tape` dict is not
checked key by key (it is validated by its own loader). Scope:
`from_serialized` only; `deserialize_scc_synth` (the SLURM work-unit
reader) and GraphBuilder's JSON parser are out of scope (in-process or
same-version exchange; phase 5 owns the schema). The graph cache wraps the
`ValueError` as today (`GraphCacheLoadError`) under D-9 (a).

### 4.5 Explicit 2-D theta in the FFI wrappers (D-11, v8)

Facts (`experiments/core_ssot/p0c_ffi_batch/FINDINGS.md`, read from source
on master `d13ec650` and measured): `compute_pmf_ffi`,
`compute_moments_ffi`, `compute_pmf_and_moments_ffi`,
`compute_pmf_multivariate_ffi`, `backward_probabilities_ffi` and
`sample_path_conditioned_ffi` (`src/phasic/ffi_wrappers.py` :523-600,
:664-667, :754-767, :914-922, :1147, :1099-1106) declare an output with no
batch axis, while their handlers (`graph_builder_ffi.cpp` :332, :484,
:592, :862, :1339, :1439) loop over a batch whenever an operand carries
one and write one row per batch element. Under `jax.vmap` the wrapper
sees per-example (1-D) operands and JAX adds the batch axis, so that route
is correct. A direct 2-D call writes past the buffer: one returned row,
sometimes a segfault, on the public `pmf_from_graph` model too. No phasic
path or test reaches it (suite spy: 0 of 20,548 calls).

The change:

- **Wrappers.** Each of the six declares a leading batch axis exactly when
  its handler will loop, by the handler's own rule, read from its dims
  code: theta 2-D (all six); pmf and pmf-and-moments: times 2-D;
  multivariate: times or rewards 3-D; backward: targets 2-D; sample-path:
  targets or seed 2-D. Batch size = the largest leading dimension among
  those operands (mismatches stay the handler's existing InvalidArgument).
  Every output of a wrapper gets the axis (pmf-and-moments: both). This is
  the precedent of `compute_sojourn_times_ffi` (:1036-1046) and the
  daisy-chain wrappers (:1459, :1515). A leading dimension of 1 declares
  `(1, ...)`, the handler's unbatched branch writes one row: same size.
  1-D operands (every call under `jax.vmap`, the spy's BatchTracer lines)
  declare exactly what they declare today.
- **Handlers (safety net).** Each of the six handlers compares the result
  buffer's element count with batch size x per-row size (unbatched: the
  per-row size) BEFORE any write, and on a mismatch returns
  `InvalidArgument` naming both counts. `BackwardProbabilitiesFfiImpl`
  stops taking the batch size from the result dims (:1378): batch comes
  from theta and targets, and the result is checked against it.
- **Model-level FD backward.** The backward of the parameterized
  `pmf_from_graph` model (`__init__.py:4273`, `n_params = theta.shape[0]`)
  and every other model-level backward that reaches these wrappers (the
  `pmf_and_moments_from_graph(use_ffi=True)` route, `__init__.py:9095`;
  Batch 1 lists the exact sites by grep before editing) refuse a theta
  that is not 1-D with `ValueError` ("... is 1-D per call; for a batch of
  parameter vectors use jax.vmap"). Today such a call fails on a
  confusing shape error or a length check, after a corrupt forward.
- Out of scope: a vectorised FD backward for direct 2-D calls; the
  import-order side finding (Batch 4 OI row, already listed).

Batch 1 implementation notes (where the build refined the text above):

- **Guard rule: "smaller than", not "does not match".** The handlers
  refuse a result buffer SMALLER than batch x per-row size (the overflow
  condition). An exact-size check would also fire on the unused 2-D-rewards
  branch of `compute_pmf_and_moments_ffi` (declares
  `(n_times, n_features)`, the handler writes `n_times`), which today fails
  later with its own error; the guard must not pre-empt it. One helper,
  `ptd_ffi_check_result_size` (`graph_builder_ffi.cpp`).
- **Multivariate:** the wrapper validates times and rewards as 2-D, so in a
  direct call only theta carries a batch; a 3-D times stays a `ValueError`
  (tested), not a batch.
- **pmf-and-moments with 2-D rewards AND a batched theta or times:**
  `ValueError` in the wrapper (the two meanings of a 2-D rewards operand
  conflict; that combination overran the buffer before).
- **The pmf-and-moments backward** (`model_bwd`) is shared by the FFI and
  the pybind routes, so its refusal covers both; under `jax.vmap` the
  backward sees a 1-D theta, so only a direct 2-D call is affected (it
  failed before on a JAX shape mismatch: gradient `(B,)` for theta
  `(B, P)`). Both refusals test `ndim > 1`, so a scalar theta fails as
  before.
- **Backward probabilities:** batch from theta and targets; a batched
  result with unbatched operands keeps the old broadcast (no known caller).
- Tests: `tests/pytest/test_ffi_explicit_batch.py` (44 tests). Positive
  control on the base (`experiments/core_ssot/p0c_batch1/d11_positive_control_base.log`):
  the file's process segfaults, 2 of 2 runs.

## 5. Decisions for the user

Each with options; the recommendation first. **Decided 2026-12-06: option
(a) for every decision, D-1 .. D-10 (user sign-off). D-11 added in v8,
decided 2026-12-06 (placement: Batch 1; behaviour: option (a)).**

- **D-1 Factorial fix scope (OI-088).** (a) Fix both factorials (pybind
  wrong from k = 13; C++ API wrong from k = 21, from k = 13 on Windows)
  with one shared double-product helper (recommended). (b) Fix only the
  pybind one; new OI row for the C++ API. Listed change: `moments(k)`
  values for k >= 13 (pybind) [and k >= 21 C++], wrong today; k <= 12
  (pybind) and k <= 20 (C++) bit-identical (measured exactness).
- **D-2 `Vertex` / `Edge` assignment (OI-118).** (a) Make the `graph`
  member of `Vertex`, `Edge` and `ParameterizedEdge` a pointer, so
  assignment rebinds the handle and never assigns a graph, and copy
  `Edge::_edge` (recommended: fixes the crash, Edge's existing cross-graph
  overwrite and its stale `_edge`; nothing is overwritten; public signatures
  and layout unchanged, measured). Listed behaviour fixes: `Edge`
  assignment no longer overwrites the left edge's graph, and
  `update_weight` after `e1 = e2` updates e2's edge. (b) `graph = o.graph;` (v1's fix): the crash
  is fixed, but `a = b` across two graphs silently turns `a`'s graph into
  `b`'s (and may destroy the old one under other live handles); listed as
  a behaviour change, Edge unchanged. (c) Assign only within one graph:
  raise `std::invalid_argument` when the graphs differ (also for Edge).
  The private aliasing constructor is deleted under every option.
- **D-3 Where the JIT sources live.** (a) A mirrored tree
  `phasic/include/jit/` in the repo layout, located through the extension
  module's directory (recommended). (b) Flatten into `include/c` /
  `include/cpp` and rewrite the relative includes in the C files and shims.
- **D-4 Library cache.** (a) Per-process compile as today; the full key in
  every library file name (recommended: no new on-disk artifact or trust
  question). (b) A persistent per-user cache keyed on the same digest
  (faster repeat processes; a new directory-ownership and planting
  surface).
- **D-5 The Linux JIT compile (OI-127).** (a) C in the compiler's default
  dialect, as CMake builds it; C++ stays `-std=c++14` (recommended: fixes
  OI-127 and aligns the C build with the extension, with no new refusal of
  user C++ code). On GCC the C change also moves floating-point contraction
  from ISO `off` to GNU `fast` (GCC docs), but there is no Linux baseline
  (the JIT never compiled there) and D15 (phase 1) sets contraction
  explicitly. (b) `-D_GNU_SOURCE` on the JIT C command only (keeps
  `-std=c11`). (c) As (a) plus C++ `-std=gnu++17` like CMake: user models
  must then compile as C++17 (removes `register`, `auto_ptr`,
  `random_shuffle`, ...), a new `pmf_from_cpp` refusal against R7, listed.
  (d) `#define _POSIX_C_SOURCE 199309L` in `phasic.c` (changes every
  build; probably hides `strdup`, a guess).
- **D-6 Discrete reward transform refusals (OI-019, negative rewards).**
  (a) Reject negative rewards (and GraphBuilder rewards, FFI and pybind
  `compute_pmf_and_moments`, that are non-finite or above INT_MAX)
  everywhere;
  validate every row of NATIVE DPH graphs (was_dph graphs exempt, as every
  other discrete row check), in the transform and, explicitly, in the
  multivariate FFI handler (recommended). Listed changes: native DPH graphs
  with an invalid row (incl. a zero-reward row or a negative weight) now
  raise on the direct pybind / C++ API transform AND on
  `compute_pmf_multivariate_ffi` (both return a pmf today, measured); a
  continuous graph passed to `reward_transform_discrete` with a rate above 1
  on a ZERO-reward vertex now raises (a rate above 1 on a rewarded vertex
  was already refused on the base; v7 narrowing, review 6 m4); negative rewards raise instead of segfaulting; a NaN reward
  on the GraphBuilder routes (FFI and pybind `compute_pmf_and_moments`,
  §3 item 5) now raises (today it returns the reward-0 pmf on macOS
  arm64, measured on the multivariate FFI, 1-D FFI and pybind routes, and
  is undefined behaviour elsewhere); +inf and > INT_MAX rewards on those
  routes raise instead of exhausting memory (+inf: killed at 1.55 GB after
  124 s, measured) or casting with undefined behaviour; Plan A grid
  cells whose message changes are listed after Batch 0.3. (b) As (a) but validate was_dph graphs too:
  additionally refuses fresh `joint_prob_graph(discrete=True)` graphs before
  `update_weights` (measured invalid rows). (c) Only the negative-reward
  check and the double free; OI-019 stays open.
- **D-7 Tests whose outcome changes (the JIT source rule).** With the alias
  and gates run without `PHASIC_SOURCE_DIR`, 36 tests move from skip to
  run on Linux and locally (five modules), the 11 OI-127 xfails become passes on
  Linux, and the golden cells compile from the installed tree. (a) Each
  newly running test is classified in Batch 0: passes, or fails for a
  pre-existing reason, which gets an OI row and a strict xfail naming it in
  the same commit; `_ensure_source_dir` is removed (recommended). (b) Keep
  `_ensure_source_dir` (golden cells keep compiling from the checkout; the
  installed tree is exercised only by the new tests). (c) Fix the stale
  tests in 0c (scope growth).
- **D-8 Notebook check.** (a) nbsmoke of the §9 notebooks with discrete
  reward transforms or cppimport modules, base vs tip (recommended).
  (b) All notebooks. (c) None.
- **D-9 Unknown serialize keys.** (a) `from_serialized` raises
  `ValueError`; the graph cache keeps its loud `GraphCacheLoadError` with
  ways out; the master plan's 0c row is amended to match (recommended: the
  graph-cache-stale fix's design and the no-silent-fallbacks rule). (b) As
  the master plan says: unknown keys in a cache entry are a miss (warning,
  recompute, overwrite); a clear error elsewhere.
- **D-10 OI-033 closure.** (a) CTest pins through the C++ API
  (`discretize(NaN)`, `discretize(0.0)`, `discretize(-1.0)`,
  `discretize(2.0)` accepted, a callback returning NaN, a negative rate, an
  empty callback), then close (recommended; the Python pins exist). (b)
  Close by reference to the existing Python pins.

- **D-11 Explicit 2-D theta into six FFI wrappers (v8; review 6 m6).**
  Placement decided: Batch 1 of 0c (alternatives were a separate fix
  branch merged first, or an OI row only). Behaviour: (a) wrappers declare
  the batch, handlers guard the result size, model-level FD backward
  refuses 2-D theta (recommended, DECIDED). (b) Wrappers refuse a 2-D
  theta ("use jax.vmap") plus the guard. (c) Handler guard only. Listed
  change: a direct call with a 2-D theta returns `(batch, ...)` instead of
  one row (or a crash); no existing test changes outcome (suite spy: no
  test makes such a call), so the Batch 1 expect-change file stays empty.

## 6. Pushing and GitHub actions

Per the project rule (2026-12-05): the assistant pushes
`derisk/p0c-core-fixes` and `refactor/p0c-core-fixes` and dispatches CI
(`gh workflow run native-tests.yml --ref <branch> -f mode=suite`, or
`derisk` / `rerun`), then reads the run. It never pushes master/main and
takes no destructive GitHub action; the user deletes remote branches. The
merge into master is `--no-ff`, on the user's word.

## 7. Batches

### Worktrees and environments (all batches)

- Batch 0: `/Users/kmt/phasic/.claude/worktrees/p0c-derisk`, branch
  `derisk/p0c-core-fixes` from the plan branch, own pixi environment.
  Never merged.
- Batches 1-4: `/Users/kmt/phasic/.claude/worktrees/p0c-core-fixes`,
  branch `refactor/p0c-core-fixes` from the plan branch, own environment.
- Base for A/B: `/Users/kmt/phasic/.claude/worktrees/p0c-base` (detached
  at `d13ec650`, own environment), for the local base gate, Plan A's grid,
  nbsmoke and bitwise comparisons; removed at the end of the phase.
- Every gate result directory: `/Users/kmt/phasic/.gate_p0c_*`. Every local
  gate with `PHASIC_SOURCE_DIR` unset; the one exception is Plan A's grid
  on a tree without the installed JIT tree (0.3 (ii)).

### Batch 0: de-risk (`p0c-derisk`, never merged)

- **0.0 Gate tools first** (derisk branch, then carried into Batch 1, as
  in 0b): `provenance.py` records `PHASIC_SOURCE_DIR` and the resolved
  compiler paths; `compare.py` gains (i) xfail as its own outcome class
  (from the junit `skipped type="pytest.xfail"`), only when a new option is
  given so existing comparisons are unchanged, and (ii)
  `--expect-change FILE`, which turns the xfail class on. FILE has
  tab-separated lines `ID<TAB>FROM<TAB>TO`, where ID is compare.py's junit
  `classname::name` form (66 Linux ids contain spaces, so whitespace
  splitting is wrong). Any outcome change not listed, including skip→fail
  and skip→xfail, FAILS the gate, and any listed change that does not
  happen fails too. `--expect-change` and the existing `--allow-change`
  (`compare.py:37`, `:85-91`) are mutually exclusive (the tool refuses
  both). Expected changes differ by platform (the 11 OI-127 xfail→passed
  happen only on Linux), so there are two files,
  `expect_change_local.tsv` and `expect_change_linux.tsv`, kept with the
  findings (review 3 m3, m4). A self-test in
  `scripts/gate/selftest_tools.py` covers both, including an id with a
  space and the refusal of both options together.
- **0.1 Baselines.** Master CI run 47556603186 is green (checked
  2026-12-05). Local base gate on `p0c-base` with `PHASIC_SOURCE_DIR` unset
  (`.gate_p0c_base`).
- **0.2 OI-118 (D-2).** Write `scripts/asan/build_cpp_api_asan.sh` (a
  standalone ASan + UBSan build of the C++ API test cases from a given
  source tree). Prototype D-2 (a); cases: `prev = v`, cross-graph
  `Vertex`/`Edge`/`ParameterizedEdge` assignment (left graph unchanged),
  `update_weight` after `e1 = e2`, `std::vector<Vertex>::erase` and `sort`.
  Each case carries its own assertion and runs in its own process (argv
  selects it); the script reports per case; every case FAILS on the base
  tree (an ASan report, a failed assertion or an abnormal exit; checked
  per case) and passes on the prototype. The `sort` case uses unsorted
  input and the `erase` case removes a middle element: a sorted vector or
  erasing the last element does no copy-assignment and would pass on the
  base (review 5 note; measured base failures:
  `experiments/core_ssot/p0c_review5/build_ubsan_clean.log`); the
  cppimport fixture runs the same cases; existing cppimport tests and the
  docs modules (read-only copies, `*.so` and `.rendered.*` deleted first)
  build and run.
- **0.3 Discrete reward transform.** (i) Reproduce the double free (a
  case reaching `:7007`) and "Failed to clone edge" under ASan, or record
  them as unreachable with the reason. (ii) Prototype D-6 (a); run Plan A's
  Batch 0 grid (g1/g2/g3) on base and prototype. Procedure (review 3 M1):
  copy `experiments/fd_domain_steps/batch0/` into each of
  `/Users/kmt/phasic/.gate_p0c_grid_{base,tip}` (the copies' jsonl files
  deleted first, so g1's append starts empty; the committed files are
  never touched) and run the COPIED g1, g2, g3 there: the per-(kind, mode)
  loops of `run_g1.sh` / `run_g2.sh` reproduced in a committed driver,
  `scripts/gate/plan_a_grid.py` (arguments: worktree, output directory,
  `PHASIC_SOURCE_DIR` value or none), one process per cell under `scripts/gate/runcap.py`, with the worktree's
  interpreter by absolute path (`<worktree>/.pixi/envs/default/bin/python`;
  never `pixi run`, which would pick the main checkout's environment). Each output directory records
  `phasic.__file__` and the `provenance.py` hash, and the comparison is
  refused unless they name the base and the prototype worktrees and the
  `PHASIC_SOURCE_DIR` value each run used. The driver writes the exact
  value it puts in the cells' environment into the output directory and
  runs `provenance.py` with that same environment (not its own), and
  `pixi run install-dev` is run on the tested tree immediately before
  the grid, since with the variable set the JIT compiles the working copy
  while Python and the extension come from the install (review 5 m2). Source rule for grid runs
  (review 4 M1): a tree WITHOUT the installed JIT tree (§4.3) gets
  `PHASIC_SOURCE_DIR` set to that same worktree, because otherwise its
  JIT cells (`pmf_from_cpp` cont/dph, `moments_from_graph` cont/linear;
  `build: ok` on master) refuse for want of sources and show as spurious
  changes (measured: `experiments/core_ssot/p0c_review4/probe_jit_root_unset.log`);
  this covers the base, this prototype (0.4 comes later) and the Batch 1
  tip, each a recorded exception to the unset rule. Only a tree with the
  JIT tree in (Batch 2 on) runs the grid unset. List every changed cell.
  Plus dedicated cells the grid does not reach: an invalid native row and
  a negative reward through the direct transform (pybind and C++ API;
  it takes integers only, so NaN and > INT_MAX cannot be expressed there);
  invalid native row and negative / NaN / > INT_MAX reward through
  `compute_pmf_multivariate_ffi`, the 1-D FFI handlers and pybind
  `compute_pmf_and_moments` (review 4 m1); +inf has no base cell (it
  exhausts memory on the base) and is tested on the tip only (review 5
  m1); and a continuous graph passed
  to `reward_transform_discrete`. (iii) Run the prototype over every discrete model the suite
  builds plus fresh `joint_prob_graph(discrete=True)` and `discretize()`
  results, and over the one existing suite case of the continuous-misuse
  class, `tests/cpp/testcpp.cpp:194-225` (a normalised CONTINUOUS graph
  passed to `dph_reward_transform`; expected to pass within
  `PTD_DPH_ROW_SUM_TOL`, defined at `phasic.c:6816`, tested at `:6880`) (review 3 m7): count new refusals; any refusal of a model the suite treats as
  valid goes to the user. (iv) Measure the added check's cost at ~60k
  vertices (report if > 5% of the transform).
- **0.4 JIT.** Prototype §4.3. (i) Local, variable unset: the 36 tests in
  the five guarded modules classified (pass / pre-existing failure with
  reason); `expect_change_local.tsv` written from it. (ii) Linux: dispatch
  on the derisk branch; the same classification, the 11 OI-127 tests pass,
  the D-5 flags compile; `expect_change_linux.tsv` written from it.
  (iii) `pmf_from_cpp` golden cells bitwise on macOS from the installed
  tree, plus a byte comparison of every file of the installed
  `phasic/include/jit/` with the checkout's copy. (iv) `moments_from_graph` and `pmf_from_cpp`
  recompile after a changed copy of the tree (via `PHASIC_SOURCE_DIR` to a
  temp copy). (v) Editable install in a scratch clone
  (`pip install -e .` if scikit-build-core supports it in this env): the
  extension-anchored rule finds the tree.
- **0.5 G5.** Prototype §4.1; show (i) after `install-dev` with a changed
  comment in `phasiccpp.h`, importing `cpp_state_spaces` (read-only copy)
  and both test fixtures rebuilds them; (ii) a second import does not;
  (iii) the generated file equals the source byte-for-byte, followed by one
  added newline (the source has none) and the fingerprint line.
- **0.6 Serialize producers.** `serialize()` on every graph kind (linear,
  log, formula, callback; continuous, native DPH, was_dph, joint, epoch;
  with and without rewards) and the keys in existing graph-cache entries
  under `~/.phasic_cache` (read-only listing): the known set is their
  union.
- **0.7 Factorial.** k = 1..25 on Exp(1) and Erlang(3) through `moments`
  and the C++ API (CTest): bitwise unchanged for k <= 12 (pybind) and
  k <= 20 (C++); within 1e-12 relative of the closed form above.
- **0.8 Findings.** `plans-and-findings/core-ssot-p0c-findings.md`: each
  item's result; the D-7 table (test, platform, before/after, reason,
  proposed OI); Plan A grid changes; refusal counts; producer key sets;
  Batches 1-4 re-evaluated.
- **0.9 To the user before Batch 1:** the D-7 table, Plan A grid changes,
  any new refusal of 0.3 (iii), any producer key outside §2.7, anything that
  contradicts §2.

### Batch 1: native fixes and gate tooling (`refactor/p0c-core-fixes`)

The 0.0 gate-tool changes (`provenance.py`, `compare.py` and its
self-test), `scripts/asan/build_cpp_api_asan.sh` and the grid driver
`scripts/gate/plan_a_grid.py` (0.3 (ii)) (review 4 m2); G5 fingerprint (§4.1)
first; then OI-088, OI-118,
the discrete reward transform (§4.2) with tests: pytest (moments closed
forms at k = 12, 13, 20, 21, 25; negative reward and invalid native row
on the direct transform; negative, NaN, +-inf and > INT_MAX reward and
invalid native row on `compute_pmf_multivariate_ffi`, a 1-D FFI handler
and pybind `compute_pmf_and_moments`,
continuous misuse, fresh joint graph accepted, was_dph accepted, messages),
cppimport fixture (D-2 cases), CTest (C++ moments, D-2 cases, D-10 pins)
plus the ASan script with its per-case base-must-fail check, the G5 rebuild test.

v7 requirements for these tests (review 6):
- **G5 rebuild test (m3; user decision: build it, definition of done 3.1
  unchanged).** A real pytest, no `install-dev`: copy the installed
  `include/{c,cpp}` to `tmp_path`; build a minimal cppimport module whose
  source is the copied `phasiccpp.cpp`; edit a header in the copy and
  regenerate the copy's `phasiccpp.cpp` with
  `cmake -P cmake/phasic_api_fingerprint.cmake` (the build's own script);
  assert the next import rebuilds and the one after does not. Plus the
  static check of findings 0.8 (installed file = source + newline +
  fingerprint line whose hash matches the installed headers).
- **Shapes that fail on the base (m4).** Continuous misuse: every row with
  rate above 1 on a ZERO-reward vertex (a rewarded one is refused on the
  base already). Fresh joint graph accepted: zero rewards on its invalid
  rows (n=2: 3 of 9 rows, n=3: 12 of 24), with a positive control showing
  the test fails if the was_dph exemption is removed.
- **-inf (m5):** expect the non-finite message ("finite non-negative ...
  got -inf"); the prototype tests `isfinite` before `v < 0`
  (`graph_builder.cpp:794-799`).
- **FFI refusal tests (m6):** call the FFI wrappers unbatched or under
  `jax.vmap`, never with an explicit 2-D theta (that form writes past the
  output buffer on the base, `experiments/core_ssot/p0c_ffi_batch/`; see
  §12 round 6). D-11 fixes the form on the tip; the refusal tests still
  avoid it so that they say nothing about D-11.
- **Huge valid rewards (N6):** do not test them (one auxiliary vertex per
  unit; values just below INT_MAX still exhaust memory).
- **D-11 (v8), §4.5.** Tests, in a new file
  (`tests/pytest/test_ffi_explicit_batch.py`): for each of the six
  wrappers, continuous and discrete where the wrapper takes `discrete`,
  B in {1, 2, 64}: a direct 2-D call returns `(B, ...)` bitwise equal to
  `jax.vmap` of the 1-D call, and to stacking B unbatched calls (if this
  last comparison is not bitwise, report it and stop; do not loosen it);
  the same under `jax.jit`; batch carried by a non-theta operand (pmf and
  pmf-and-moments times 2-D, backward targets 2-D, sample-path seed 2-D;
  multivariate times 3-D stays refused, see the §4.5 notes); public routes: the parameterized `pmf_from_graph` model and
  `pmf_and_moments_from_graph(use_ffi=True)` on a 2-D theta equal their
  `jax.vmap`; `jax.grad` through a direct 2-D call raises the `ValueError`
  of §4.5; the handler guard: a hand-made `jax.ffi.ffi_call` with an
  unbatched result and a 2-D theta raises (XlaRuntimeError,
  InvalidArgument) instead of writing. Positive control, outside the
  suite under runcap: the guard test's call on the base crashes or
  returns one row (as `probe_explicit_batch.py` shows); the new tests
  fail on the base. Never call a D-11 wrapper with a 2-D theta in a test
  that runs on the base inside the suite (it can segfault the process).
- **Gate file (N7):** Batch 1 compares with an empty, comment-only
  `--expect-change` file (exact-match rule, no listed change expected
  beyond the new test files).

### Batch 2: the JIT

§4.3: install tree, rule, key, flags; the five guards' reason strings;
`_ensure_source_dir` and all five calls removed (`_fd_golden_cells.py:143`,
`:147`; `test_fd_domain_steps.py:203`, `:251`, `:444`), the OI-127 xfails
removed (D-7); every
newly running test resolved per the D-7 table (OI row + strict xfail, or
passes); new tests: changed tree recompiles (`pmf_from_cpp`,
`moments_from_graph`), works with `PHASIC_SOURCE_DIR` deleted
(`monkeypatch.delenv`), one library for both `discrete` variants,
`_jit_source_root()` returns a `Path` in both branches, a missing compiler
(`shutil.which` monkeypatched to None) raises the clear `RuntimeError`.
Plan A's grid rerun on the Batch 2 tip with `PHASIC_SOURCE_DIR` unset
(0.3 (ii) driver): every cell's outcome and message equal the Batch 1
tip's run (source variable set); any difference is listed and goes to the
user (review 4 M1).

v7 additions (review 6):
- **Concurrency test (M1):** N >= 3 forked children and a threaded variant
  compile one key at once; all succeed and load the same library; no
  temporary is left behind. Runs on macOS and Linux CI.
- **Long stem (m1):** a model file with a 200-character stem compiles.
- **Process-wide state (m2):** the missing-compiler test resets
  `phasic._JIT_COMPILERS` to None (monkeypatch) or runs in a subprocess;
  the `PHASIC_SOURCE_DIR`-deleted test also asserts that
  `_jit_source_root()` equals
  `Path(phasic.phasic_pybind.__file__).parent / "include" / "jit"`.
- **Docstring (N8):** `tests/pytest/test_omp_exception_safety.py:207` ("Needs
  PHASIC_SOURCE_DIR") updated to the new rule.

### Batch 3: serialize reader

§4.4 with tests (unknown key, `version` key, every Batch 0.6 producer's dict
accepted); the graph-cache behaviour of D-9 with its test. The graph-cache
key includes the build id (`callback_hash.py:806-810`), so a rebuild never
loads an old entry; the D-9 test must PLANT an entry with an unknown key
under the current digest (review 6 N1).

### Batch 4: records, notebooks, review, final CI, merge

OPEN-ITEMS rows (§3 item 9, plus from Batch 0 and review 6: OI-146 (the
9 stale tests); OI-119 extended with the direct `Graph.reward_transform`
reproduction and the was_dph negative-weight stale error (review 6 N5);
OI-020's text corrected; the raw `ffi_wrappers` functions failing with
"Failed to decode all FFI handler operands" when jax is imported before
phasic and no model has been built yet (observed during the review 6
investigation, `experiments/core_ssot/p0c_ffi_batch/import_order_raw_base.log`; `import_order_base.log`
shows the public route is fine); a row for the explicit 2-D theta FFI
overflow, recorded as found by review 6 and fixed in 0c by D-11
(`experiments/core_ssot/p0c_ffi_batch/FINDINGS.md`)); master plan row 0c; CLAUDE.md: one paragraph
on the JIT source rule; findings; D-8 nbsmoke; one Opus implementation
review (not alongside a test run); final local gate and CI on the tip; then
to the user for the merge. The D-8 nbsmoke copies have `*.so` and
`.rendered.*` deleted (or `cppimport.settings["force_rebuild"]` set), so the
cppimport notebook compiles against the environment under test (§2.1).

## 8. Gate plan

| After | Local (variable unset) | Linux CI | Other |
|---|---|---|---|
| Batch 0 | base gate; targeted probes; ASan | one dispatch on the derisk branch (0.4) | findings to the user |
| Batch 1 | full gate vs `.gate_p0c_base` | `suite` dispatch, per-test compare vs master | CTest; Plan A grid on tip (source variable set to the tip, 0.3 (ii)) |
| Batch 2 | full gate vs base, `compare.py --expect-change expect_change_local.tsv` | `suite` dispatch, `--expect-change expect_change_linux.tsv` | the gate itself fails on any unlisted change (0.0); Plan A grid unset, equal to Batch 1's |
| Batch 3 | targeted (serialize, graph cache) | — | — |
| Batch 4 | full gate on the reviewed tip | `suite` dispatch on the final tip | nbsmoke (D-8); review |

Comparisons use `scripts/gate/compare.py` with `--new-file` for new test
files and, from Batch 1 on, the xfail outcome class and `--expect-change`
(0.0). "No new failures" is the rule; every outcome change must be in the
expected-change list (the D-7 table and the listed changes of D-1, D-6),
and the tool enforces it. Bitwise: FD golden cells
(including `pmf_from_cpp`), `moments` k <= 12, and the D-11 vmap route
(declared shapes unchanged for 1-D operands; the D-11 tests compare
direct and vmap results bitwise). No benchmark gate (no hot path changes;
0.3 (iv) measures the added check; the D-11 guard is one size comparison
per call).

## 9. Affected notebooks (generated; never edited)

From `experiments/core_ssot/p0c_plan/nbscan_p0c.log` (scan of the main
checkout's `docs/pages`, patterns `scripts/nbscan_patterns/core_ssot_p0c.py`):

- **C1 `moments()` (OI-088):** 9 cells in 4 notebooks; every call uses
  k <= 10 (parsed), so unaffected.
- **C2 reward transforms (OI-019):** 31 cells in 11 notebooks, among them
  `tutorial/discrete.ipynb` [13, 29, 37, 45, 50], `tutorial/properties.ipynb`,
  `parametrization.ipynb`, `state-lumping.ipynb`, `svgd-multi-feature.ipynb`,
  `time-inhomogeneous.ipynb`, `vignettes/uranium_decay.ipynb`, and R
  benchmarks (the scan cannot tell discrete from continuous). A cell
  changes only if its graph is a native DPH with an invalid row, or it
  passes a negative reward.
- **C3 `pmf_from_cpp` / `load_cpp_builder`:** none.
- **C4 cppimport:** `tutorial/state-space.ipynb` [49, 51, 56, 57]: modules
  rebuild once after install (G5) and compile the D-2 change.
- **C5 discretize / `joint_prob_graph` (pins only):** 46 cells in 15
  notebooks; no behaviour change expected.
- **C6 serialize / graph cache:** none.

## 10. Risks

- **The D-2 change breaks a C++ user's code.** The members are private and
  every public signature stays; code that relied on `Edge` assignment
  overwriting a graph changes behaviour (listed under D-2). Mitigation:
  0.2 builds every cppimport module and fixture in the repo.
- **Newly running tests hide more than they show.** Mitigation: D-7 (a),
  the Batch 0 table, the tool-enforced expected-change gate (0.0).
- **An unlisted refusal on a route no grid reaches.** Mitigation: the
  dedicated cells of 0.3 (ii) for every caller of the transform (§2.5).
- **Native-only validation refuses a model the suite treats as valid.**
  Mitigation: 0.3 (iii).
- **The JIT flag change moves a `pmf_from_cpp` number on macOS.**
  Mitigation: golden cells bitwise; a change stops the batch.
- **Editable installs** (guess about scikit-build-core's mode): 0.4 (v).
- **The grid rerun tests the wrong install and shows "no change".**
  Mitigation: copied scripts, absolute per-worktree interpreters, and
  `phasic.__file__`, the provenance hash and the exact
  `PHASIC_SOURCE_DIR` value the cells ran with recorded and checked in
  each output directory; `install-dev` on the tested tree right before the
  grid (0.3 (ii)).

- **D-11 changes a returned shape a user relied on.** Today the direct
  2-D form returns one row written past the buffer, or crashes, so no
  correct code relies on it; no phasic caller makes the call (suite spy).
  The vmap route keeps its declared shapes. Mitigation: the bitwise
  direct-vs-vmap tests and the handler guard.

## 11. Out of scope

- `load_cpp_builder` (0d disables it; phase 12 rebuilds it).
- The full cppimport guard (phase 3), including editable-install support
  for cppimport modules (they read `include/cpp` from the package
  directory, same limitation).
- D15 (phase 1); a persistent JIT cache (D-4 (b)).
- The other factorial copies (§2.2; phase 4), the Graph context-pointer leak
  (§2.3), the integer-only discrete reward binding (§2.5): OI rows in
  Batch 4.
- Any version key WRITTEN by `serialize()` (phase 5); the SLURM work-unit
  reader and GraphBuilder's JSON parser (§4.4).

## 12. Review dispositions

### Round 1 (Opus, adversarial, v1 at `b513683a`): CHANGES REQUIRED

Report: `experiments/core_ssot/p0c_review1/REPORT.md`. The main session
checked B1 and every major against source or the review's probe logs
before folding them in.

- **B1** (`Vertex` fix mis-diagnosed; v1's fix overwrites a graph across
  graphs; Edge already does) → §2.3 rewritten; D-2 recast with the pointer
  option recommended; tests for cross-graph and container cases.
- **M1** (whole-graph validation refuses fresh joint graphs; was_dph
  exemption) → §2.5; D-6 (a) is native-only, (b) is the v1 scope with its
  refusals listed; fresh-joint case in 0.3 and Batch 1.
- **M2** (negative reward segfault) → §2.5, §4.2, D-6, tests.
- **M3** (`moments_from_graph` stale same-path library) → §2.4, §4.3: key in
  every file name; tests for both callers.
- **M4** (the local/CI difference is the 0b gate rule; guards would not
  flip) → §2.4, §4.3, §7, §8: gates run with the variable unset, base
  retaken, guards rewritten, `provenance.py` records the variable, D-7 (a)
  removes `_ensure_source_dir`.
- **M5** (Plan A grid check dropped) → §2.5, §3 item 5, 0.3 (ii): grid rerun
  on base and tip; `model_refuses()` needs no change.
- **M6** (editable installs) → §2.4, §4.3: rule anchored on the extension
  module; error text rewritten; 0.4 (v).
- **m1** → §2.2, D-1 (k <= 20, Windows, copies for phase 4). **m2** → §2.6,
  D-10. **m3** → §2.4. **m4** → §2.4 (33 tests, 11 xfails, failure kinds).
  **m5** → §2.1, §4.1 (fingerprint last, no `#line`, byte-exact copy).
  **m6** → §2.1, risk dropped. **m7** → §2.5, §4.2. **m8** → §2.4, D-5.
  **m9** → §4.3 (compiler path, defined list, `discrete`, user includes).
  **m10** → §2.7, §4.4. **m11** → §4.2. **m12** → §2.3, §11. **m13** →
  §3, 0.1. **m14** → §2.1. **m15** → §2.4, risk dropped.

### Round 2 (Opus, adversarial, v2 at `e10b11c6`): CHANGES REQUIRED

Report: `experiments/core_ssot/p0c_review2/REPORT.md`. 0 blockers, 3
majors, 10 minors. Round-1 findings: B1, M2, M3, M6 and the minors
RESOLVED; M1, M4, M5 PARTLY (the gaps are round 2's majors). The pointer
design was checked and found sound (layout identical, member uses
confined, nothing relies on reference semantics). The main session checked
each major against source before folding it in.

- **M1** (the multivariate FFI handler does not validate native rows, so
  D-6 would add an unlisted refusal there; Plan A's grid cannot see it) →
  §2.5 corrected; §4.2 adds the explicit check to that handler; D-6 lists
  the refusal and the continuous misuse; §3 item 5 and 0.3 (ii) add
  dedicated cells.
- **M2** (`compare.py` cannot enforce the exact-match rule: xfail counted as
  skipped, skip→fail only informational) → new Batch 0.0: xfail outcome
  class and `--expect-change` with a self-test; §3 item 8, §8.
- **M3** (a fifth guard; the alias flips all guards without a rewrite; 36
  tests, not 33) → §2.4, §4.3, D-7, 0.4 (i), Batch 2.
- **m1** (`Edge::_edge` not copied) → §2.3, §4.2, D-2, tests. **m2**
  (constructor parameters stay `Graph &`) → §4.2. **m3** (C++17 could refuse
  user code) → §4.3, D-5 (C++ stays c++14; gnu++17 is option (c)). **m4**
  (rewards above INT_MAX) → §2.5, §4.2, D-6, tests. **m5** (key helper,
  absolute compiler path) → §2.4, §4.3. **m6** (grid runnability) → §2.5,
  0.3 (ii). **m7** (no final newline) → §2.1, §4.1, 0.5 (iii). **m8** (G5 per
  environment; nbsmoke may load a module built elsewhere) → §2.1, 0.2,
  Batch 4. **m9** (no ASan mechanism) → §3 item 3, 0.2, Batch 1 (committed
  script with a base-must-fail check). **m10** (helper's header unnamed) →
  §4.2 (`phasiccpp.h`). Other notes (the `_ensure_source_dir` calls) →
  §2.4, §4.3, Batch 2.

### Round 3 (Opus, adversarial, v3 at `76668d0e`): CHANGES REQUIRED

Report: `experiments/core_ssot/p0c_review3/REPORT.md`. 0 blockers, 1
major, 8 minors. Round-2 findings: M1, M2 (design), M3 and m1-m3, m5, m7,
m8, m10 RESOLVED; m4 and m9 PARTLY (become m1 and m5 here); m6 NOT
RESOLVED (escalated to M1). Checked and found sound: the multivariate FFI
check's placement (same error class and message as the 1-D handlers), the
complete list of the discrete transform's callers, the JIT sources
compiling as C++14, the ASan build without OpenMP or MPFR, one library for
both `discrete` variants, the factorial helper in `phasiccpp.h`. The main
session checked M1 (`g1_refusal_grid.py:157`, `run_g1.sh`) and m1 (the
NaN probe log) against source before folding them in.

- **M1** (the grid rerun cannot run as described: the scripts read and
  write data in their own directory, g1 appends; a copy run with
  `pixi run` would silently test the main checkout's environment) → §2.5,
  0.3 (ii) procedure (copied scripts, absolute per-worktree interpreter,
  `phasic.__file__` and provenance recorded and checked), §10.
- **m1** (a NaN reward is silently treated as reward 0, measured) → §2.5,
  §3 item 5, §4.2 (`std::isfinite`), D-6 (a) listed change, 0.3 (ii),
  Batch 1 tests.
- **m2** (§4.3 Rule still said four guards, rewritten) → §4.3 Rule: five
  guards, reason strings only.
- **m3** (`--expect-change` semantics) → 0.0: turns the xfail class on;
  mutually exclusive with `--allow-change`; local and Linux files; §8.
- **m4** (ids contain spaces) → 0.0: tab-separated, compare.py's
  `classname::name` ids, a self-test id with a space.
- **m5** ("fails on the base" undefined for behaviour cases) → §3 item 3,
  0.2, Batch 1: per-case assertions and a per-case base-must-fail check.
- **m6** (five `_ensure_source_dir` calls; `Path` in both branches; clear
  error for a missing compiler; `-I{root}/include`) → §2.4, §4.3, Batch 2.
- **m7** (`testcpp.cpp:194-225`, continuous misuse in the suite) → 0.3 (iii).
- **m8** (golden cells do not prove file equality) → §4.3 Tests reworded,
  0.4 (iii) byte comparison.

### Round 4 (Opus, adversarial, narrow, v4 at `fd8ac4d3`): CHANGES REQUIRED

Report: `experiments/core_ssot/p0c_review4/REPORT.md`. Scope: the round-3
changes only. 0 blockers, 1 major, 4 minors. Round-3 findings: M1, m1-m4,
m6-m8 RESOLVED; m5 PARTLY (becomes m3 here). Checked and found sound: the
copied grid scripts are self-contained; nothing under `~/.phasic_cache`
couples the base and tip runs (JIT libraries go to a per-process
directory); the absolute interpreter loses no pixi activation; NaN is the
only reward refused after the change that passes today; the five
`_ensure_source_dir` calls; the `Path` return; dropping
`-I{root}/include` is safe; `testcpp.cpp:194-225` is a real CTest case.
The main session checked M1 (the probe log, `__init__.py:606-617`) and
the m1, m4 citations against source before folding them in.

- **M1** (the grid's prototype run and the Batch 1 tip, with
  `PHASIC_SOURCE_DIR` unset, have no JIT sources yet, so the three JIT
  cells refuse and show as spurious changes) → 0.3 (ii) source rule (set
  to the tested worktree on any tree without the JIT tree, recorded and
  checked), worktrees section, §8, and a Batch 2 grid rerun unset that must
  equal Batch 1's.
- **m1** (the NaN / INT_MAX refusal also applies on pybind
  `compute_pmf_and_moments`; the direct transform cannot take NaN) → §3
  item 5, D-6 (a), 0.3 (ii) cells, Batch 1 tests.
- **m2** (the grid driver not carried into Batch 1) → named
  `scripts/gate/plan_a_grid.py`, added to Batch 1's carried list.
- **m3** (ASan aborts at the first report; per-case needs one process
  each; a behaviour case may also trip ASan on the base) → §3 item 3, 0.2.
- **m4** (tolerance citation) → `phasic.c:6816` / `:6880`.

### Round 5 (Opus, adversarial, narrow, v5 at `c685233f`): PASS

Report: `experiments/core_ssot/p0c_review5/REPORT.md`. Scope: the round-4
changes only. 0 blockers, 0 majors, 2 minors. Round-4 findings: M1, m2,
m3, m4 RESOLVED; m1 PARTLY (becomes m1 here). Checked and found sound:
setting `PHASIC_SOURCE_DIR` to the worktree makes the JIT compile that
worktree's sources and nothing else reads it; the Batch 2 grid equality
can pass (the grid records outcome tags with no paths, and Batch 2's
changes reach no recorded field); the six `rewards_to_int_or_throw`
callers; NaN returns the reward-0 pmf on the pybind and 1-D FFI routes too
(measured); the direct transform takes integers only; ASan+UBSan runs
clean on ordinary operations and each base case fails observably per
process (measured).

- **m1** (D-6 (a) still said "FFI rewards"; +inf and > INT_MAX not in the
  listed changes; +inf's missing base cell unexplained) → D-6 (a), 0.3 (ii).
- **m2** (where the recorded `PHASIC_SOURCE_DIR` value comes from; a
  committed but not reinstalled tree) → 0.3 (ii), §10.
- **Note** (a sorted vector or erasing the last element would pass on the
  base) → 0.2.

### Round 6 (Opus, adversarial, Batches 1-4 against the Batch 0 findings and the prototype): 0 blockers, 1 major, 6 minors

Report: `experiments/core_ssot/p0c_review6/REPORT.md` (saved and verified by
the main session; one claim corrected, see m6). Focus requested by the
user: regressions of caching and of JAX compatibility (jit, grad, vmap,
multi-CPU, multi-machine). Checked and found sound: every cache (the JIT
`_lib_cache` and artifact directory; the `moments_from_graph` wrapper, now
an improvement; the graph cache, whose key includes the build id; the
hierarchical/SLURM work units; elimination tapes, trace, cloud and
compute-repository caches; the FFI thread_local caches; cppimport); per
particle the added row check costs 0.79% of the transform at 60k vertices
(native discrete only); the was_dph exemption holds on the FFI path; the
JIT under jit/vmap/pmap is unchanged; the SLURM modules never read
`PHASIC_SOURCE_DIR` or use the JIT. User decision 2026-12-06: fold in as
v7 without a further review round; build the real G5 rebuild test.

- **M1** (the prototype's fixed `<lib_path>.tmp` makes concurrent
  builders of one key fail; 4 of 4 forked children, base 4 of 4 fine) →
  §4.3 naming and concurrency, Batch 2 concurrency test.
- **m1** (stem + 64-hex key exceeds the filename limit) → §4.3, Batch 2.
- **m2** (`_JIT_COMPILERS` is process-wide; the delenv test should assert
  the root) → Batch 2.
- **m3** (findings 0.8 narrowed definition of done 3.1 to a static check)
  → Batch 1: the real rebuild test, by user decision.
- **m4** (two test shapes pass on the base; D-6 (a) over-stated the
  continuous-misuse change) → Batch 1 shapes; D-6 (a) wording narrowed.
- **m5** (-inf takes the non-finite branch) → Batch 1.
- **m6** (non-deterministic segfault on explicit 2-D theta into the
  discrete FFI; reviewer: "OMP threads > 1") → CORRECTED and widened by
  the main session's investigation (`experiments/core_ssot/p0c_ffi_batch/`):
  it crashes with ONE thread too, on continuous graphs as well, through
  every wrapper whose output buffer is declared unbatched while its C++
  handler reads a 2-D theta as a batch (pmf, moments, pmf-and-moments,
  multivariate, backward probabilities; sample-path by source reading);
  the handler writes batch rows into a one-row buffer. Under `jax.vmap`
  all are correct. Batch 1's FFI tests avoid the form. Suite-wide spy run
  on the base (`p0c_ffi_batch/FINDINGS.md`): 0 calls with a 2-D theta
  among 20,548 wrapper calls from 21 test files, outcome identical to the
  base run; so no phasic path or test reaches it. User code does: the
  public parameterized `pmf_from_graph` model called on a 2-D theta
  without vmap returned one row instead of 64 in 3 of 3 runs and
  segfaulted in 1. Disposition of the defect itself: DECIDED by the user
  2026-12-06: fixed in Batch 1 as D-11 (v8, §4.5): the wrappers return the
  batch, the handlers guard the result size, the model-level FD backward
  refuses 2-D theta. Batch 4 adds the OI row (found and fixed in 0c).
- **N1-N9** → Batch 3 (plant a graph-cache entry), Batch 1 (no huge valid
  rewards; empty Batch 1 expect-change file), Batch 2 (docstring), Batch 4
  (OI-119 extension). N3 (optionally pin `-std=gnu11`) not taken: D-5 (a)
  stands as signed off.
