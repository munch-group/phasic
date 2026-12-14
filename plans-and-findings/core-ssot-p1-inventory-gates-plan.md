# Refactor phase 1: inventory, gates, baselines

**Status: v1, 2026-12-14. Draft for adversarial review; not signed off.
No code changed.**

This is a sub-plan of [core-engine-ssot-plan.md](core-engine-ssot-plan.md)
v2.18, §5 row 1:

> re-check §3 on master; the decision on the orphan `site-packages/include/`
> tree must not remove `phasic/include/{c,cpp}` or the installed
> `phasiccpp.cpp` (D20 depends on them; phase 3 adds `phasic_build_config.h`
> there); D15 applied (including the JIT commands), then baselines; the
> refusal-matrix fixture; the routing-gate baseline; golden fixtures for the
> cyclic and formula elimination cells (outside the D17 oracle's reach); the
> corpus axes (OI-065); codec latency baseline (the phase-6 gate is relative
> to it); golden fixtures for phases 2-4; benchmark protocol and baseline;
> tests and a measured baseline for `pmf_from_cpp` (after 0d;
> `load_cpp_builder` recorded as raising `NotImplementedError` until phase
> 12); arm64 + x86 CI gates; ASan and TSan jobs; supported platforms
> recorded (Windows wheels are built, `pypi-release.yml:47-51`, but the JIT
> routes assume `/tmp`, `g++` and POSIX mmap); the orphan installed
> libraries decided. Size M.

Phase 1 changes no computation except D15 (approved R6 exception, master
plan §2). Everything else is fixtures, gates, measurements, CI jobs and
records. Its purpose (master plan §5, order rationale): "Phase 1 builds the
baselines everything is judged against." Tracker row: OI-065.

## 0. Copy-paste prompt for the implementing session

> Implement refactor phase 1 from
> `plans-and-findings/core-ssot-p1-inventory-gates-plan.md` (read it whole,
> then the master plan's §2 D15-D17, §3, §4 and §5 row 1). The session runs
> in a walls box on a SLURM compute node: every build, test, probe, gate and
> benchmark is a job through the box's sbatch, with `--mem` and runcap
> (`scripts/README.md`, cluster gate). Work batch by batch (§7) with the
> test gate between batches, on branch `refactor/p1-inventory-gates` from
> master in worktree `.claude/worktrees/p1`. Do not push; do not merge
> without my word; never edit notebooks. Stop and ask on any behaviour
> decision not in §5. Anything that must run on arm64 (macOS) is listed for
> me with the exact command (§6).

## 1. State snapshot (2026-12-14)

- master `6c998e6e`: phases Plan A, 0a, 0b, 0c, 0d merged (0d `39daa484`);
  the cluster gate runner and plan merged (`3caa93f0`, `6c998e6e`).
- Gates run on the SLURM cluster (CLAUDE.md "Where gates run", OI-155):
  setup A against a stored base, `~/phasic/.gate_a2_base_cd3ffe72/base`
  (3542 passed, 1 failed OI-157, 223 files). Its tools hash equals master's
  `scripts/gate` content, so it stays valid until master's code or
  pixi.lock changes.
- The cluster is x86_64 (gen5 nodes). The user's laptop is macOS arm64.
  GitHub CI (`.github/workflows/native-tests.yml`) runs on `ubuntu-latest`
  only (x86_64): CTest + coverage, the FFI-vs-pybind equivalence gates, the
  suite in 5 shards, sweeps and probes. The release workflow builds wheels on
  ubuntu (x86_64 and aarch64 via QEMU), `macos-14` arm64 and
  `windows-latest` (`pypi-release.yml:44-80`), but runs no tests there.
- This box has no GitHub access (no push; no API). CI runs are dispatched
  and read by the user.

## 2. Facts this plan rests on (read from source at `6c998e6e` unless marked)

1. **Compile flags.** Release flags are `-O3` for C and C++ on non-MSVC,
   `/O2` on MSVC (`CMakeLists.txt:11-17`); no `-ffp-contract` setting
   anywhere in `CMakeLists.txt` (grep). The JIT commands come from one
   function, `_jit_commands` (`src/phasic/__init__.py:744-753`): C
   `['-O3', '-fPIC']`, C++ `['-O3', '-fPIC', '-std=c++14']`, and
   `_jit_key` hashes them (`:775`), so a flag change re-keys every JIT
   library (no persistent JIT cache exists since 0c, CLAUDE.md "JIT
   sources").
2. **Fused multiply-adds.** The x86_64 extension built on the cluster holds
   0 FMA instructions (measured 2026-12-14: `objdump -d` of the installed
   `phasic_pybind*.so`, pattern `vfn?m(add|sub)NNN`). Review 6 measured 63
   on the arm64 extension and 0 on x86 (master plan D15). So on x86_64
   without `-march` flags, D15 is expected to change no bits; on arm64 it
   removes the 63 fusions and changes last digits where they were.
3. **Orphan installed libraries.** `install(TARGETS libphasic ...)` and
   `install(TARGETS libphasiccpp ...)` plus two header copies
   (`CMakeLists.txt:48-54`, `:74-80`) put `lib/liblibphasic.so*`,
   `lib/liblibphasiccpp.so*`, `include/phasic.h` and `include/phasiccpp.h`
   at the TOP of site-packages (measured in the pixi env). Nothing in the
   repository loads them at run time (grep for `liblibphasic`, `libphasic`,
   `libphasiccpp` outside `CMakeLists.txt`: no hit). The two TARGETS are
   still needed at BUILD time: the native tests link them
   (`CMakeLists.txt:502`, `:511`, `:519`; CTest job in CI). The
   package's own tree `phasic/include/{c,cpp,jit}` (`CMakeLists.txt:365-...`)
   is separate and stays (D20, 0c's JIT source rule).
4. **Plan A's refusal grid.** `experiments/fd_domain_steps/batch0/
   g1_refusal_grid.py` (axes: builder {graph-based, `pmf_from_cpp`} x
   rewards {none, 1-D, 2-D} x weight mode {linear, log, formula lin / div /
   sqrt, callback lin / sqrt} x discreteness {continuous, native DPH,
   was_dph} x slot value {1, 5e-8, 0, 1-5e-8}, plus negative probes
   {-1e-12, -1e-9, -5e-8, -1e-7}); 127 rows in its jsonl. `scripts/gate/
   plan_a_grid.py` reruns it against one worktree (0c Batch 0.3). The
   refusal query is `_fd_steps.model_refuses(info, has_rewards)`
   (`src/phasic/_fd_steps.py:134`).
5. **Routing reads.** `_classify_graph_kind` (`svgd_config.py:468-473`)
   reads `_joint_stop_prob_graph` and `_joint_prob_base_graph_indexer` with
   getattr defaults; the config snapshot `from_svgd_call`
   (`svgd_config.py:652`) derives `graph_was_dph` (`:759`) and
   `effective_weight_mode` (`:761-765`, default `'linear'` from
   `getattr(graph, '_weight_mode', 'linear')`). `probability_matching`
   branches on `graph._joint_prob_base_graph_indexer` (`probability_matching.
   py:320`); `method_of_moments` chooses between
   `pmf_and_moments_from_graph_multivariate` and `pmf_and_moments_from_graph`
   (`method_of_moments.py:396-420`).
6. **Pin precedent and the platform problem.** `tests/pytest/
   _discretize_pins.py` + `data/discretize_pins.json`, compared by
   `float.hex()` (`test_gate_discretize_pins.py:53`). Recorded on macOS; on
   Linux the pdf differs by 1 ulp, so the Linux side is a strict xfail
   (OI-128, `test_gate_discretize_pins.py:20-35`). Any bitwise fixture in
   phase 1 meets the same question (decision D-4).
7. **The D17 oracle's reach.** `trace_elimination.py` refuses cyclic graphs
   and formula mode (master plan R12' note), so phase 1 must pin the cyclic
   and formula elimination cells itself.
8. **Benchmarks.** The 0b protocol (`core-ssot-p0b-findings.md` §0.6): one
   process per side, model and size, under runcap; model built once, then 5
   timed repetitions on fresh clones, median; interleaved re-runs (3 runs x
   9 repetitions) when a pair exceeds 5%. Its `bench.py` was never
   committed (it lived under the laptop's experiments tree); phase 1 commits
   a benchmark tool.
9. **Sanitizer tooling.** `scripts/asan/build_cpp_api_asan.sh` (0c): a
   standalone ASan + UBSan build of the C++ API, without OpenMP and MPFR,
   running each case in its own process. No sanitizer build of the Python
   extension exists, and no CI sanitizer job.
10. **pmf_from_cpp tests today.** `test_jit_source_rule.py` (0c: source
    rule, key, secure directory, non-editable install), plus uses in
    `test_gate_ffi_vs_pybind.py`, `test_fd_domain_steps.py`,
    `_fd_golden_cells.py`. No test compares its values with an equivalent
    Python model across sizes, and no cost baseline exists.
11. **Graph pickling.** Done-criterion 2 says `Graph` does not pickle today
    and "that is pinned"; no test in `tests/pytest` asserts it (grep for
    `cannot pickle` with Graph: no hit).

Every other line reference the work needs is re-read in Batch 0 (§7) and
recorded there; this list is what the plan's structure depends on.

## 3. Goal and definition of done

Phase 1 is done when, on master after its merge:

1. **§3 re-checked.** A findings table lists every §3 row with today's
   line references on master, and any row whose facts changed since
   `256c788a` (new copies, deleted copies, moved code). The master plan's
   §3 header moves to the new commit.
2. **D15 applied.** `-ffp-contract=off` on every C and C++ compile of the
   extension and its two library targets, in `_jit_commands` (both lists),
   and recorded for the Rcpp example and for MSVC (§4.1). The before/after
   benchmark is recorded on x86_64 and arm64 with the exception.
3. **Orphans decided** (D-1) and done: by default they are no longer
   installed; the native tests still build.
4. **Frozen gates exist and pass** on x86_64 (and on arm64 per D-4):
   refusal matrix (§4.3), routing gate (§4.4), golden elimination fixtures
   for the cyclic and formula cells (§4.5), golden fixtures for phases 2-4
   (§4.6), the corpus-axes table with a guard test (§4.7), and the API pins
   (§4.8).
5. **Baselines recorded** after D15: the benchmark per family (§4.9), the
   codec latency (§4.10), `pmf_from_cpp` (§4.11), each as committed raw
   records plus a findings table.
6. **CI:** an arm64 job and the x86 jobs run the bit-identity gates; one
   ASan/UBSan and one TSan job exist (§4.12), each green on master or with
   every finding recorded as an OI row.
7. **Platforms recorded** (§4.13) in the README's install section and in
   the master plan.
8. Records: master plan §5 row 1, OPEN-ITEMS (OI-065 and new rows),
   CLAUDE.md (where the fixtures and baselines are), findings file.

The suite gate (§7) shows no outcome change on x86_64 apart from the new
tests; the arm64 side shows only the listed D15 last-digit changes.

## 4. The work

### 4.1 D15: `-ffp-contract=off`

- **CMake:** one place, applied to every C and C++ target of this project
  (the extension, `libphasic`, `libphasiccpp`, the native tests):
  `add_compile_options($<$<COMPILE_LANG_AND_ID:C,GNU,Clang,AppleClang>:-ffp-contract=off>
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-ffp-contract=off>)`
  near the top of `CMakeLists.txt`, before any target. MSVC: record that
  its default is `/fp:precise`, under which MSVC does not contract
  (Batch 0 checks the documentation for the toolset the wheels use) and
  add `/fp:contract-` only if it is not the default; the Windows wheel
  is not tested by phase 1 (§4.13).
- **JIT:** `_jit_commands` adds `-ffp-contract=off` to both lists. The key
  changes with it (fact 1), so no stale library is reused.
- **cppimport modules (D20 route):** the three test modules
  (`tests/pytest/_cpp_add_epoch_fixture.cpp:200`,
  `_cpp_api_cases_fixture.cpp:36`, `_cpp_from_callback_fixture.cpp`) set
  `cfg["extra_compile_args"] += ["-std=c++17"]`; they get
  `-ffp-contract=off` there. The two docs modules
  (`docs/pages/tutorial/cpp_state_spaces.cpp`, `cpp_callback_construction.cpp`)
  set no compile args today (`cpp_state_spaces.cpp:85-124`); D-2 decides.
  Batch 0 lists every cppimport module and its flags.
- **Rcpp example** (`docs/pages/popgen/coalescent_with_freqbins.cpp`):
  it is compiled by R with R's own flags; recorded, not changed (D-2).
- **Verification:**
  - x86_64: FMA count stays 0; the suite gate on the cluster shows no
    outcome change; the golden fixtures are generated AFTER the flip.
  - arm64: the user runs the FMA count on the laptop (expected 63 before,
    0 after) and the suite there; changed outcomes are listed with their
    size (ulp) as the D15 exception (§6).
  - Benchmark: the protocol (§4.9) on the families of §4.9 just before
    and just after the flip, on x86_64 (cluster) and arm64 (laptop, the
    user runs it, D-3). Expected no change on x86_64.

### 4.2 Orphan libraries (D-1)

Recommended: keep building `libphasic` and `libphasiccpp` (the native
tests link them), stop installing them and their two top-level header
copies: the four `install(...)` calls at `CMakeLists.txt:48-54` and
`:74-80` go behind an option `PHASIC_INSTALL_C_LIBS` (default OFF). The
package tree `phasic/include/{c,cpp,jit}` and the installed
`phasiccpp.cpp` are untouched. Test: after `install-dev`, site-packages
has no top-level `lib/liblibphasic*` or `include/phasic*.h` (a pytest that
inspects `importlib.metadata.files('phasic')`), and `phasic/include/c`,
`cpp` and `jit` are complete (0c's test already checks `jit`). The
release and conda workflows are checked for anything that packages
`lib/` (Batch 0).

### 4.3 Refusal-matrix fixture

- **Generator:** `scripts/gate/refusal_matrix.py`, extending Plan A's
  `g1_refusal_grid.py` (fact 4) rather than replacing it: same build
  function and weight-mode set, plus the read-out-path axis and the
  phase-1 probes {-1e-12, -1e-9, -5e-8, -1e-7, 0}. One process per cell
  under runcap, as `plan_a_grid.py` does.
- **Axes:** weight mode {linear, log, formula lin / div / sqrt, callback
  lin / sqrt} x graph kind {continuous, native DPH, was_dph, joint, epoch}
  x rewards {none, 1-D, 2-D} x read-out path {the FD sites of Plan A's
  grid (graph-based model builders: `pmf_from_graph`,
  `pmf_and_moments_from_graph` and its pybind route), `pmf_from_cpp`,
  `moments_from_graph`, `load_cpp_builder`} x probe. Cells that cannot be
  built (e.g. log mode on was_dph, joint with formula) are recorded as
  "not buildable" with the build's error type and message, which is itself
  pinned.
- **Recorded per cell:** refuses or accepts; for a refusal, the exception
  type and message (messages normalised only for numbers that vary by
  platform). `load_cpp_builder` is one cell per kind: "raises
  NotImplementedError" with the 0d message.
- **Agreement with Plan A:** a test computes the overlapping cells (same
  weight mode x kind x rewards x builder) and asserts the same
  refuse/accept as the committed Plan A grid jsonl.
- **Fixture and test:** `tests/pytest/data/refusal_matrix.json` and
  `tests/pytest/test_gate_refusal_matrix.py`, which rebuilds a fast subset
  in-process (every distinct refusal message at least once, every builder
  at least once) and runs the full matrix only under a marker (`slow`),
  driven by the generator. Platform: refusals are not numeric, so one
  record serves both platforms.

### 4.4 Routing-gate baseline

- **Corpus:** one graph of every kind (standard continuous, native DPH,
  was_dph from `discretize()`, joint_prob, joint_stop_prob, epoch/daisy,
  each weight mode where buildable), plus `Graph(g)` wraps of each, plus a
  cppimport-built graph (the test module of
  `test_cpp_from_callback.py`).
- **Recorded per graph:** `_classify_graph_kind(g)`; the fields of
  `from_svgd_call(...)` that come from the graph (`graph_kind`,
  `is_discrete`, `graph_was_dph`, `effective_weight_mode`); which model
  builder `probability_matching` and `method_of_moments` call (a spy on
  the `Graph` classmethods, no fit run beyond the first model build).
- **Fixture and test:** `tests/pytest/data/routing_gate.json`,
  `tests/pytest/test_gate_routing.py`. The master plan runs it on EVERY
  merge after phase 1; it is an ordinary suite test, so every gate runs
  it.

### 4.5 Golden elimination fixtures: the cyclic and formula cells

- **Cells:** cyclic graphs (two_island small and ~1k vertices; a two-locus
  ARG small and ~1k; a reward-transformed cyclic graph) x weight mode
  {linear, log, formula} x {continuous, native DPH where buildable} x
  route {plain elimination, SCC/hierarchical composer}. Acyclic formula
  graphs too (the oracle also refuses formula mode).
- **Recorded:** the read-outs that exercise elimination
  (`expected_waiting_time`, `moments(k)` for k = 1..4, `variance`,
  `expected_sojourn_time`, the parameterized replay after
  `update_weights` at two theta values, and the FFI forward at the same
  theta), each as `float.hex` per element, plus the tape length.
- **Fixture and test:** `tests/pytest/_golden_elimination.py` (builders,
  generator, not collected), `tests/pytest/data/golden_elimination_
  <platform>.json`, `tests/pytest/test_gate_golden_elimination.py`, which
  runs under the heap-perturbation harness `_heap_perturb.py` as the R14
  gate does. Platform handling: D-4.

### 4.6 Golden fixtures for phases 2-4

What each phase moves, pinned now so the gate outlives the copy:

- **Phase 2 (trace deletion):** the public names it removes are pinned as
  importable today with their current behaviour where cheap
  (`get_all_cache_stats()` keys, `print_trace_cache_info` output shape)
  so phase 2's removal list is checked against a record; the D17 oracle's
  results on its acyclic corpus (linear and log, continuous and discrete)
  as `float.hex`, so phase 2 can show the oracle still computes the same
  after its move under `tests/`.
- **Phase 3 (construction):** for the four pybind builders and
  `phasic::Graph::from_callback` / `extend` (the C++ test module): the
  serialized graph (dict, keys and dtypes, edge order) of a corpus of
  callbacks, including parameterized IPV edges, zero-probability IPV
  entries, numpy-state callbacks, a callback that raises (type and
  message), and the three IPV validations' error types and messages; the
  per-transition wrapper's behaviour (`assert`-based validation and its
  two prints, `__init__.py` around `:1317`, re-read in Batch 0).
- **Phase 4 (moments, variance, covariance, discreteness):** every
  read-out of §3's phase-4 rows on a corpus spanning continuous, native
  DPH, was_dph, rewards none / 1-D / 2-D: `moments(k)` for k up to 25
  (the k >= 13 and k >= 21 gates), `variance`, `covariance`, their
  discrete forms, `expectation` on a discretized graph (OI-078), matrix
  export, and the error types and messages of the discrete refusals.
- **Files:** one generator module and one JSON per phase
  (`_golden_p2.py` / `data/golden_p2_<platform>.json`, and so on), each
  with its test file `test_gate_golden_p{2,3,4}.py`.

### 4.7 Corpus axes (OI-065)

- `tests/pytest/data/corpus_axes.json`: the cells of weight mode
  {linear, log, formula, callback} x graph kind {continuous, native DPH,
  was_dph, joint, epoch} x rewards {none, 1-D, 2-D} x {exposure, no
  exposure} x {plain, SCC/hierarchical route}; each cell names the
  fixture(s) of §4.3-4.6 that cover it, or a waiver with a reason (e.g.
  "callback mode has no C++ side", "exposure applies only to the joint and
  epoch families").
- `tests/pytest/test_gate_corpus_axes.py` asserts every cell is covered or
  waived, and that every named fixture exists. OI-065's July gaps
  (ctypes-JIT paths, multivariate PMF, discrete and cyclic cross-path,
  CDF/sojourn/Laplace, SCC numeric equivalence, sizes above 7 vertices,
  gradient equivalence) are each mapped to a cell or a waiver; OI-065
  closes when the table is complete.
- Branch coverage (master plan §4) is measured per phase on the Python
  being replaced; phase 1 provides the command (coverage restricted to
  named modules, under the cluster gate) and records it for the phase-2..4
  targets as a baseline, without waivers.

### 4.8 API pins

- `Graph` pickling raises `TypeError: cannot pickle 'Graph' object`
  (done-criterion 2; fact 11).
- `Graph(g)` wrap semantics: source unchanged, wrap reset. Today only one
  consequence is tested (a formula graph is refused through a plain wrap,
  `test_theta_layout.py:93-98`); the master plan's citation of it as the
  wrap test is loose. Phase 1 pins the semantics directly: for every graph
  of the routing corpus, each Python attribute the inference layer reads
  (§4.4) on the wrap and on the source, after the wrap and after an
  assignment on either.
- Pickle round trips of `StateIndexer`, its parts and the SVGD/MCMC result
  objects, plus old-pickle loading from committed pickles made now.

### 4.9 Benchmark protocol and baseline

- **Tool:** `scripts/bench/bench.py` (committed): one process per
  (side, model, size) under runcap; build once, 5 timed repetitions, median;
  records elimination time, tape length, peak RSS, time per SVGD iteration
  through the FFI, construction time; JSON lines out. `scripts/bench/
  compare.py` applies the 5% rule and prints the interleaved-rerun command
  for any pair above it.
- **Families (master plan §4):** coalescent ~60k and ~200k; two_island
  ~20k; two-locus as large as the cap allows; joint_prob_graph construction
  and SVGD iteration at ~45k and ~600k or as large as the cap allows
  (discrete, the production default); an epoch (daisy) model with
  exposure; a formula-mode model; construction at 60k and 600k states.
- **Where (D-3):** x86_64 on gen5 cluster nodes, one job per (side, model,
  size), sized to the model (2-8 CPUs, `--mem` from the scale tier's
  measured peaks). arm64 on the laptop, by the user, for D15 only.
- **Noise:** an A/A run (the same build twice) on the cluster first; if
  the A/A spread at N = 5 exceeds 2%, the protocol uses interleaved runs
  (3 x 9) for every pair. Recorded.

### 4.10 Codec latency baseline

Scalar `StateIndexer` calls (`props_to_index`, `index_to_props`, and the
others a callback uses) inside a 60k and a 600k callback build: total
build time, time spent in the codec (cProfile or a counted wrapper), and
per-call latency; protocol of §4.9. The phase-6 gate is relative to it.

### 4.11 `pmf_from_cpp`

- Tests: values against the equivalent Python-built model (same states,
  same rates) for a constant and a parameterized model, continuous and
  discrete, at two sizes, bitwise where the routes share arithmetic and
  otherwise within a stated tolerance with its reason (the JIT copy has no
  MPFR and no OpenMP, master plan §3 generated-C++ row); refusals are in
  §4.3.
- Baseline: compile time (cold), first-call and steady per-call time, peak
  RSS, at ~1k, ~20k and ~60k vertices, protocol of §4.9.
- `load_cpp_builder`: recorded as raising `NotImplementedError` (the 0d
  test already pins it).

### 4.12 CI: arm64, x86, ASan/UBSan, TSan

- **arm64:** a `macos-14` job in `native-tests.yml` that builds with pixi
  and runs the bit-identity gates (`-m equivalence`, the `test_gate_*`
  files) and the CTest suite. Not the whole suite (cost; D-5). The x86
  jobs already run them.
- **ASan/UBSan:** a Linux job that builds the extension with
  `-fsanitize=address,undefined -fno-omit-frame-pointer` (a CMake option,
  default OFF), preloads the ASan runtime, and runs a named subset of
  pytest files (native-heavy: builders, elimination, FFI handlers, serialize,
  the thread-local teardown test) with `detect_leaks=0` (Python leaks by
  design). Batch 0 de-risks it: JAX and numpy under an ASan-preloaded
  interpreter are known to be fragile.
- **TSan:** a Linux job running the native OpenMP paths (the SCC composer
  and the batched FFI handlers) under `-fsanitize=thread`. OpenMP needs a
  TSan-aware runtime (LLVM's libomp with Archer) or it reports false races
  in the runtime; Batch 0 decides between a C driver linked against
  `libphasic` built with clang + libomp, and the extension under TSan. If
  neither is feasible in GitHub's runners, the job runs on the cluster and
  the record says so (D-5).
- Every finding becomes an OI row; a job that finds pre-existing defects
  is marked as allowed-to-fail with the list, not silenced.

### 4.13 Supported platforms

Recorded in README and the master plan: Linux x86_64 and macOS arm64
supported and tested; Linux aarch64 wheels built (QEMU), not tested;
Windows wheels built, core API only: the JIT routes (`pmf_from_cpp`,
`moments_from_graph`) assume `/tmp`, `g++`/`cc` and POSIX `mmap`, and are
unsupported there (D-6).

## 5. Decisions for the user

- **D-1. Orphan installed libraries.** (a) Stop installing them (keep
  building for the native tests), behind an option for anyone who wants
  them. (b) Keep installing and document them for C++ users (they sit at
  the top of site-packages, outside the package, which conda and pip both
  tolerate but which collides with any other package installing
  `lib/liblibphasic.so`). **Recommended: (a).** C++ users have
  `phasic/include` and the installed `phasiccpp.cpp` (D20).
- **D-2. Docs-side C++ files.** The cppimport modules next to notebooks and
  the Rcpp example are not notebooks, but they are tutorial material.
  (a) Leave them unchanged and record that they compile without D15 (their
  digits can differ on arm64 from the extension's). (b) The assistant adds
  `-ffp-contract=off` to the two cppimport modules' `cfg` and lists the
  Rcpp example for the user. **Recommended: (b)** for the cppimport
  modules (they share the extension's graphs, D20), the Rcpp example
  listed only.
- **D-3. Where benchmarks run.** (a) x86_64 baselines on the cluster
  (gen5, non-exclusive jobs, A/A-calibrated); arm64 only for the D15
  before/after, on the laptop by the user. (b) Everything on the laptop.
  **Recommended: (a).** The cluster is where later phases gate.
- **D-4. Platform policy for bitwise fixtures.** (a) One fixture file per
  platform (`linux-x86_64`, `darwin-arm64`), each generated on its
  platform after D15, compared bitwise; the arm64 file is generated by the
  user (or by a CI dispatch) and committed. (b) One fixture (x86_64),
  bitwise on x86_64 and within a listed ulp bound on arm64 for libm-using
  read-outs. (c) One fixture, both bitwise, and every difference is
  treated as a defect to explain. **Recommended: (a)**; after D15 the two
  files are compared once and the differences recorded (expected: libm
  only), which also resolves OI-128's question for the new fixtures.
- **D-5. CI cost and scope.** The arm64 job (macOS runners cost about 10x
  Linux minutes) runs the gates only; ASan and TSan run on push to master
  and on dispatch, not on every PR. **Recommended** as stated; alternative:
  all three on every PR.
- **D-6. Windows.** (a) Record as core-only (JIT routes unsupported) and
  keep building wheels. (b) Stop building Windows wheels. **Recommended:
  (a).**

## 6. What runs where

- Cluster (the assistant): every x86_64 build, gate, fixture generation,
  benchmark and probe, as jobs.
- Laptop (the user, commands listed by the assistant): the arm64 FMA count
  before and after D15; the arm64 suite run; the arm64 D15 benchmark; the
  `darwin-arm64` fixture generation (D-4 (a)), unless the CI dispatch does
  it.
- GitHub (the user dispatches, reports results): the new CI jobs.

## 7. Batches

Each batch ends with its gate; a batch does not start while the previous
gate is open.

### Batch 0: inventory and de-risk (no change to `src/`)

1. Re-check §3 of the master plan on master; findings table (done 1).
2. Re-read every line reference of §4 here; list every cppimport module
   and JIT command with its flags; check the release and conda workflows
   for anything that packages top-level `lib/` or `include/`.
3. MSVC `/fp` default for the wheel toolset (documentation).
4. Benchmark A/A run on the cluster (noise floor), one family.
5. ASan and TSan feasibility probes on the cluster (an ASan-preloaded
   interpreter importing phasic and jax and running one FFI call; a TSan
   build of the composer C driver), each capped.
6. Refusal-matrix enumeration: which cells are buildable, run time of the
   full matrix.
- **Gate:** the findings are written; each probe outcome decides its item
  (or a decision for the user, if a probe changes the plan).

### Batch 1: D15 and the orphan libraries (code: build only)

1. Benchmark "before" on x86_64 (cluster) and, by the user, on arm64.
2. D15 in CMake and `_jit_commands`; the test cppimport modules; D-2.
3. D-1 install option; the install-tree test.
4. Benchmark "after" on both platforms.
- **Gate:** cluster suite gate (setup A against the stored base) with no
  outcome change; FMA count 0 on x86_64; arm64 suite run by the user, the
  changed outcomes listed; benchmark table; new stored base built on the
  batch's head for the following batches (their fixtures are generated
  after D15).

### Batch 2: frozen gates (tests and fixtures only)

1. Refusal matrix (§4.3), routing gate (§4.4).
2. Golden elimination fixtures (§4.5) and golden p2-p4 (§4.6), x86_64
   files; the arm64 files per D-4.
3. Corpus axes and guard (§4.7); API pins (§4.8).
- **Gate:** every new test passes on x86_64 and arm64; each golden test is
  shown to FAIL when its fixture is perturbed by one ulp (a mutation check
  per file); a second generation run reproduces every fixture bit for bit
  (determinism); the cluster suite gate shows only new tests.

### Batch 3: baselines (measurement and tooling)

1. `scripts/bench/` committed; the family baseline (§4.9).
2. Codec latency (§4.10); `pmf_from_cpp` tests and baseline (§4.11).
- **Gate:** the raw records and tables committed; the benchmark A/B
  tool's 5% rule exercised on a deliberately slowed build (a mutation
  check of the tool).

### Batch 4: CI and platforms

1. arm64 job; ASan/UBSan and TSan jobs (§4.12), per Batch 0's probes.
2. Platforms record (§4.13).
- **Gate:** the user dispatches the workflow; every job green, or its
  findings recorded as OI rows and the job marked accordingly.

### Batch 5: records, implementation review, merge

Master plan §5 row 1 and §3 header; OPEN-ITEMS (OI-065 closed or narrowed,
new rows); CLAUDE.md (fixtures, baselines, how to regenerate); findings
file; notebook scan (D15 changes arm64 digits: the notebooks whose stored
outputs would change are listed for the user); adversarial implementation
review; merge on the user's word.

## 8. Risks

- **The fixtures pin wrong behaviour.** They pin today's behaviour by
  design; known defects (OI rows) are marked in the fixture with their OI
  number, so a later fix is a listed change, not a surprise.
- **Fixture brittleness on arm64.** Mitigated by D-4 (a) and the
  determinism check.
- **Scope.** Phase 1 is wide; each batch is independently useful, and the
  stop-point rule (master plan §5: "fixes and gates only") holds after any
  batch.
- **Sanitizer jobs that never go green** (JAX under ASan). Batch 0 decides
  feasibility before any CI work; a non-feasible job is replaced by a
  cluster run with the reason recorded.
- **Benchmark noise on shared nodes.** A/A calibration first (§4.9).

## 9. Findings

(empty)

## 10. Review dispositions

(empty)
