# Refactor phase 1: inventory, gates, baselines

**Status: v2, 2026-12-14. Round 1 (Opus, adversarial, read-only, v1
`788f0736`): CHANGES REQUIRED, 1 blocker, 11 majors, ~20 minors; all folded
in (§10). Draft for round 2; not signed off. No code changed.**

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

Phase 1 changes no computation except D15 (an approved R6 exception, master
plan §2). Everything else is fixtures, gates, measurements, CI jobs and
records. Its purpose (master plan §5): "Phase 1 builds the baselines
everything is judged against." Tracker rows: OI-065, and OI-128 (its text
defers the platform question of the bit-exact pins to this phase).

## 0. Copy-paste prompt for the implementing session

> Implement refactor phase 1 from
> `plans-and-findings/core-ssot-p1-inventory-gates-plan.md` (read it whole,
> then the master plan's §1, §2 D15-D17, §3, §4 and §5 row 1). The session
> runs in a walls box on a SLURM compute node: every build, test, probe,
> fixture generation, gate and benchmark is a job through the box's sbatch,
> with `--mem` and runcap (`scripts/README.md`, cluster gate). Work batch by
> batch (§7) with the gate between batches, on branch
> `refactor/p1-inventory-gates` from master in worktree
> `.claude/worktrees/p1`. Gate with master's `scripts/gate` (§7 "Gating").
> Do not push; do not merge without my word; never edit notebooks. Stop and
> ask on any behaviour decision not in §5. Anything that must run on my
> laptop or on GitHub is handed to me with the exact commands (§6).

## 1. State snapshot (2026-12-14)

- master `6c998e6e`: Plan A and phases 0a-0d merged (0d `39daa484`); the
  cluster gate runner and plan merged (`3caa93f0`, `6c998e6e`).
- Gates run on the SLURM cluster (CLAUDE.md "Where gates run", OI-155):
  setup A against the stored base `~/phasic/.gate_a2_base_cd3ffe72/base`
  (3542 passed, 1 failed OI-157, 223 files). The commits after `cd3ffe72`
  changed only `scripts/` and docs, and the base's tools hash equals
  master's `scripts/gate`, so the base is valid for phase 1 as long as the
  gating tools are master's.
- The cluster is x86_64: gen5 nodes, AMD EPYC 9654 with AVX-512
  (`/proc/cpuinfo`, round 1). The user's laptop is macOS arm64. GitHub CI
  (`native-tests.yml`) runs on `ubuntu-latest` only (x86_64, a mixed CPU
  fleet): CTest + coverage, the equivalence gates, the suite in 5 shards,
  sweeps, probes. The release workflow builds wheels on ubuntu (x86_64;
  aarch64 via QEMU), `macos-14` arm64 and `windows-latest`
  (`pypi-release.yml:44-80`) and runs no tests there.
- This box has no GitHub access. CI runs are dispatched and read by the
  user.

## 2. Facts this plan rests on (read from source at `6c998e6e` unless marked)

1. **Compile flags.** Release flags `-O3` (C, C++) on non-MSVC, `/O2` on
   MSVC (`CMakeLists.txt:11-17`); no `-ffp-contract`, `-march`,
   `-ffast-math`, `FP_CONTRACT` pragma, `fma()` or `std::fma` anywhere in
   `src`, `api`, CMake or tests (grep, round 1). The extension is built by
   the system gcc 13.3 on the cluster; GCC's default for GNU dialects is
   `-ffp-contract=fast`, clang's is `on`. The JIT flags come from
   `_jit_commands` (`src/phasic/__init__.py:744-753`): C `['-O3', '-fPIC']`,
   C++ `['-O3', '-fPIC', '-std=c++14']`; `_jit_key` (`:756`) hashes them
   (`:775`), so a flag change re-keys every JIT library (no persistent JIT
   cache since 0c). The disabled `load_cpp_builder` body still holds
   `g++ -O3 -fPIC -shared -std=c++14` (`phasic_pybind.cpp:5200`;
   unreachable since 0d; phase 12 rewrites it).
2. **Fused multiply-adds.** x86_64 cluster build: 0 FMA instructions in
   `phasic_pybind*.so`, `liblibphasic.so`, `liblibphasiccpp.so` (measured
   2026-12-14, `objdump -d`, pattern `vfn?m(add|sub)NNN`). Review 6
   measured 63 on the arm64 extension (master plan D15). Eigen's NEON
   `pmadd` uses explicit `vfmaq` intrinsics, which `-ffp-contract=off`
   does not remove, so "0 after" is not the arm64 criterion (§4.1). The
   Linux aarch64 wheels are built with GCC (`-ffp-contract=fast`) and were
   never counted.
3. **Orphan installed libraries.** `install(TARGETS libphasic ...)`,
   `install(TARGETS libphasiccpp ...)` and two header copies
   (`CMakeLists.txt:48-54`, `:74-80`) put `lib/liblibphasic.so*`,
   `lib/liblibphasiccpp.so*`, `include/phasic.h` and `include/phasiccpp.h`
   at the TOP of site-packages (measured). Nothing loads them at run time
   (grep: no hit outside `CMakeLists.txt`). The TARGETS are needed at build
   time by the native tests (`CMakeLists.txt:502`, `:511`, `:519`, `:524`).
   `phasic.c` is compiled three times per `install-dev` (both libraries
   and the extension). The package tree `phasic/include/{c,cpp,jit}` is
   separate and stays (D20, 0c).
4. **Existing bitwise records and their platforms.**
   - `tests/pytest/data/fd_domain_steps_golden.json`: `"platform":
     "darwin-arm64"`; `test_fd_domain_steps.py:64` skips it elsewhere.
   - `tests/pytest/data/discretize_pins.json`: recorded on macOS, compared
     by `float.hex()` (`test_gate_discretize_pins.py:53`); strict xfail on
     Linux (OI-128, `:20-35`; 21 Linux xfails per round 1).
   - `test_gate_r14_determinism.py`: one bit pattern within a process
     under heap perturbation (platform-independent by construction).
   Review 6 placed arm64's 63 fusions in the elimination builders, waiting
   time, reward transform, moments gradient and sojourn kernels, so D15
   changes the arm64 records' bits.
5. **Plan A's refusal grid** (`experiments/fd_domain_steps/batch0/`):
   - g1 (`g1_refusal_grid.py`, 127 rows): sites `pfg`, `pam_ffi`,
     `pam_pybind`, `pam_pybind_rw1d`, `multivar_rw2d`, `cdf_zero`, `rvp`,
     `moments_from_graph`, `pmf_from_cpp`, plus `(build graph)` rows;
     modes linear, log, formula lin / div / sqrt, callback lin / sqrt;
     kinds continuous, native DPH, was_dph; columns P (forward at slot
     value v in {1, 5e-8, 0, 1-5e-8}), G (gradient at v), N (forward at
     probe p in {-1e-12, -1e-9, -5e-8, -1e-7}).
   - g2 (`g2_refusal_joint.py`, 14 rows): sites `jix_fd`, `jix_hostfwd`,
     `dcjp`, `dc_exp`, `dc_noexp`, `dc_gran`, `dc_efg`.
   - Cell values are not binary: `ok`, `ok(nan)`, `ok(inf)`, and
     `RAISE:<class>` with classes such as `neg-weight`, `nonpos-weight`,
     `rowsum>1`, `log-nonpos`, `nan`, `ValueError`, `XlaRuntimeError`.
   - `scripts/gate/plan_a_grid.py` reruns g1/g2/g3 against one worktree
     (0c). The refusal query is `_fd_steps.model_refuses(info,
     has_rewards)` (`src/phasic/_fd_steps.py:134`).
6. **Routing reads.** `_classify_graph_kind` (`svgd_config.py:468-473`)
   reads `_joint_stop_prob_graph` and `_joint_prob_base_graph_indexer` with
   getattr defaults. `from_svgd_call` (`svgd_config.py:652`) needs
   `observed_data` and derives `graph_was_dph` (`:759`) and
   `effective_weight_mode` (`:761-765`: the svgd kwargs `weight_formula`,
   then `callback`, then `getattr(graph, '_weight_mode', 'linear')`).
   `probability_matching` branches on `graph._joint_prob_base_graph_indexer`
   (`probability_matching.py:320`). `method_of_moments` picks
   `pmf_and_moments_from_graph_multivariate` or `pmf_and_moments_from_graph`
   by `rewards.ndim` and passes `use_ffi` and `discrete`
   (`method_of_moments.py:396-420`). `svgd.py:1861` reads
   `_joint_prob_base_graph_indexer` too.
7. **The D17 oracle's reach.** `trace_elimination.py` refuses cyclic
   graphs and formula mode (master plan R12'), so phase 1 pins the cyclic
   and formula elimination cells itself.
8. **What can change a read-out besides the code:** `PHASIC_DYN_ORDERING`
   (elimination order); `PHASIC_HIERAR_ELIMINATION` and
   `PHASIC_MAX_PARALLEL_SCCS` (route, composer fan-out); `PHASIC_FORCE_MPFR`,
   `PHASIC_CONDITION_THRESHOLD`, `PHASIC_MPFR_BITS` (the MPFR switch above
   condition 1e12, `phasic.c:10324-10335`); `PHASIC_REWARD_COMPUTE_CACHE`,
   `PHASIC_CACHE_DIR` (disk tape reuse); `OMP_NUM_THREADS` (the composer's
   thread count, `scc_compose.c:539`); the CPU (numpy's SIMD kernels, XLA's
   target ISA, glibc libm's ifunc variants) and the libm itself.
9. **Benchmarks.** The 0b protocol (`core-ssot-p0b-findings.md` §0.6): one
   process per (side, model, size) under runcap; build once, 5 timed
   repetitions on fresh clones, median; interleaved reruns (3 x 9) when a
   pair exceeds 5%. Its `bench.py` was never committed.
10. **Sanitizers.** `scripts/asan/build_cpp_api_asan.sh` (0c): standalone
    ASan + UBSan build of the C++ API, without OpenMP and MPFR. No
    sanitizer build of the extension, no CI sanitizer job. The cluster
    image (Ubuntu noble, clang-18) has libtsan but no libomp or Archer, and
    conda is not reachable from the box (PyPI only), so a TSan run with
    OpenMP cannot be done on the cluster (round 1). GitHub's Ubuntu runners
    can install `libomp-dev`, which ships Archer.
11. **pmf_from_cpp tests today.** `test_jit_source_rule.py` (0c), plus uses
    in `test_gate_ffi_vs_pybind.py`, `test_fd_domain_steps.py`,
    `_fd_golden_cells.py`. No value comparison with an equivalent Python
    model across sizes; no cost baseline.
12. **API pins missing today.** `Graph` pickling raising `TypeError` (no
    test asserts it); `Graph(g)` wrap semantics (only one consequence is
    tested: a formula graph is refused through a wrap,
    `test_theta_layout.py:93-98`); literal graph-cache key values
    (`test_graph_cache_key.py` tests hit/miss within one run only); the
    callback-mode graph-cache round trip that raises (master plan §1,
    `__init__.py:4045` at `256c788a`; Batch 0 checks whether a test
    exists).
13. **macOS native tests.** CTest `test_c` fails on macOS today (OI-141).
14. **cppimport modules and their flags.** Test modules:
    `tests/pytest/_cpp_add_epoch_fixture.cpp:200`,
    `_cpp_api_cases_fixture.cpp:36`, `_cpp_from_callback_fixture.cpp`, each
    `cfg["extra_compile_args"] += ["-std=c++17"]`. Docs modules:
    `docs/pages/tutorial/cpp_callback_construction.cpp:113` sets
    `-std=c++17`; `cpp_state_spaces.cpp` sets none (`:85-124`). Other
    compile commands: the standalone docs example
    `coalescent_from_callback.cpp` (documented command `:20-36`), the Rcpp
    example `docs/pages/popgen/coalescent_with_freqbins.cpp` (R's flags),
    `scripts/asan/build_cpp_api_asan.sh`.
15. **The per-transition Python wrapper** is at `__init__.py:~1525`
    (prints at `:1546`, `:1552`).

## 3. Goal and definition of done

Phase 1 is done when, on master after its merge:

1. **§3 re-checked:** a findings table lists every master-plan §3 row with
   today's line references and any row whose facts changed since
   `256c788a`; §3's header moves to the new commit.
2. **D15 applied** (§4.1) with its exception record: the x86_64 fixture
   and disassembly diffs empty; the arm64 fixture diffs and benchmark
   recorded.
3. **The existing arm64 records re-captured** after D15 and Linux records
   added (D-7), so OI-128's xfails become real gates.
4. **Orphans decided** (D-1) and done.
5. **Frozen gates exist and pass** in their reference environments:
   refusal matrix (§4.3), routing gate (§4.4), golden elimination fixtures
   (§4.5), golden fixtures for phases 2-4 (§4.6), corpus axes (§4.7), API
   pins (§4.8).
6. **Baselines recorded** after D15: benchmark per family (§4.9), codec
   latency (§4.10), `pmf_from_cpp` (§4.11).
7. **CI:** an arm64 job; the x86 jobs; one ASan/UBSan and one TSan job
   (§4.12), with the policy of D-5.
8. **Platforms recorded** (§4.13).
9. Records: master plan §5 row 1 and §3 header; OPEN-ITEMS (OI-065,
   OI-128, new rows); CLAUDE.md (fixtures, baselines, how to regenerate);
   findings file; the notebook list.

## 4. The work

### 4.0 Fixture rules (all bitwise fixtures of §4.5, §4.6 and D-7)

- **Environment, fixed by the generator AND the test:** every `PHASIC_*`
  variable is cleared, `PHASIC_CACHE_DIR` points to a fresh directory,
  `OMP_NUM_THREADS` is set explicitly (1 and 4, two runs, see
  determinism), JAX's x64 mode as phasic sets it. The SCC/hierarchical
  route is selected with `PHASIC_HIERAR_ELIMINATION=1` for the cells that
  name it and unset otherwise. The record stores, per cell, whether the
  MPFR path was taken (read from phasic's log or a counter; Batch 0
  finds the cheapest reliable signal); at least one cell is deliberately
  above condition 1e12.
- **Value classes:** each recorded value is tagged
  - `C`: computed entirely in phasic's C/C++ without libm calls
    (elimination arithmetic, tape replay);
  - `C+libm`: phasic C/C++ calling libm (exp, log, pow; e.g. the
    uniformized pdf);
  - `numpy` / `jax`: computed or reduced in numpy or XLA (e.g. the D17
    oracle's `evaluate_trace` in log mode, the FFI forward through XLA).
  Batch 0 assigns the class per read-out by reading the code path.
- **Reference environments and keys:** each fixture file is keyed by
  `<os>-<arch>` and records the environment fingerprint it was generated
  in: compiler and version, OS and libc version, numpy and jaxlib
  versions, CPU model and the flags `fma`, `avx2`, `avx512f` (x86) or the
  CPU name (arm64). The reference environments are: `linux-x86_64` = a
  cluster gen5 node (where every gate runs); `darwin-arm64` = the GitHub
  `macos-14` runner, generated by a workflow dispatch (D-4).
- **Comparison:** in a matching fingerprint every class is compared
  bitwise (`float.hex`). In a non-matching environment (e.g. the
  `ubuntu-latest` fleet, the user's laptop), `C` values are still compared
  bitwise (same arch, no libm, same D15 flags), and `C+libm`, `numpy`,
  `jax` values are compared at the tolerance of D-4, with the mismatch
  named in the test output (never a silent skip).
- **No fixture for this platform** (e.g. Linux aarch64, Windows): the test
  fails in CI by default and is skipped only where the CI job sets
  `PHASIC_GOLDEN_ALLOW_MISSING=1` explicitly; the skip reason names the
  platform.
- **Determinism:** each generator is run twice in separate jobs, on
  different nodes and with `OMP_NUM_THREADS` 1 and 4; the two outputs
  must be byte-identical before a fixture is committed.
- **Mutation check:** each golden test is shown to fail when one value of
  its fixture is changed by one ulp.
- **Heap perturbation:** every golden test runs under
  `tests/pytest/_heap_perturb.py` as the R14 gate does.
- **Known defects:** a value known to be wrong (an OI row) is marked with
  its OI number in the fixture, so a later fix is a listed change.
- **Location:** generators are importable modules under `tests/pytest/`
  (leading underscore, not collected) with a `main()`; a thin CLI in
  `scripts/fixtures/` calls them. Nothing new goes under `scripts/gate/`
  (it would change the gate tools hash).

### 4.1 D15: `-ffp-contract=off`

- **CMake:** before the first target (`CMakeLists.txt:30`):
  `add_compile_options($<$<COMPILE_LANG_AND_ID:C,GNU,Clang,AppleClang>:-ffp-contract=off>
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-ffp-contract=off>)`.
  It reaches `libphasic`, `libphasiccpp`, the `pybind11_add_module`
  target (`:311`) and the test executables; the coverage target's `-O0`
  does not conflict (round 1). The `test-cpp` / `coverage-cpp` tasks
  configure without a build type (`-O0`); noted, not changed.
- **MSVC:** Batch 0 reads the documentation for the toolset the wheels
  use: `/fp:precise` (the default) does not contract on VS2022, and x64
  without `/arch:AVX2` has no FMA; `/fp:contract-` is added only if the
  flag exists and the default contracts. The Windows wheel is not tested
  (§4.13).
- **JIT:** `_jit_commands` adds `-ffp-contract=off` to both lists.
- **cppimport modules:** the three test modules get the flag in their
  `extra_compile_args`; the two docs modules per D-2.
- **Not changed, recorded:** the Rcpp example (R's flags), the standalone
  docs example's documented command (`coalescent_from_callback.cpp:20-36`;
  listed for the user under D-2), the ASan script (gets the flag, it is a
  gate tool), the dead `load_cpp_builder` command (phase 12).
- **Verification, x86_64:** the `.text` disassembly of
  `phasic_pybind*.so` before and after is identical apart from addresses
  and build ids (compared after `objdump -d --no-addresses` or by
  section hash, Batch 0 picks the method on two identical builds first);
  the FMA count stays 0; every golden generator (built in Batch 1, before
  the flip) produces byte-identical output before and after.
- **Verification, arm64:** the count of `fmadd|fmsub|fnmadd|fnmsub|fmla|
  fmls` instructions before and after, attributed to functions; after the
  flip the only ones left are explicit intrinsics (listed by function);
  the golden generators' diffs before/after on the reference
  `darwin-arm64` environment, recorded per value in ulp: that diff IS the
  D15 exception record.
- **Benchmark:** §4.9 before and after, on x86_64 (expected unchanged) and
  arm64 (D-3).

### 4.2 Orphan libraries (D-1)

Recommended (a)+(c): an option `PHASIC_INSTALL_C_LIBS` (default OFF)
guards the four `install(...)` calls at `CMakeLists.txt:48-54`, `:74-80`;
`libphasic` and `libphasiccpp` become `EXCLUDE_FROM_ALL` unless
`PHASIC_BUILD_TESTS` or `PHASIC_INSTALL_C_LIBS` is on (saves two of the
three `phasic.c` compiles per install). `phasic/include/{c,cpp,jit}` and
the installed `phasiccpp.cpp` are untouched. Test: after `install-dev`,
`importlib.metadata.files('phasic')` has no top-level `lib/liblibphasic*`
or `include/phasic*.h`, and `phasic/include/{c,cpp,jit}` are complete.
The release and conda workflows are checked in Batch 0 for anything that
packages `lib/` or depends on the two targets; CTest in CI still builds
them (it sets `PHASIC_BUILD_TESTS=ON`).

### 4.3 Refusal-matrix fixture

- **Generator:** `tests/pytest/_refusal_matrix.py` (CLI
  `scripts/fixtures/refusal_matrix.py`), extending Plan A's g1 and g2
  build functions (imported, not copied). One process per cell under
  runcap.
- **Sites, by name:** Plan A's g1 sites (`pfg`, `pam_ffi`, `pam_pybind`,
  `pam_pybind_rw1d`, `multivar_rw2d`, `cdf_zero`, `rvp`,
  `moments_from_graph`, `pmf_from_cpp`), g2 sites (`jix_fd`,
  `jix_hostfwd`, `dcjp`, `dc_exp`, `dc_noexp`, `dc_gran`, `dc_efg`), and
  `load_cpp_builder`.
- **Axes:** weight mode {linear, log, formula lin / div / sqrt, callback
  lin / sqrt} x graph kind {continuous, native DPH, was_dph, joint, epoch}
  x rewards {none, 1-D, 2-D} x site x probe {-1e-12, -1e-9, -5e-8, -1e-7,
  0}, restricted to the (site, kind, rewards) combinations a site accepts
  as input. A cell that cannot be built records the build's exception
  type and normalised message as its outcome.
- **Outcome per cell:** one of `raise:<ExceptionType>:<normalised
  message>`, `ok-finite`, `ok-nan`, `ok-inf`. Normalisation replaces
  numbers that are probe values or platform-dependent, temporary paths
  (the JIT's `mkdtemp` directories), and hexadecimal addresses by fixed
  tokens; the rules are listed in the generator and unit-tested.
  `load_cpp_builder` records `raise:NotImplementedError:<the 0d message>`.
- **Mapping to Plan A:** "refuses" = any `raise:` outcome; "accepts" =
  `ok-*`. Plan A's N columns are the probes -1e-12 .. -1e-7 (same values);
  Plan A's P0 column is the forward at slot value 0, which equals this
  matrix's probe 0. The agreement test compares, on every overlapping
  (site, mode, kind, rewards) cell, Plan A's N and P0 refuse/accept with
  this matrix's, for g1 and g2, against the committed Plan A jsonl files.
  A disagreement fails the test (it would mean today's code no longer
  matches Plan A's record).
- **Fixture and test:** `tests/pytest/data/refusal_matrix.json`;
  `tests/pytest/test_gate_refusal_matrix.py` rebuilds in-process a subset
  (every distinct outcome at least once, every site at least once) on
  every run, and the full matrix under the `slow` marker. Refusals are not
  numeric: one record for all platforms; a platform difference in an
  outcome is a finding.

### 4.4 Routing-gate baseline

- **Corpus:** one graph per kind (standard continuous, native DPH, was_dph
  from `discretize()`, joint_prob, joint_stop_prob, epoch/daisy) and per
  buildable weight mode; `Graph(g)` wraps of each; a cppimport-built graph
  (the module of `test_cpp_from_callback.py`).
- **Recorded per graph:**
  - `_classify_graph_kind(g)`;
  - `from_svgd_call(...)` called with fixed `observed_data` of the right
    shape for the kind, and with each of: no extra kwargs,
    `weight_formula=` given, `callback=` given; the fields `graph_kind`,
    `is_discrete`, `graph_was_dph`, `effective_weight_mode`;
  - `probability_matching` and `method_of_moments` with fixed data and
    rewards {none, 1-D, 2-D}: which `Graph` classmethod each calls and with
    which routing kwargs (`use_ffi`, `discrete`, rewards shape), captured
    by a spy that raises after recording, so no fit runs;
  - the `svgd.py:1861` branch outcome (by the same spy technique on the
    joint path).
- **Fixture and test:** `tests/pytest/data/routing_gate.json`,
  `tests/pytest/test_gate_routing.py`; an ordinary suite test, so every
  gate after phase 1 runs it.

### 4.5 Golden elimination fixtures: the cyclic and formula cells

- **Cells:** cyclic graphs (two_island at ~20 and ~1k vertices; a two-locus
  ARG at ~20 and ~1k; a reward-transformed cyclic graph) x weight mode
  {linear, log, formula} x {continuous, native DPH where buildable} x route
  {plain, SCC/hierarchical}; acyclic formula-mode graphs (the oracle also
  refuses formula mode); one cell above condition 1e12 (MPFR).
- **Recorded:** `expected_waiting_time`, `moments(k)` k = 1..4,
  `variance`, `expected_sojourn_time`, the parameterized replay after
  `update_weights` at two thetas, the FFI forward at the same thetas, the
  tape length, the MPFR flag; each value with its class (§4.0).
- **Files:** `tests/pytest/_golden_elimination.py`,
  `tests/pytest/data/golden_elimination_<os>-<arch>.json`,
  `tests/pytest/test_gate_golden_elimination.py`; rules of §4.0.

### 4.6 Golden fixtures for phases 2-4

- **Phase 2 (trace deletion):** a record of the public names phase 2
  removes, with their current behaviour where cheap
  (`get_all_cache_stats()` keys, `print_trace_cache_info()` output
  shape); the D17 oracle's results on its acyclic corpus (linear and log,
  continuous and discrete) as tagged values (log mode is `numpy`), so
  phase 2 shows the oracle computes the same after its move.
- **Phase 3 (construction):** for the four pybind builders and
  `phasic::Graph::from_callback` / `extend` (through the test cppimport
  module): the serialized graph (keys, dtypes, edge order) of a corpus of
  callbacks including parameterized IPV edges, zero-probability IPV
  entries and numpy-state callbacks; a callback that raises (type and
  message); the three IPV validations' errors; the per-transition
  wrapper's behaviour (`__init__.py:~1525`: its `assert` validation and
  the prints at `:1546`, `:1552`).
- **Phase 4 (moments, variance, covariance, discreteness):** on a corpus
  spanning continuous, native DPH and was_dph, rewards none / 1-D / 2-D,
  per ROUTE: pybind (`_moments`, `_variance`, `_covariance`, discrete
  forms), FFI / GraphBuilder, Python `_continuous_to_discrete_moments`,
  `phasic::Graph::moments` / variance through a C++ test module,
  generated-C++ `moments_from_graph`, and the constant `pmf_from_graph`
  (`pmf_from_cpp` route); `moments(k)` up to k = 25 (the k >= 13 and
  k >= 21 gates), `expectation` on a discretized graph (OI-078), matrix
  export, and the discrete refusals' types and messages.
- **Files:** `_golden_p{2,3,4}.py`, `data/golden_p{2,3,4}_<os>-<arch>.json`,
  `test_gate_golden_p{2,3,4}.py`; rules of §4.0 (incl. heap perturbation).

### 4.7 Corpus axes (OI-065)

- `tests/pytest/data/corpus_axes.json`: the cells of weight mode {linear,
  log, formula, callback} x graph kind {continuous, native DPH, was_dph,
  joint, epoch} x rewards {none, 1-D, 2-D} x {exposure, no exposure} x
  {plain, SCC/hierarchical}; each cell names the fixtures covering it, or a
  waiver with its reason.
- `tests/pytest/test_gate_corpus_axes.py` asserts every cell is covered or
  waived and every named fixture exists.
- OI-065's July gaps (ctypes-JIT paths, multivariate PMF, discrete and
  cyclic cross-path, CDF/sojourn/Laplace, SCC numeric equivalence, sizes
  above 7 vertices, gradient equivalence) are each mapped to a cell, a
  fixture or a waiver. **The waiver list goes to the user at Batch 2's
  gate (D-9)**; OI-065 closes or narrows only on that answer.
- Branch coverage (master plan §4) is per phase on the Python being
  replaced; phase 1 commits the command (coverage restricted to named
  modules, run as a cluster job) and records it for the phase-2..4 targets
  as a baseline, with no waivers.

### 4.8 API pins (done-criterion 2)

- `Graph` pickling raises `TypeError: cannot pickle 'Graph' object`.
- `Graph(g)` wrap semantics, directly: for every graph of the routing
  corpus, each attribute the inference layer reads (§4.4), on the wrap and
  on the source, after the wrap and after an assignment on either.
- Graph-cache keys: literal hex digests for a corpus (plain callbacks,
  closures, callbacks with kwargs, indexer layouts, parameterized and
  constant) in `data/graph_cache_keys.json`, keyed by `<os>-<arch>` only if
  Batch 0 finds a platform dependence.
- The callback-mode graph-cache round trip raising (Batch 0 checks for an
  existing test; one is added if missing).
- Warnings: the `DeprecationWarning`s and `UserWarning`s the public API
  emits today (a census in Batch 0 by grep of `warnings.warn`), each
  triggered once with its category and message pinned.
- Pickle round trips of `StateIndexer`, its parts and the SVGD/MCMC result
  objects, plus loading of pickles committed now (old-pickle loading).

### 4.9 Benchmark protocol and baseline

- **Tool (Batch 0, before any measurement):** `scripts/bench/bench.py`
  and `scripts/bench/compare.py` (outside `scripts/gate`). Per (model,
  size): build once, then N timed repetitions on fresh clones; records
  elimination time, tape length, peak RSS, time per SVGD iteration through
  the FFI, construction time, the node name and CPU model; JSON lines out.
  `compare.py` applies the 5% rule to medians. Its self-test: a build
  slowed by a deliberate sleep in one measured section is flagged.
- **Pairs run interleaved in one job:** for a before/after comparison the
  job holds both installed trees (two worktrees) and alternates A, B, A,
  B ... for N = 5 each (9 for a rerun), so both sides share node, CPU and
  load. A job runs one (model, size); Batch 0 measures the largest pair's
  duration and splits a pair over jobs only if it cannot fit 2 h (then
  each job is itself interleaved, and the medians are pooled).
- **Families (master plan §4):** coalescent ~60k and ~200k; two_island
  ~20k; two-locus as large as the cap allows; joint_prob_graph
  construction and SVGD iteration at ~45k and ~600k or as large as the cap
  allows (discrete); an epoch (daisy) model with exposure; a formula-mode
  model; construction at 60k and 600k states.
- **Where:** D-3. An A/A run first (Batch 0) gives the noise floor; if the
  A/A spread of medians exceeds 2%, every comparison uses the 3 x 9
  interleaved form.

### 4.10 Codec latency baseline

A committed script `scripts/bench/codec_latency.py` with a pinned model
(a two-locus `StateIndexer` layout and its callback, sized to 60k and
600k states): total build time; time in the codec measured by a counting
wrapper around each scalar `StateIndexer` call the callback makes
(`props_to_index`, `index_to_props` and any other it uses), not by
cProfile; per-call latency. Protocol §4.9. The phase-6 gate is relative to
it.

### 4.11 `pmf_from_cpp`

- **Tests:** values against the equivalent Python-built model (same
  states, same rates) for a constant and a parameterized model, continuous
  and discrete, at ~20 and ~1k vertices. Bitwise where both routes share
  the arithmetic; otherwise at a tolerance listed per read-out with its
  source (the JIT copy has no MPFR and no OpenMP), each tolerance a user
  decision (D-8). Refusals are in §4.3.
- **Baseline:** cold compile time, first-call and steady per-call time,
  peak RSS, at ~1k, ~20k and ~60k vertices; protocol §4.9.
- `load_cpp_builder`: recorded as raising `NotImplementedError` (0d test).

### 4.12 CI

- **arm64:** a `macos-14` job in `native-tests.yml`: pixi build; OpenMP
  from the conda-forge `llvm-openmp` package in the pixi environment if it
  is declared, otherwise the job records that the build has no OpenMP
  (Batch 0 checks `pixi.toml`/`pyproject.toml` for the macOS deps); runs
  the `test_gate_*` files, `-m equivalence`, `test_jit_source_rule.py` and
  the cppimport tests (phase 3's G6 gate needs `pmf_from_cpp` to compile
  on macOS), and CTest with `test_c` expected to fail (OI-141) until it is
  fixed. A `workflow_dispatch` input `generate_golden=1` makes it run the
  generators and upload the `darwin-arm64` fixtures as an artifact (D-4).
- **x86_64:** the existing jobs run the new tests as part of the suite;
  their fixture comparisons follow §4.0 (non-matching fingerprint).
- **ASan/UBSan:** a Linux job building the extension with
  `-fsanitize=address,undefined -fno-omit-frame-pointer` (CMake option,
  default OFF), the ASan runtime preloaded, a named subset of pytest files
  (builders, elimination, FFI handlers, serialize, thread-local teardown),
  `detect_leaks=0`. Batch 0 probes feasibility on the cluster (an
  ASan-preloaded interpreter importing phasic and jax, running one FFI
  call).
- **TSan:** on GitHub only (fact 10): a Linux job with clang and
  `libomp-dev` (Archer), building `libphasic` with `-fsanitize=thread` and
  a new small C driver (`tests/cpp/tsan_compose.c`) that runs the SCC
  composer and a batched evaluation with OMP threads > 1. The driver is
  new scope, about 100 lines. If Archer cannot be made to work, the job
  runs with OpenMP disabled (`PHASIC_HAVE_OPENMP` off) and says so in its
  name.
- **Policy:** D-5.

### 4.13 Supported platforms

Recorded in README and the master plan: Linux x86_64 and macOS arm64
supported and tested; Linux aarch64 wheels built (QEMU, GCC, not tested;
their FMA count recorded from a CI artifact if the user provides one);
Windows wheels built, core API only: the JIT routes (`pmf_from_cpp`,
`moments_from_graph`) assume `/tmp`, `g++`/`cc` and POSIX `mmap` and are
unsupported there (D-6). The user confirms from the last release run that
Windows wheels build and publish.

### 4.14 Notebooks

The notebook scan (`scripts/nbscan.py`) runs in Batch 0 for the phase's
changes: D15 changes arm64 digits of every elimination read-out, so the
list is "all notebooks with stored numeric outputs computed on arm64"
(the scan reports them); D-2 (b) touches the two docs cppimport modules
used by `docs/pages/tutorial/state-space.ipynb` (cells 47-51, 56-57). The
list is shipped in §9 and handed to the user; Batch 5 runs the
memory-capped execute-smoke of `state-space.ipynb` and of the notebooks
the scan lists as executing native code, on read-only copies.

## 5. Decisions for the user

- **D-1. Orphan installed libraries.** (a) Stop installing them, behind
  an option. (b) Keep installing and document them for C++ users. (c) In
  addition to (a): build them only for the native tests
  (`EXCLUDE_FROM_ALL`), saving two `phasic.c` compiles per install.
  **Recommended: (a) + (c).**
- **D-2. Docs-side C++.** (a) Leave the docs cppimport modules unchanged
  (their digits can then differ from the extension's on arm64). (b) Add
  `-ffp-contract=off` to the two docs cppimport modules (they share graphs
  with the extension, D20); list the standalone example's documented
  command and the Rcpp example for the user. **Recommended: (b).**
- **D-3. Benchmark protocol and place (a change to master plan §4's
  "fixed machine, no other heavy process").** (a) x86_64 baselines on
  cluster gen5 nodes in non-exclusive jobs (whole nodes are excluded by
  the cost rule), each comparison interleaved in one job on one node, node
  and CPU recorded, A/A-calibrated; arm64 only for D15's before/after, on
  the laptop by the user (same interleaving, commands in §6). (b)
  Everything on the laptop. **Recommended: (a)**, and the master plan §4
  wording amended accordingly.
- **D-4. Fixture platforms and tolerance.** (a) As §4.0: per-`<os>-<arch>`
  files with an environment fingerprint; `darwin-arm64` generated by a CI
  `macos-14` dispatch; in a non-matching environment `C` values bitwise
  and `C+libm` / `numpy` / `jax` values at rtol 1e-13 (listed sources:
  libm variants and SIMD kernels). (b) The same, with arm64 generated on
  the laptop. (c) One x86_64 file only, arm64 at a tolerance.
  **Recommended: (a).** The 1e-13 bound is a proposal; Batch 1's
  laptop-vs-runner and cluster-vs-ubuntu comparisons measure the real
  spread first, and the bound is confirmed with the user at Batch 1's gate.
- **D-5. CI policy.** The arm64 job runs on every PR (gates only, not the
  suite; macOS minutes cost about 10x). ASan/UBSan and TSan run on push
  to master and on dispatch. A sanitizer job that finds pre-existing
  defects is marked `continue-on-error` with the findings as OI rows,
  until fixed. **Recommended** as stated; alternative: all three on every
  PR, and no `continue-on-error`.
- **D-6. Windows.** (a) Record as core-only and keep building wheels.
  (b) Stop building Windows wheels. **Recommended: (a).**
- **D-7. The existing arm64 records and OI-128.** After D15:
  (a) re-capture `fd_domain_steps_golden.json` and `discretize_pins.json`
  in the `darwin-arm64` reference environment, add `linux-x86_64` records
  for both, and convert both tests to the §4.0 rules, closing OI-128 (its
  21 Linux xfails become gates); the arm64 ulp diff joins the D15 record.
  (b) Re-capture the arm64 records only; OI-128 stays open.
  **Recommended: (a).**
- **D-8. `pmf_from_cpp` tolerances** (§4.11): the list, per read-out, with
  the measured difference and its source, comes to the user at Batch 3's
  gate.
- **D-9. Corpus-axis waivers and OI-065** (§4.7): the waiver list comes to
  the user at Batch 2's gate.

## 6. What runs where (commands for the user are written into §9 by the
implementing session when each is due)

- **Cluster (the assistant):** every x86_64 build, fixture generation,
  gate, benchmark and probe, as jobs.
- **Laptop (the user):**
  1. Batch 1, before D15: FMA count on the extension
     (`objdump -d <so> | grep -cE '\s(fmadd|fmsub|fnmadd|fnmsub|fmla|fmls)\s'`
     plus a per-function listing); the suite on the base and the fixture
     generators (for the D-4 spread measurement).
  2. Batch 2, after D15: the same FMA count; the suite; the D15
     benchmark pairs (`scripts/bench/bench.py --pair <before-tree>
     <after-tree> ...`, exact lines in §9).
- **GitHub (the user dispatches, reports or hands over the artifacts):**
  the `macos-14` golden generation (before and after D15); the new jobs;
  the Linux CI run on the merge candidate.

## 7. Batches

**Gating:** every cluster gate uses master's `scripts/gate` (the tools of
the stored base, `~/phasic/.gate_a2_base_cd3ffe72/base`) and setup A,
declaring new test files with `--new-file`. Because phase 1's x86_64 code
change (D15) is expected to change no bits, the master base serves every
batch; if a batch's x86 diff is not empty, the gate becomes setup B
against master.

### Batch 0: inventory, tools, de-risk (no change to `src/`)

1. Re-check §3 of the master plan on master; findings table.
2. Re-read §2's references; list every committed bitwise record
   (grep for `hex()`, `fromhex` and `"platform"` under `tests/`), every
   cppimport module and compile command with its flags, the release and
   conda workflows' use of `lib/`, the macOS OpenMP dependency, the
   `warnings.warn` census, the callback-mode cache round-trip test.
3. MSVC `/fp` facts (documentation).
4. Value classes (§4.0) for each planned read-out, by reading the paths;
   the MPFR signal.
5. `scripts/bench/` committed with its self-test; the A/A run on the
   cluster (one family); the duration of the largest pair.
6. ASan feasibility probe on the cluster; disassembly comparison method
   checked on two identical builds.
7. Refusal-matrix enumeration: buildable cells, full-matrix run time.
8. Notebook scan (§4.14).
- **Gate:** findings written in §9; each probe decides its item, or comes
  to the user if it changes the plan.

### Batch 1: frozen gates and fixtures, on today's code

1. The generators and tests of §4.3-§4.8 (refusal matrix, routing gate,
   golden elimination, golden p2-p4, corpus axes, API pins).
2. `linux-x86_64` fixtures generated on the cluster (twice, §4.0
   determinism); `darwin-arm64` fixtures from the CI dispatch (user), the
   laptop's run for the spread measurement (user).
3. Mutation checks; heap-perturbation runs.
- **Gate:** cluster suite gate (setup A, new files declared) shows only
  new passing tests; every new test passes in its reference environments;
  the measured cross-environment spread is shown to the user with the
  D-4 tolerance for confirmation.

### Batch 2: D15 and the orphan libraries

1. Before: x86 disassembly and FMA count; the user's arm64 FMA count and
   suite run (§6).
2. D15 (CMake, `_jit_commands`, test cppimport modules, the ASan script,
   D-2); D-1.
3. After: x86 disassembly identical, FMA 0; every generator re-run on the
   cluster, output byte-identical to Batch 1's; arm64 generators re-run by
   the CI dispatch, the ulp diff recorded (the D15 exception record); the
   user's arm64 FMA count and suite.
4. D-7: the existing arm64 records re-captured, Linux records added, both
   tests on the §4.0 rules.
5. Benchmark pairs before/after (x86 on the cluster; arm64 by the user).
- **Gate:** cluster suite gate with no outcome change except D-7's
  converted xfails (listed); the arm64 suite changes are only those the
  D15 record explains; the benchmark within 5% or the difference listed in
  the exception for the user.

### Batch 3: baselines

1. The family baseline (§4.9) on the post-D15 code.
2. Codec latency (§4.10); `pmf_from_cpp` tests and baseline (§4.11).
- **Gate:** raw records and tables committed; D-8 list to the user.

### Batch 4: CI and platforms

1. The arm64, ASan/UBSan and TSan jobs (§4.12); the TSan driver.
2. Platforms record (§4.13).
- **Gate:** the user dispatches; every job green, or per D-5.

### Batch 5: records, final gates, review, merge

1. Records: master plan §5 row 1, §3 header and the §4 benchmark wording
   (D-3); OPEN-ITEMS (OI-065 per D-9, OI-128 per D-7, new rows); CLAUDE.md
   (fixtures, baselines, how to regenerate); findings.
2. Final gates on the merge candidate: cluster suite gate (setup A against
   the master base, or B if any x86 diff); a Linux CI run (user); the
   notebook execute-smoke (§4.14).
3. Adversarial implementation review; its findings folded in.
4. Merge on the user's word, `--no-ff`; afterwards a new stored base.

## 8. Risks

- **Fixtures pin wrong behaviour.** By design; known defects are marked
  with their OI number (§4.0).
- **Environment drift breaks bitwise fixtures** (a new runner CPU, a numpy
  update). The fingerprint makes the cause visible; `C` values stay
  bitwise; the rest falls back to the D-4 tolerance, never silently.
- **Scope.** Phase 1 is wide; every batch is useful alone, and the master
  plan's stop-point rule ("fixes and gates only") holds after any batch.
- **Sanitizer jobs that never go green** (JAX under ASan). Batch 0 probes
  first; D-5's policy covers pre-existing findings.
- **Benchmark noise on shared nodes.** Interleaved pairs in one job and
  the A/A floor (§4.9).
- **The laptop and CI dependence.** Batches 1, 2 and 4 wait on the user
  for arm64 and GitHub steps; the cluster work of a batch runs first so
  that each hand-off is one list.

## 9. Findings

(empty; Batch 0 starts here)

## 10. Review dispositions

### Round 1 (Opus, adversarial, read-only, v1 at `788f0736`): CHANGES REQUIRED

1 blocker, 11 majors, ~20 minors. All folded into v2:

- **B1** D15 breaks the existing arm64 records (`fd_domain_steps_golden.json`,
  `discretize_pins.json`), and OI-128 was narrowed silently → fact 4, D-7,
  Batch 2 step 4, done-item 3.
- **M1** bench tool used before it existed → Batch 0 step 5.
- **M2** D15's size unmeasurable → generators in Batch 1 (before the flip),
  byte-diff after; x86 disassembly comparison (§4.1).
- **M3** `linux-x86_64` not a stable key (AVX-512 cluster vs CI fleet,
  numpy/XLA/libm variants) → value classes and fingerprints (§4.0).
- **M4** no arm64 reference environment → `macos-14` dispatch (§4.0, D-4).
- **M5** cache keys, warnings, callback-mode round trip not pinned → §4.8.
- **M6** Batch 5 had no final gate, CI run or notebook smoke → Batch 5
  step 2, §4.14.
- **M7** refusal outcomes and sites vague; g2 missing; P0/probe-0 → §4.3.
- **M8** TSan fallback backwards → GitHub only, driver in scope (§4.12).
- **M9** benchmark protocol change not a user decision; interleaving and
  job-length fit → D-3, §4.9.
- **M10** fixture environment not pinned (PHASIC_*, threads, MPFR) → §4.0.
- **M11** `pmf_from_cpp` tolerances set silently → D-8.
- Minors: fact corrections (libphasiccpp at `:524`, `_jit_key` at `:756`,
  the docs module flags, the wrapper at `:~1525`, the dead
  `load_cpp_builder` command); D15 mechanism notes (Eigen NEON intrinsics,
  arm64 regex, aarch64 wheels with GCC, MSVC, `-O0` test tasks); gate
  tools hash and the stored base (§7 "Gating", generators outside
  `scripts/gate`); arm64 job details (OI-141, `test_jit_source_rule.py`,
  OpenMP); routing-gate call arguments and `svgd.py:1861`; phase-4 routes
  named; heap perturbation for p2-p4; missing-fixture behaviour;
  determinism on another node; waivers to the user (D-9); D-1 option (c);
  Windows confirmation; §6 commands; codec script and counting wrapper;
  CI allowed-to-fail as policy (D-5).
