# Refactor phase 1: inventory, gates, baselines

**Status: v3, 2026-12-14. Round 1 (v1 `788f0736`): CHANGES REQUIRED, 1
blocker, 11 majors. Round 2 (v2 `40168da4`): CHANGES REQUIRED, 1 blocker, 7
majors. Both folded in (§10). Draft for round 3; not signed off. No code
changed.**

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
> then the master plan's §1, §2 D15-D20, §3, §4, and §5 rows 1-4, 6 and 12,
> which define what the phase-1 fixtures must hold). The session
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
   - `test_gate_discretize_cpp.py` imports `REC, _json, _same,
     case_params` from the pins test (`:19`) and inherits its Linux strict
     xfails through `case_params`; the generator is `_discretize_pins.py`.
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
   - Plan A probes a theta SLOT (slot 1, plus slot 2 for was_dph,
     `g1_refusal_grid.py:185`) from a base theta; it records `pmf_from_cpp`
     under mode `"cpp"` (`:172`); rewards are part of the site name
     (`pam_pybind_rw1d`, `multivar_rw2d`; `cdf_zero` always with rewards,
     `:93-113`); per row it records the predicted flag `pred_refuse`.
   - Its jsonl files were committed at `ff049679`. 0c compared base vs tip,
     not against the committed files, and 0d's OI-152 fix changed the
     batch checks behind the `dc_*` sites.
   - `common.py` sets `warnings.filterwarnings("ignore")` and
     `set_log_level("ERROR")` at import (`:7`, `:14`).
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
8. **What can change a read-out besides the code** (environment variables
   read in `src/`, grep, round 2): `PHASIC_DYN_ORDERING`
   (elimination order); `PHASIC_HIERAR_ELIMINATION` and
   `PHASIC_MAX_PARALLEL_SCCS` (route, composer fan-out); `PHASIC_FORCE_MPFR`,
   `PHASIC_CONDITION_THRESHOLD`, `PHASIC_MPFR_BITS` (the MPFR switch above
   condition 1e12, `phasic.c:10324-10335`); `PHASIC_REWARD_COMPUTE_CACHE`,
   `PHASIC_CACHE_DIR` (disk tape reuse); `OMP_NUM_THREADS` (the composer's
   thread count, `scc_compose.c:539`); `PHASIC_SOJOURN_FORWARD`
   (`phasic.c:10486`), `PHASIC_USE_MPFR_LEGACY` (`:10361`),
   `PHASIC_SOURCE_DIR` (JIT sources), `PHASIC_PCG_DISABLE_MMAP`,
   `PHASIC_DISABLE_CACHE`, `PHASIC_DISABLE_GRAPH_CACHE`,
   `PHASIC_COMPILATION_CACHE_DIR`, `PHASIC_MODEL_MEMORY_CACHE_SIZE`,
   `PHASIC_MIN_SCC_SIZE_TO_CACHE`; the build configuration (`HAVE_MPFR`,
   OpenMP on or off, the XLA FFI compiled or the Python-callback fallback,
   `PHASIC_B3_VALIDATORS`); the CPU (numpy's SIMD kernels, glibc libm's ifunc
   variants) and the libm itself. Log mode computes every weight as
   `exp(sum log)` (`phasic.c:5854-5874`) and formula mode calls
   `pow`/`exp`/`log` (`:5310-5313`, `:5511-5531`), so libm enters every
   read-out after `update_weights` in those modes. The FFI forward is
   computed in C++ (GraphBuilder), not by XLA.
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
    `_cpp_api_cases_fixture.cpp:36`, `_cpp_from_callback_fixture.cpp`, and
    the inline template in `test_g5_api_fingerprint.py:76-90` (`:88`), each
    `cfg["extra_compile_args"] += ["-std=c++17"]`. Docs modules:
    `docs/pages/tutorial/cpp_callback_construction.cpp:113` sets
    `-std=c++17`; `cpp_state_spaces.cpp` sets none (`:85-124`). Other
    compile commands: the standalone docs example
    `coalescent_from_callback.cpp` (documented command `:20-36`), the Rcpp
    example `docs/pages/popgen/coalescent_with_freqbins.cpp`, which
    `#include`s `phasic.c` (`:12`) and is compiled with R's flags (master
    D15's approved scope names it), `scripts/asan/build_cpp_api_asan.sh`.
16. **Gate mechanics.** `run_suite.sh:30` runs `-m "not slow"`, so a
    `slow` test never runs in a gate; the per-test timeout is 600 s.
    `native-tests.yml` triggers on pushes to master and `stage*`, on pull
    requests and on dispatch with a `mode` input (`:19-38`). Graph-cache
    keys hash `co_code` and the Python minor version
    (`callback_hash.py:506`, `:808`). `scripts/nbscan.py` matches code cells
    by regex; it does not report stored outputs.
17. **Job budget.** walls allows 20 live jobs and 100 submissions a day;
    one cluster gate is 4 submissions (job arrays) and up to 15 live jobs.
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

- **Environment, fixed by the generator and checked by the test:** the
  generator unsets the variables of fact 8 that can change a value or a
  route, except the ones a cell sets on purpose (`PHASIC_HIERAR_ELIMINATION=1`
  for the cells that name the SCC route; `PHASIC_FORCE_MPFR=1` for the
  MPFR cell), and points `PHASIC_CACHE_DIR` to a fresh directory. The
  test-harness variables (`PHASIC_TEST_SEEDING`, `PHASIC_TEST_SEED_OFFSET`,
  `PHASIC_SCALE_TESTS`, `PHASIC_GOLDEN_ALLOW_MISSING`) are left alone. The
  list is a constant in the generator module, and the test fails if any
  listed variable is set when it runs.
- **Threads:** the generator runs each cell in a subprocess with
  `OMP_NUM_THREADS` fixed (it is read when phasic and OpenMP load, so a
  suite test cannot change it); the determinism check uses 1 and 4. The
  suite test compares under whatever the gate sets (2), so every recorded
  value must be thread-count independent; a cell whose value differs
  between 1 and 4 threads is a finding, not a fixture.
- **MPFR:** each cell records whether the MPFR path ran (Batch 0 finds the
  signal); one cell is forced above condition 1e12.
- **Value class, per (read-out, weight mode, route):**
  - `C`: phasic's C/C++ only, no libm calls on the path (linear-mode
    elimination and tape replay, the GraphBuilder FFI forward in linear
    mode);
  - `C+libm`: phasic's C/C++ with libm on the path (log and formula modes
    after `update_weights`, the uniformized pdf, anything calling
    exp/log/pow);
  - `numpy`: computed or reduced in numpy (e.g. the D17 oracle's
    `evaluate_trace` in log mode).
  Batch 0 builds the class table by reading each path; the table goes to
  the user at Batch 0's gate.
- **Fingerprint:** each file records the build configuration (compiler and
  version, `HAVE_MPFR`, OpenMP, XLA FFI compiled, `PHASIC_B3_VALIDATORS`,
  compile flags), the OS and libc versions, Python, numpy and jaxlib
  versions, and the CPU model with its relevant flags.
- **Reference environments and keys:** files are keyed by `<os>-<arch>`.
  `linux-x86_64` = a cluster gen5 node, where every gate runs.
  `darwin-arm64` = the GitHub `macos-14` runner, generated by a dispatch
  (§4.12, D-4); the user's laptop is not a reference.
- **Comparison:** in the reference environment, every value is compared
  bitwise. Elsewhere: `C` values are compared bitwise only if the build
  configuration and compiler version match the fingerprint; otherwise,
  and for `C+libm` and `numpy`, at the tolerance of D-4, which has a
  relative and an absolute part (the absolute part for structurally zero
  entries, OI-128's ~1e-17 noise). The test output names the mismatching
  fingerprint fields; nothing is skipped silently.
- **No fixture for this platform** (Linux aarch64, Windows): the test fails
  unless `PHASIC_GOLDEN_ALLOW_MISSING=1` is set, which only the CI jobs for
  those platforms would set; the skip names the platform.
- **Determinism:** each generator runs twice, in separate jobs on
  different nodes, with `OMP_NUM_THREADS` 1 and 4. The value sections must
  be byte-identical; the fingerprint and provenance block (host, time,
  commit) is excluded from the comparison.
- **Mutation check:** each golden test fails when one value of its fixture
  is changed by one ulp.
- **Heap perturbation:** every golden test runs under
  `tests/pytest/_heap_perturb.py`, as the R14 gate does.
- **Known defects:** a value known to be wrong (an OI row) carries its OI
  number in the fixture.
- **Location:** generators are modules under `tests/pytest/` (leading
  underscore, not collected) with a `main()`; thin CLIs in
  `scripts/fixtures/`. Nothing new goes under `scripts/gate/` (the gate
  tools hash).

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
- **cppimport modules:** the four test modules (fact 14) get the flag in
  their `extra_compile_args`; the two docs modules per D-2.
- **The Rcpp example** (in D15's approved scope, fact 14): per D-2.
- **Also:** the ASan script gets the flag (a gate tool). Not changed,
  recorded: the standalone docs example's documented command
  (`coalescent_from_callback.cpp:20-36`, listed for the user under D-2),
  the dead `load_cpp_builder` command (phase 12).
- **Verification, x86_64:** the `.text` disassembly of
  `phasic_pybind*.so` before and after is identical apart from addresses
  and build ids (compared after `objdump -d --no-addresses` or by
  section hash, Batch 0 picks the method on two identical builds first);
  the FMA count stays 0; every golden generator (built in Batch 1, before
  the flip) produces byte-identical output before and after.
- **Verification, arm64:** ONE `macos-14` dispatch (§4.12, `mode=golden`
  with `before_ref` and `after_ref`) builds both trees in the same job and
  runs, on each: the count of `fmadd|fmsub|fnmadd|fnmsub|fmla|fmls`
  instructions attributed to functions (after the flip only explicit
  intrinsics remain, listed by function), and every golden generator. The
  job fails if the two trees' fingerprints differ in anything but the
  commit and flags. The per-value ulp diff between the two IS the D15
  exception record. The pre-D15 arm64 outputs are measurements, never
  committed fixtures; Batch 2 commits the post-D15 `darwin-arm64` files.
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

- **Build functions** move from `experiments/fd_domain_steps/batch0/` into
  `tests/pytest/_refusal_builders.py` (copied with their provenance noted,
  without `common.py`'s module-level warning and log silencing, fact 5),
  so the frozen gate does not depend on `experiments/`.
- **Plan A re-checked first (Batch 0):** `plan_a_grid.py` reruns g1/g2 on
  master and the result is diffed against the committed jsonl. Every
  difference is explained (e.g. 0d's OI-152 checks behind `dc_*`) before
  the agreement test uses the committed files as its reference.
- **Sites:** Plan A's g1 sites (`pfg`, `pam_ffi`, `pam_pybind`,
  `pam_pybind_rw1d`, `multivar_rw2d`, `cdf_zero`, `rvp`,
  `moments_from_graph`, `pmf_from_cpp`), its g2 sites (`jix_fd`,
  `jix_hostfwd`, `dcjp`, `dc_exp`, `dc_noexp`, `dc_gran`, `dc_efg`),
  `load_cpp_builder`, and DIRECT `Graph` read-outs after `update_weights`
  (`expectation`, `moments(2)`, `variance`, `expected_sojourn_time`,
  `pdf`/`pmf` at fixed times), so that refusal changes on read-outs (master
  §5 row 4: "row-sum validation on more read-outs") are visible.
- **Axes:** weight mode {linear, log, formula lin / div / sqrt, callback
  lin / sqrt} x graph kind {continuous, native DPH, was_dph, joint, epoch}
  x rewards {none, 1-D, 2-D} x site x slot {1, and 2 on was_dph, as Plan A}
  x probe {-1e-12, -1e-9, -5e-8, -1e-7, 0} applied to the slot from Plan
  A's base theta, restricted to the (site, kind, rewards) combinations a
  site takes as input. A cell that cannot be built records the build's
  exception as its outcome.
- **Recorded per cell:** the outcome, one of `raise:<ExceptionType>:<message>`,
  `ok-finite`, `ok-nan`, `ok-inf`; and the predicted flag
  `_fd_steps.model_refuses(info, has_rewards)` where the site has a
  `BuildInfo` (phase 5's C++ `refuses()` is checked against it). Message
  normalisation replaces probe values, platform-dependent numbers,
  temporary paths and hexadecimal addresses by fixed tokens; the rules are
  listed in the module and unit-tested.
- **Mapping to Plan A** (a table in the module): Plan A's site name gives
  this matrix's (site, rewards) (`pam_pybind_rw1d` → `pam_pybind` with 1-D
  rewards, `multivar_rw2d` → the multivariate site with 2-D rewards,
  `cdf_zero` → with rewards); Plan A's mode `"cpp"` → site `pmf_from_cpp`
  in linear mode; Plan A's `N<p>` columns → probe p; Plan A's `P0` → probe
  0; "refuses" = any `raise:`, "accepts" = `ok-*`. The agreement test
  compares every mapped cell of g1 and g2, plus `pred_refuse`.
- **Gate:** `tests/pytest/test_gate_refusal_matrix.py` runs in-process a
  subset of the cells that is cheap (no JIT site) on every suite run. The
  FULL matrix is the CLI `scripts/fixtures/refusal_matrix.py --compare`,
  run as cluster jobs (cells grouped one process per (site group, kind,
  mode), as Plan A did, so a JIT route compiles once per process). It is a
  named step of the gate of every phase that moves a refusal (master §4:
  0c, 3, 4, 7, 8a, 8b, 10-13) and is written into CLAUDE.md's "how to
  regenerate". No `slow` marker (fact 16: gates never run it).
- **Cost:** Batch 0 enumerates the cells and measures the run time; the
  estimate and its submissions are recorded against the budget (§7).
- **Platforms:** one record for all platforms; an outcome that differs by
  platform is a finding.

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
- Every fixture entry carries the corpus-axis tags of the cell it covers.
  `tests/pytest/test_gate_corpus_axes.py` asserts every cell is either
  waived or found among the tags of the fixtures it names (so a fixture
  that claims a cell without containing it fails).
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
  constant) in `data/graph_cache_keys.json`, keyed by Python minor version
  (the keys hash `co_code`, fact 16) and by `<os>-<arch>` if Batch 0 finds
  a platform dependence.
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
  load. A job runs one (model, size). Where a pair cannot fit 2 h (likely
  at ~600k: the joint_prob gradient alone took over 15 minutes,
  `b3-scale-reality-findings.md:31`), it is split over K jobs, each
  interleaved with at least 2 runs per side; each job gives a ratio of
  medians B/A, and the pair's result is the median of the K ratios (never
  pooled raw times across jobs). Batch 0 measures the durations and fixes
  K per (model, size).
- **Later phases:** the phase-1 side of any later comparison is rebuilt
  from phase 1's merge commit in a worktree (the tool takes two trees);
  no installed tree is kept. The Batch 3 baseline is Batch 2's after-side
  records, not a rerun.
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
cProfile; per-call latency. The wrapper's own overhead is calibrated (the
same wrapper around a no-op, same call count) and recorded beside the
numbers, so phase 6 compares like with like. Protocol §4.9. The phase-6
gate is relative to it.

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

- **arm64, generation part (built in Batch 0):** a `macos-14` job in
  `native-tests.yml`, run only on dispatch with the existing `mode` input
  set to `golden` and two new inputs `before_ref` and `after_ref` (the
  second optional). It builds each ref in its own checkout, records the
  fingerprints, runs the FMA count and every golden generator on each, and
  uploads one artifact holding the outputs, the fingerprints, both commit
  ids and a `SHA256SUMS` file. OpenMP: Batch 0 checks whether the pixi
  environment provides it on macOS (no `llvm-openmp` dependency is
  declared today, round 2); the fingerprint records it either way.
- **Hand-off of artifacts into the box:** the user pushes the branch,
  runs `gh workflow run native-tests.yml --ref <branch> -f mode=golden -f
  before_ref=<sha> -f after_ref=<sha>`, then `gh run download <run-id> -D
  ~/phasic/.p1_artifacts/<run-id>/` on the host (the walled folder is
  readable from the box). The session checks `SHA256SUMS` and that the
  recorded commits are the ones it asked for, then commits the fixtures
  with the run id in the commit message.
- **arm64, gate part (Batch 4):** the same job on pushes to master and on
  pull requests (D-5) runs the `test_gate_*` files, `-m equivalence`,
  `test_jit_source_rule.py` and the cppimport tests (phase 3's G6 gate
  needs `pmf_from_cpp` to compile on macOS), and CTest with `test_c`
  expected to fail (OI-141) until it is fixed.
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
  `libomp-dev` (Archer). The threaded code that matters is in the
  extension: the batched OpenMP loops of `graph_builder_ffi.cpp` (`:503`,
  `:630`, `:815`, `:1121`, `:1356`, `:1675`, `:2032`, `:2332`, `:2666`) with
  their thread_local caches, plus `scc_compose.c` and `phasic.c:12314`. So
  the job builds the EXTENSION with `-fsanitize=thread` (CMake option,
  default OFF), preloads the TSan runtime, and runs one batched FFI test
  file and the SCC parallelism smoke test with `OMP_NUM_THREADS=4`.
  It cannot be probed on the cluster; its first dispatch is the probe. If
  Archer does not work there, the fallback is a user decision (D-10).
- **Policy:** D-5.

### 4.13 Supported platforms

Recorded in README and the master plan: Linux x86_64 and macOS arm64
supported and tested in the pixi build (the released manylinux_2_28 wheels,
`pypi-release.yml:63-75`, and the conda packages, `conda-release.yml:75`,
use other toolchains and are not tested); Linux aarch64 wheels built (QEMU, GCC, not tested;
their FMA count recorded from a CI artifact if the user provides one);
Windows wheels built, core API only: the JIT routes (`pmf_from_cpp`,
`moments_from_graph`) assume `/tmp`, `g++`/`cc` and POSIX `mmap` and are
unsupported there (D-6). The user confirms from the last release run that
Windows wheels build and publish.

### 4.14 Notebooks

- **The list.** `scripts/nbscan.py` matches code cells by regex (fact
  16): it can list the cells that call phasic's numeric API, not their
  stored outputs. So the list handed to the user is: (1) the cells using
  the two docs cppimport modules (`state-space.ipynb` cells 47-51, 56-57)
  if D-2 (b); (2) the statement that D15 changes the last digits of
  elimination read-outs on arm64, so any notebook re-executed on the
  laptop may show different last digits in printed values, with the scan's
  list of cells that print phasic read-outs. Shipped in §9 at Batch 0.
- **Smoke.** Batch 5 runs the memory-capped execute-smoke
  (`scripts/nbsmoke.py`) on the cluster of `state-space.ipynb` and of the
  notebooks the scan lists, on read-only copies. It shows that cells run;
  it cannot show arm64 digit changes, which the D15 record covers.

## 5. Decisions for the user

- **D-1. Orphan installed libraries.** (a) Stop installing them, behind
  an option. (b) Keep installing and document them for C++ users. (c) In
  addition to (a): build them only for the native tests
  (`EXCLUDE_FROM_ALL`), saving two `phasic.c` compiles per install.
  **Recommended: (a) + (c).**
- **D-2. Docs-side C++.**
  - Cppimport modules: (a) leave them unchanged (digits can differ from
    the extension's on arm64); (b) add `-ffp-contract=off` to their `cfg`
    (they share graphs with the extension, D20). **Recommended: (b).**
  - The Rcpp example (in D15's approved scope): (a) add the flag in the
    example itself, as `#pragma STDC FP_CONTRACT OFF` (clang) plus
    `#pragma GCC optimize("fp-contract=off")` (GCC) before its
    `#include` of `phasic.c`, checked in Batch 2 by compiling the same
    translation unit with both compilers and counting FMAs on the arm64
    dispatch; (b) amend the master plan's D15 scope to leave it out (it
    is compiled by R, outside phasic's build). **Recommended: (a)**, with
    (b) as the fallback if the pragmas do not take effect.
  - The standalone example's documented command: listed for the user
    (documentation text).
- **D-3. Benchmark protocol and place (a change to master plan §4's
  "fixed machine, no other heavy process").** (a) x86_64 baselines on
  cluster gen5 nodes in non-exclusive jobs (whole nodes are excluded by
  the cost rule), each comparison interleaved in one job on one node, node
  and CPU recorded, A/A-calibrated; arm64 only for D15's before/after, on
  the laptop by the user (same interleaving, commands in §6). (b)
  Everything on the laptop. **Recommended: (a)**, and the master plan §4
  wording amended accordingly. Pairs too long for one job use per-job
  ratios combined by their median (§4.9).
- **D-4. Fixture platforms and tolerance.** (a) As §4.0: per-`<os>-<arch>`
  files with a fingerprint; `darwin-arm64` generated by a `macos-14`
  dispatch; outside the reference environment, `C` values bitwise when
  the build configuration and compiler match, otherwise and for `C+libm`
  and `numpy` values at |a - b| <= 1e-13 max(|a|, |b|) + 1e-15 m, where m
  is the largest magnitude in the same recorded array (the absolute part
  covers structurally zero entries). (b) The same, with arm64 generated on
  the laptop. (c) One x86_64 file only, arm64 at a tolerance.
  **Recommended: (a).** The bounds are proposals: Batch 1 measures the
  real spread (cluster vs `ubuntu-latest`, and the laptop vs the
  `macos-14` runner, both pre-D15, as measurements), and the bounds and
  the response to any `C` mismatch between matching builds are confirmed
  with the user at Batch 1's gate.
- **D-5. CI policy.** The arm64 gate job runs on pushes to master and on
  pull requests (the existing triggers; merges here are pushes to master),
  gates only, not the suite (macOS minutes cost about 10x). ASan/UBSan and
  TSan run on pushes to master and on dispatch. A sanitizer job that finds pre-existing
  defects is marked `continue-on-error` with the findings as OI rows,
  until fixed. **Recommended** as stated; alternative: all three on every
  PR, and no `continue-on-error`.
- **D-6. Windows.** (a) Record as core-only and keep building wheels.
  (b) Stop building Windows wheels. **Recommended: (a).**
- **D-7. The existing arm64 records and OI-128.** After D15:
  (a) re-capture `fd_domain_steps_golden.json` and `discretize_pins.json`
  (generator `_discretize_pins.py`) in the `darwin-arm64` reference
  environment, add `linux-x86_64` records for both, and convert
  `test_fd_domain_steps.py`, `test_gate_discretize_pins.py` and
  `test_gate_discretize_cpp.py` (which shares `case_params`, fact 4) to the
  §4.0 rules, closing OI-128 (its Linux xfails become gates, and
  `test_fd_domain_steps`'s darwin-only golden tests stop skipping on
  Linux); the arm64 ulp diff joins the D15 record.
  (b) Re-capture the arm64 records only; OI-128 stays open.
  **Recommended: (a).**
- **D-8. `pmf_from_cpp` tolerances** (§4.11): the list, per read-out, with
  the measured difference and its source, comes to the user at Batch 3's
  gate.
- **D-9. Corpus-axis waivers and OI-065** (§4.7): the waiver list comes to
  the user at Batch 1's gate.
- **D-10. TSan fallback** (§4.12): if the TSan job cannot run OpenMP under
  Archer on GitHub's runner: (a) drop the TSan job and record why (a
  single-threaded TSan run can find nothing); (b) keep a TSan job without
  OpenMP for the non-OpenMP threads (XLA worker threads calling the FFI
  handlers). Decided when the first dispatch shows the outcome.

## 6. What runs where (commands for the user are written into §9 by the
implementing session when each is due)

- **Cluster (the assistant):** every x86_64 build, fixture generation,
  gate, benchmark and probe, as jobs.
- **Laptop (the user):**
  1. Batch 1, before D15: FMA count on the extension
     (`objdump -d <so> | grep -cE '[[:space:]](fmadd|fmsub|fnmadd|fnmsub|fmla|fmls)[[:space:]]'`
     plus a per-function listing); the fixture generators, for the D-4
     spread measurement only.
  2. Batch 2, after D15: the suite; the D15 benchmark pairs
     (`scripts/bench/bench.py --pair <before-tree> <after-tree> ...`, exact
     lines in §9).
- **GitHub (the user pushes, dispatches and downloads artifacts into
  `~/phasic/.p1_artifacts/<run-id>/`, §4.12):** the `macos-14` golden
  dispatches (Batch 1: `before_ref` = master, as a measurement; Batch 2:
  `before_ref` = the pre-D15 head, `after_ref` = the D15 head); the new
  jobs; the Linux CI run on the merge candidate.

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
   cluster (one family); the durations of the largest pairs and K per
   (model, size) (§4.9).
6. ASan feasibility probe on the cluster; disassembly comparison method
   checked on two identical builds.
7. Plan A grid rerun on master and diffed against the committed jsonl;
   refusal-matrix enumeration: buildable cells, full-matrix run time.
8. Notebook scan (§4.14).
9. The `macos-14` generation job (§4.12, generation part) added to
   `native-tests.yml`; the user pushes the branch and dispatches it once
   on master (`mode=golden`, `before_ref` only) as a smoke of the job and
   of the artifact hand-off.
10. Budget: an estimate of submissions per batch (gates are 4 each; the
    refusal matrix and generators run as job arrays) against 100 a day.
- **Gate:** findings written in §9, incl. the value-class table (to the
  user) and the notebook list; each probe decides its item, or comes to the
  user if it changes the plan.

### Batch 1: frozen gates and fixtures, on today's code

1. The generators and tests of §4.3-§4.8 (refusal matrix, routing gate,
   golden elimination, golden p2-p4, corpus axes, API pins).
2. `linux-x86_64` fixtures generated on the cluster (twice, §4.0
   determinism) and committed. arm64: a `macos-14` dispatch on the batch
   head and the laptop run (user), both as MEASUREMENTS of the spread; no
   arm64 fixture is committed in Batch 1 (pre-D15 arm64 values are not
   gates, §4.1).
3. Mutation checks; heap-perturbation runs; the full refusal matrix as
   jobs.
- **Gate:** cluster suite gate (setup A, new files declared) shows only
  new passing tests; the golden tests pass on `linux-x86_64`; the arm64
  side is not part of this gate. To the user: the measured spreads with the
  D-4 bounds, and the D-9 waiver list.

### Batch 2: D15 and the orphan libraries

1. Before: x86 disassembly and FMA count; the user's arm64 suite run on
   the pre-D15 head (§6; the arm64 FMA counts come from the step-3
   dispatch, which builds both refs).
2. D15 (CMake, `_jit_commands`, test cppimport modules, the ASan script,
   D-2); D-1.
3. After: x86 disassembly identical, FMA 0; every generator re-run on the
   cluster, value sections byte-identical to Batch 1's; ONE `macos-14`
   dispatch with `before_ref` = the pre-D15 head and `after_ref` = the D15
   head (§4.1): FMA counts, the per-value ulp diff (the D15 exception
   record), and the post-D15 `darwin-arm64` fixtures, committed; the
   Rcpp-example check of D-2; the user's arm64 suite.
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

### Round 2 (Opus, adversarial, read-only, v2 at `40168da4`): CHANGES REQUIRED

1 blocker, 7 majors, ~20 minors. All folded into v3:

- **B1** arm64 generation used three batches before the job existed; no
  artifact hand-off → the generation part of the `macos-14` job moves to
  Batch 0 (step 9); hand-off via `~/phasic/.p1_artifacts/<run-id>/` with
  `SHA256SUMS` and commit checks (§4.12); arm64 out of Batch 1's gate.
- **M1** arm64 before/after across separate dispatches mixes toolchain
  drift; pre-D15 arm64 fixtures not comparable → one dispatch builds both
  refs, fingerprints must match; pre-D15 arm64 = measurement only; Batch 2
  commits the post-D15 files (§4.1, §7).
- **M2** value class depends on mode and route; FFI forward is C++; no
  build configuration in the fingerprint; C mismatch unhandled → §4.0
  class per (read-out, mode, route), build config in the fingerprint and
  required for bitwise `C` comparisons elsewhere, mismatch response a user
  decision (D-4); fact 8 extended.
- **M3** refusal matrix: agreement mapping (slot, `"cpp"` mode, rewards in
  site names), `model_refuses` per cell, direct read-out sites, the full
  matrix never run under `slow` → §4.3 rewritten; full matrix as a CLI gate
  step run as jobs.
- **M4** TSan C driver misses the threaded FFI code; no-OpenMP fallback
  cannot fail → TSan-built extension running a batched FFI test (§4.12);
  fallback is D-10.
- **M5** Rcpp example dropped from D15's approved scope → D-2 option with
  pragmas, or a master-plan amendment for the user.
- **M6** split benchmark pairs pooled across jobs → per-job ratios,
  median of ratios; Batch 3 reuses Batch 2's after-side; later phases
  rebuild phase 1's tree from its merge commit (§4.9, D-3).
- **M7** `test_gate_discretize_cpp.py` and near-zero values missed → D-7
  covers all three tests and the generator; D-4's bound has an absolute
  part.
- Minors: the environment variable list (§4.0, fact 8); threads set only
  in generator subprocesses, values must be thread-count independent;
  determinism excludes the provenance block; the fourth cppimport test
  module (`test_g5_api_fingerprint.py:88`); nbscan cannot report outputs
  (§4.14 rewritten); cache keys keyed by Python version; Plan A grid rerun
  on master first and its build functions moved into `tests/pytest/`;
  JIT recompile cost (one process per site group, kind, mode) and the
  submission budget (Batch 0 step 10); D-5 triggers; the existing `mode`
  input reused; BSD grep regex; wheels and conda packages untested
  (§4.13); corpus-axis tags checked inside fixtures; codec wrapper
  overhead calibrated; §0 reading list; value-class table to the user.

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
