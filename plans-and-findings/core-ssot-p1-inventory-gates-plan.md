# Refactor phase 1: inventory, gates, baselines

**Status: v10, 2026-12-14. Round 1 (v1 `788f0736`): CHANGES REQUIRED, 1
blocker, 11 majors. Round 2 (v2 `40168da4`): 1 blocker, 7 majors. Round 3
(v3 `a8ae8bd8`): 0 blockers, 8 majors. Round 4 (v4 `2a5b134d`): 0
blockers, 4 majors. Round 5 (v5 `e859c1f0`): 1 blocker, 5 majors. Round
6 (v6 `812df21b`): 0 blockers, 3 majors. Round 7 (v7 `496809e0`): 0
blockers, 3 majors. Round 8 (v8 `a3848062`): 0 blockers, 3-4 majors. Round 9
(v9 `f9c95849`): PASS (0 blockers, 0 new majors); its 8 minors folded in.
All folded in (§10). v4 also
simplifies the fixture design: frozen fixtures are bitwise only in ONE
reference environment (the cluster) and compared at a tolerance
elsewhere; bit identity on arm64 is an A/B check of two refs inside one
CI job (master plan §4: "A/B on the same platform"). This is v10. SIGNED OFF by the user 2026-12-14, with D-1 to D-11 as recommended. No code changed.**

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
> which define what the phase-1 fixtures must hold). The session runs in a
> walls box on a SLURM compute node: every build, test, probe, fixture
> generation, gate and benchmark is a job through the box's sbatch, with
> `--mem` and runcap (`scripts/README.md`, cluster gate). Work batch by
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
- The cluster is x86_64: gen5 nodes, AMD EPYC 9654 with AVX-512. The
  user's laptop is macOS arm64. GitHub CI (`native-tests.yml`) runs on
  `ubuntu-latest` only (x86_64, a mixed CPU fleet). The release workflow
  builds wheels on ubuntu (x86_64; aarch64 via QEMU), `macos-latest` arm64 and
  `windows-latest` (`pypi-release.yml:44-80`) and runs no tests there.
- This box has no GitHub access. The user pushes, dispatches CI and
  downloads artifacts into the walled folder.

## 2. Facts this plan rests on (read from source at `6c998e6e` unless marked)

1. **Compile flags.** Release flags `-O3` (C, C++) on non-MSVC, `/O2` on
   MSVC (`CMakeLists.txt:11-17`); no `-ffp-contract`, `-march`,
   `-ffast-math`, `FP_CONTRACT` pragma, `fma()` or `std::fma` anywhere in
   `src`, `api`, CMake or tests (grep). The extension is built by the
   system gcc 13.3 on the cluster; GCC's default for GNU dialects is
   `-ffp-contract=fast`, clang's is `on`. The JIT flags come from
   `_jit_commands` (`src/phasic/__init__.py:744-753`): C `['-O3', '-fPIC']`,
   C++ `['-O3', '-fPIC', '-std=c++14']`; `_jit_key` (`:756`) hashes them
   (`:775`), so a flag change re-keys every JIT library (no persistent JIT
   cache since 0c). The JIT uses the `cc`/`g++` on PATH, which can differ
   from the extension's compiler. The disabled `load_cpp_builder` body
   still holds `g++ -O3 -fPIC -shared -std=c++14`
   (`phasic_pybind.cpp:5200`; unreachable since 0d; phase 12 rewrites it).
2. **Fused multiply-adds.** x86_64 cluster build: 0 FMA instructions in
   `phasic_pybind*.so`, `liblibphasic.so`, `liblibphasiccpp.so` (measured
   2026-12-14, `objdump -d`, pattern `vfn?m(add|sub)NNN`). Review 6
   measured 63 on the arm64 extension (master plan D15). Eigen's NEON
   `pmadd` uses explicit `vfmaq` intrinsics, which `-ffp-contract=off`
   does not remove. The Linux aarch64 wheels are built with GCC and were
   never counted.
3. **Orphan installed libraries.** `install(TARGETS libphasic ...)`,
   `install(TARGETS libphasiccpp ...)` and two header copies
   (`CMakeLists.txt:48-54`, `:74-80`) put `lib/liblibphasic.so*`,
   `lib/liblibphasiccpp.so*`, `include/phasic.h` and `include/phasiccpp.h`
   at the TOP of site-packages (measured). Nothing loads them at run time.
   The TARGETS are needed at build time by the native tests
   (`CMakeLists.txt:502`, `:511`, `:519`, `:524`). `phasic.c` is compiled
   three times per `install-dev`. The package tree
   `phasic/include/{c,cpp,jit}` is separate and stays (D20, 0c).
4. **Existing bitwise records and their platforms.**
   - `tests/pytest/data/fd_domain_steps_golden.json`: `"platform":
     "darwin-arm64"`, generator `experiments/fd_domain_steps/batch1/
     capture_golden.py` with cells in `tests/pytest/_fd_golden_cells.py`;
     `test_fd_domain_steps.py:64` skips it elsewhere. It holds FD
     gradients under eager, jit and vmap; under jit XLA rewrites
     `x/(2 eps)` (`test_fd_domain_steps.py:70`, `_fd_golden_cells.py:
     244-251`), so XLA is an arithmetic owner of these values.
   - `tests/pytest/data/discretize_pins.json` (generator
     `_discretize_pins.py`): recorded on macOS, compared by `float.hex()`
     (`test_gate_discretize_pins.py:53`); strict xfail on Linux (OI-128,
     `:20-35`). `test_gate_discretize_cpp.py` imports `REC, _json, _same,
     case_params` from it (`:19`) and inherits the xfails.
   - `test_gate_r14_determinism.py`: one bit pattern within a process
     under heap perturbation (platform-independent by construction).
   D15 changes the arm64 records' bits (review 6 placed the fusions in the
   elimination builders, waiting time, reward transform, moments gradient
   and sojourn kernels).
5. **Plan A's refusal grid** (`experiments/fd_domain_steps/batch0/`):
   - g1 (`g1_refusal_grid.py`, 127 rows): sites `pfg`, `pam_ffi`,
     `pam_pybind`, `pam_pybind_rw1d`, `multivar_rw2d`, `cdf_zero`, `rvp`,
     `moments_from_graph`, `pmf_from_cpp`, plus `(build graph)` rows; modes
     linear, log, formula lin / div / sqrt, callback lin / sqrt; kinds
     continuous, native DPH, was_dph; columns P (forward at slot value v in
     {1, 5e-8, 0, 1-5e-8}), G (gradient at v), N (forward at probe p in
     {-1e-12, -1e-9, -5e-8, -1e-7}).
   - g2 (`g2_refusal_joint.py`, 14 rows): sites `jix_fd`, `jix_hostfwd`,
     `dcjp`, `dc_exp`, `dc_noexp`, `dc_gran`, `dc_efg`.
   - Cell values: `ok`, `ok(nan)`, `ok(inf)`, `RAISE:<class>`.
   - Plan A probes a theta SLOT (slot 1, plus slot 2 for was_dph, `:185`)
     from a base theta; `pmf_from_cpp` is mode `"cpp"` (`:172`); rewards are
     part of the site name (`:93-113`); `pred_refuse` comes from the
     hand-written `predicted()` (`:149-153`).
   - Committed at `ff049679`; 0d's OI-152 fix changed the checks behind
     the `dc_*` sites since.
   - `common.py` silences warnings and logs at import (`:7`, `:14`).
   - `scripts/gate/plan_a_grid.py` reruns g1/g2/g3 against one worktree.
     The refusal query is `_fd_steps.model_refuses(info, has_rewards)`
     (`src/phasic/_fd_steps.py:134`).
6. **Routing reads.** `_classify_graph_kind` (`svgd_config.py:468-473`)
   reads `_joint_stop_prob_graph` and `_joint_prob_base_graph_indexer`
   with getattr defaults; it has no epoch kind, so epoch graphs classify as
   `'standard'`. `from_svgd_call` (`:652`) needs `observed_data` and
   derives `graph_was_dph` (`:759`) and `effective_weight_mode`
   (`:761-765`). `probability_matching` raises on an unidentified scale for joint
   graphs (`probability_matching.py:320`) and computes through
   `compute_sojourn_times_ffi` (`:~385-400`), not a `Graph` classmethod;
   it takes no rewards.
   `method_of_moments` picks its builder by `rewards.ndim` and passes
   `use_ffi` and `discrete` (`method_of_moments.py:396-420`). `svgd.py:1861`
   reads `_joint_prob_base_graph_indexer` too.
7. **The D17 oracle's reach.** `trace_elimination.py` refuses cyclic graphs
   and formula mode (master plan R12').
8. **What can change a value besides the code.**
   - Environment variables read in `src/` that change a value or a route:
     `PHASIC_DYN_ORDERING`, `PHASIC_HIERAR_ELIMINATION`,
     `PHASIC_MAX_PARALLEL_SCCS`, `PHASIC_FORCE_MPFR`,
     `PHASIC_CONDITION_THRESHOLD`, `PHASIC_MPFR_BITS` (MPFR switch above
     condition 1e12, `phasic.c:10324-10335`), `PHASIC_USE_MPFR_LEGACY`
     (`:10361`), `PHASIC_SOJOURN_FORWARD` (`:10486`),
     `PHASIC_REWARD_COMPUTE_CACHE`, `PHASIC_CACHE_DIR`,
     `PHASIC_MIN_SCC_SIZE_TO_CACHE`, `PHASIC_PCG_DISABLE_MMAP`,
     `PHASIC_DISABLE_CACHE`, `PHASIC_DISABLE_GRAPH_CACHE`,
     `PHASIC_COMPILATION_CACHE_DIR`, `PHASIC_MODEL_MEMORY_CACHE_SIZE`,
     `PHASIC_SOURCE_DIR`; `XLA_FLAGS` (on JAX activation, `_ensure_jax_active`, not at import
     (`__init__.py:188-197`): phasic appends its `jax_config` flags
     `--xla_backend_optimization_level=2 --xla_cpu_multi_thread_eigen=true`
     to a non-empty `XLA_FLAGS` (`jax_config.py:196-211`) and adds the host
     device count only if none is present (`__init__.py:300-306`); the
     device count is a route: `svgd.py:6054` picks pmap over vmap when
     more than one device exists), `PTDALG_CPUS`, `SLURM_CPUS_PER_TASK`
     and `SLURM_CPUS_ON_NODE` (thread detection, `:107-115`),
     `JAX_COMPILATION_CACHE_DIR` (set on activation to a persistent
     `~/.jax_cache` unless already set, `jax_config.py:174-175`), and
     `OMP_NUM_THREADS` (which phasic SETS
     at import when unset, `:149-150`; the composer's fan-out,
     `scc_compose.c:539`). `configure()` writes some of these into
     `os.environ` (`config.py:457ff`).
   - The build configuration (`HAVE_MPFR`, OpenMP on or off, the XLA FFI
     compiled or the Python-callback fallback, `PHASIC_B3_VALIDATORS`,
     compiler and flags; the JIT's compilers).
   - The CPU (numpy's SIMD kernels, glibc libm's ifunc variants, XLA's
     target ISA), the libm, numpy and jaxlib versions.
   - phasic also sets `JAX_PLATFORMS` and applies `jax_config` defaults on
     JAX activation (`__init__.py:296-308`); on Apple Silicon its thread detection
     counts performance cores only, which sets `OMP_NUM_THREADS` and the
     XLA device count on macOS (`:131-139`).
   - Log mode computes every weight as `exp(sum log)` (`phasic.c:
     5854-5874`), formula mode calls `pow`/`exp`/`log` (`:5310-5313`,
     `:5511-5531`). The FFI forward is computed in C++ (GraphBuilder).
9. **Benchmarks.** The 0b protocol (`core-ssot-p0b-findings.md` §0.6): one
   process per (side, model, size) under runcap; build once, 5 timed
   repetitions on fresh clones, median; interleaved reruns (3 x 9) when a
   pair exceeds 5%. Its `bench.py` was never committed.
10. **Sanitizers.** `scripts/asan/build_cpp_api_asan.sh` (0c): standalone
    ASan + UBSan build of the C++ API, without OpenMP and MPFR. No
    sanitizer build of the extension, no CI sanitizer job. The cluster
    image (Ubuntu noble, clang-18) has libtsan but no libomp or Archer, and
    conda is not reachable from the box, so TSan with OpenMP cannot run on
    the cluster. GitHub's Ubuntu runners can install `libomp-dev`, which
    ships Archer. The OpenMP loops of the extension are in
    `graph_builder_ffi.cpp` (`:503`, `:630`, `:815`, `:1121`, `:1356`,
    `:1675`, `:1717`, `:2032`, `:2332`, `:2666`), `scc_compose.c:539` and
    `phasic.c:12314`. Sanitizer shadow memory counts against runcap's
    `RLIMIT_DATA`.
11. **pmf_from_cpp tests today.** `test_jit_source_rule.py` (0c), plus uses
    in `test_gate_ffi_vs_pybind.py`, `test_fd_domain_steps.py`,
    `_fd_golden_cells.py`. No value comparison with an equivalent Python
    model across sizes; no cost baseline.
12. **API pins missing today.** `Graph` pickling raising `TypeError`;
    `Graph(g)` wrap semantics (only one consequence is tested,
    `test_theta_layout.py:93-98`); literal graph-cache key values
    (`test_graph_cache_key.py` tests hit/miss within one run only); the
    callback-mode graph-cache round trip that raises (master plan §1;
    Batch 0 checks for a test).
13. **macOS native tests.** CTest `test_c` fails on macOS today (OI-141).
14. **cppimport modules and compile commands.** Test modules
    `tests/pytest/_cpp_add_epoch_fixture.cpp:200`,
    `_cpp_api_cases_fixture.cpp:36`, `_cpp_from_callback_fixture.cpp`, and
    the inline template in `test_g5_api_fingerprint.py:76-90` (`:88`), each
    `cfg["extra_compile_args"] += ["-std=c++17"]`. Docs modules:
    `docs/pages/tutorial/cpp_callback_construction.cpp:113` sets
    `-std=c++17`, `cpp_state_spaces.cpp` none (`:85-124`). Also: the
    standalone docs example `coalescent_from_callback.cpp` (documented
    command `:20-36`); three Rcpp examples
    that include Rcpp and `#include` `phasic.c`, compiled with R's flags:
    `docs/pages/popgen/coalescent_with_freqbins.cpp:12`,
    `coalescent_with_selection.cpp:8`, `laplace_transform.cpp:18` (D15's
    approved scope names "the Rcpp example"); `scripts/asan/build_cpp_api_asan.sh`.
15. **The per-transition Python wrapper** is at `__init__.py:~1525`
    (prints at `:1546`, `:1552`).
16. **Gate and CI mechanics.** `run_suite.sh:30` runs `-m "not slow"`; the
    per-test timeout is 600 s. The suite gate does not set
    `OMP_NUM_THREADS`; phasic derives it from `SLURM_CPUS_PER_TASK`.
    `native-tests.yml` triggers on pushes to master and `stage*`, pull
    requests and dispatch with a `mode` input (`:19-38`); its setup job
    runs `scripts/gate/ci_matrix.py --mode`, which exits 2 on an unknown
    mode (`selftest_tools.py:378-379`), and `aggregate` needs setup to
    succeed. Graph-cache keys hash `co_code`, the Python minor version, the content
    hash of the installed package (`_phasic_build_id`, `callback_hash.py:
    804`, `:1012ff`) and the numpy version (`:808-809`), so their literal
    values change with every source commit. GitHub dispatches a workflow
    on a branch only if a workflow file with `workflow_dispatch` already
    exists on the default branch (`core-ssot-p0a-prerequisites-plan.md:
    63-66`). `install-dev` is `pip install --no-deps --force-reinstall`
    with `XLA_FFI_INCLUDE_DIR` set (`pyproject.toml:184-186`), and it
    rewrites `pyproject.toml` and `pixi.lock` (restored after each build).
    The cluster's default partition also has EPYC 9655 nodes
    (`cluster-dev-environment-plan.md:189-191`); gen5 is selected with
    `--constraint gen5`. `scripts/nbscan.py` matches code
    cells by regex and does not report stored outputs.
17. **Job budget.** walls allows 20 live jobs and 100 submissions a day;
    one cluster gate is 4 submissions (job arrays) and up to 15 live jobs.

## 3. Goal and definition of done

Phase 1 is done when, on master after its merge:

1. **§3 re-checked:** a findings table lists every master-plan §3 row with
   today's line references and any row whose facts changed since
   `256c788a`; §3's header moves to the new commit.
2. **D15 applied** (§4.1) with its exception record: on x86_64 the
   disassembly and every generator's values unchanged; on arm64 the A/B
   job's per-value diff, the FMA allowlist check and the benchmark
   recorded.
3. **The existing bitwise records** converted to the reference-environment
   rules (D-7), so OI-128's xfails become gates.
4. **Orphans decided** (D-1) and done.
5. **Frozen gates exist and pass:** refusal matrix (§4.3), routing gate
   (§4.4), golden elimination fixtures (§4.5), golden fixtures for phases
   2-4 including the exception census (§4.6), corpus axes (§4.7), API pins
   (§4.8).
6. **Baselines recorded** after D15: benchmark per family (§4.9), codec
   latency (§4.10), `pmf_from_cpp` (§4.11).
7. **CI:** the A/B workflow on arm64 and x86 (§4.12); the sanitizer
   workflow with ASan/UBSan and TSan; the arm64 gate job; policy D-5.
8. **Platforms recorded** (§4.13).
9. Records: master plan §5 row 1, §3 header, §4 (benchmark wording D-3;
   the golden-ab and sanitizer gate steps; the D-4 listed sources);
   OPEN-ITEMS (OI-065, OI-128, new rows); CLAUDE.md (fixtures, baselines,
   how to regenerate, the refusal-matrix CLI step); findings; the notebook
   list.

## 4. The work

### 4.0 Fixture rules (all frozen value fixtures: §4.5, §4.6, D-7)

- **One reference host, decided by a classifier.** The reference host is
  a cluster gen5 node, recognised by the cluster's name AND the CPU model
  equal to the recorded ones. The name comes from `SLURM_CLUSTER_NAME` in
  the job environment (unset in the session itself; Batch 0 checks that
  jobs get it, and otherwise uses the node hostname pattern). The
  classifier (`_golden_env.is_reference_host()`) is separate from the
  compared fields and is unit-tested on the three cases: reference host
  with matching fields, reference host with a changed field, other host.
- **Reference fields** (compared, recorded in each file): OS and glibc
  version, the extension's compiler identity and version, the JIT's
  compilers and versions, the build options that are environment, not
  code (`HAVE_MPFR` found or not, OpenMP found or not, the XLA FFI headers
  found or not), Python, numpy and jaxlib versions, and a hash of the
  environment's package list (`pixi list` of the default environment, so
  jax, Eigen, MPFR/GMP and pybind11 are covered; the project's own
  `phasic` entry is excluded, so a version bump or `install-dev`'s
  manifest rewrite does not count). Compile FLAGS defined
  in the repository (D15's `-ffp-contract=off`, later phases' flags) are
  code, versioned with the commit, and are NOT reference fields. A
  provenance block (host, time, commit, flags) is recorded and not
  compared.
- **On the reference host:** with all reference fields equal, every value
  is compared bitwise (`float.hex`). If any reference field differs (a
  pixi.lock bump, an OS image change) the test FAILS with "reference
  environment changed: <fields>; regenerate". Regenerating is a deliberate
  commit naming the cause; the new values must be bitwise equal to the old
  or the difference is listed for the user as a change to approve.
- **On any other host** (CI's `ubuntu-latest`, `macos-latest`, the laptop):
  values are compared at the tolerance of their tolerance class (D-4),
  |a - b| <= r max(|a|, |b|) + s m, with m the largest magnitude in the
  same recorded array. Each fixture file names the class of each value
  group (e.g. elimination read-out, FD gradient, libm-heavy cell, near the
  MPFR switch), and each class has its listed source and the spread
  measured in Batch 1. The output names the environment difference.
  Nothing is skipped silently; there is one file per fixture.
- **Bit identity across code changes on a platform other than the
  reference** is not a fixture comparison but an A/B check: both refs built
  and run in the same job (§4.12, master plan §4 "A/B on the same
  platform").
- **Environment, fixed by the generator and checked by the test:** a
  constant in the generator module lists the variables of fact 8 that
  change a value or a route. The generator unsets them except those a cell
  sets on purpose (`PHASIC_HIERAR_ELIMINATION=1` for the SCC-route cells,
  `PHASIC_FORCE_MPFR=1` for the MPFR cell), and points `PHASIC_CACHE_DIR`
  to a fresh directory. `OMP_NUM_THREADS` is set explicitly (below); the
  `SLURM_*` variables are left and recorded. The JAX side is fixed by one
  launcher (`tests/pytest/_golden_env.py`), the entry point of every
  generator and test subprocess. Before its first `import` of anything
  from phasic (importing `phasic.jax_config` imports phasic, which sets
  `OMP_NUM_THREADS` when unset) it sets every environment variable of this
  section; it sets `XLA_FLAGS` to a canonical
  string (`--xla_force_host_platform_device_count=1
  --xla_cpu_multi_thread_eigen=false` plus XLA's intra-op thread cap,
  if the installed jaxlib has one; Batch 0 finds it, and an unknown flag
  aborts XLA, so none is guessed), sets
  `JAX_COMPILATION_CACHE_DIR` to a fresh directory, calls
  `jax_config.set_default_config` with `parallel_compile=False` (so
  phasic does not append `--xla_cpu_multi_thread_eigen=true`,
  `jax_config.py:199-211`), then calls
  `_ensure_jax_active()` BEFORE any `import jax`, so phasic's activation
  path (not the `sys.modules` short cut, `__init__.py:260-295`) runs in a
  fixed order. Nothing is inherited from the parent process. After
  activation the launcher records the resulting `XLA_FLAGS` and the device
  count per cell, and the test fails if either differs from the record
  (both are host-independent by construction). Thread counts (OpenMP and
  XLA's, by thread name) go into the provenance block, not the compared
  values. Batch 0 checks on the cluster whether XLA's pool can be pinned:
  first by the cap flag if one exists, else by setting the process's CPU
  affinity to one CPU in the launcher before jax loads, kept for the
  whole subprocess (XLA sizes its pool when the backend is created, so it
  is not restored; OpenMP threads then share that CPU, and Batch 1's
  per-file timing is measured under the pin) (`os.sched_setaffinity`;
  macOS has no affinity call, so there only the determinism evidence
  applies), and counts XLA threads with and without.
  If neither pins it, the 2-CPU and 4-CPU determinism runs are the
  evidence: a value that differs between them is marked
  allocation-dependent and comes to the user at Batch 1's gate (excluded
  from the bitwise fixture, compared at its tolerance class, or the cell
  dropped). The TEST runs each fixture comparison in a
  subprocess started with the same environment rule and a fresh
  `PHASIC_CACHE_DIR`, so the result does not depend on test order or on
  `configure()` calls earlier in the session, nor on the user's
  `~/.phasic_cache`. Test-harness variables (`PHASIC_TEST_SEEDING`,
  `PHASIC_TEST_SEED_OFFSET`, `PHASIC_SCALE_TESTS`) are left alone.
- **Threads:** the generator sets `OMP_NUM_THREADS=4` (and 1 in the
  determinism run), the test's subprocess `OMP_NUM_THREADS=2`. Each value
  must be thread-count independent: the determinism run uses 1 and 4
  threads, and a
  value differing between them is a finding, not a fixture; the list of
  such values goes to the user at Batch 1's gate.
- **MPFR:** each cell records whether the MPFR path ran (Batch 0 finds the
  signal). Two cells: one whose condition number crosses 1e12 naturally
  (`phasic.c:10324-10335`), one forced with `PHASIC_FORCE_MPFR=1`.
- **Generation only on the reference host:** a generator refuses to write
  a reference file when `is_reference_host()` is false; generation and
  determinism jobs use `--constraint gen5`.
- **CPU allocation:** with XLA's threads pinned by the cap or the
  affinity (if Batch 0 finds either works), values must not depend on the
  job's allocation; otherwise the allocation-dependent rule above
  applies. Generation jobs use
  `--cpus-per-task 4`; the tests run in the suite gate's 2-CPU shards,
  which are valid reference runs; the allocation is recorded in the
  provenance block. `PTDALG_CPUS` is not used.
- **Granularity of the test's subprocesses:** one subprocess per fixture
  FILE (one phasic and JAX import each), not per value; Batch 1 measures
  each file's time and peak memory against the 600 s per-test timeout and
  splits a file into groups if needed.
- **No reference-platform fixture is needed for other platforms** (Linux
  aarch64, Windows): they compare at the tolerance like any other
  non-reference environment.
- **Determinism:** each generator runs four times: two jobs on different
  nodes with 4 CPUs and `OMP_NUM_THREADS=4` (node independence), one on
  the first node with `OMP_NUM_THREADS=1` (thread independence), and one
  with a 2-CPU allocation and `OMP_NUM_THREADS=4` (allocation
  independence); all value sections
  must be byte-identical, and a difference is attributed by which pair
  differs.
- **Mutation check:** on the reference host each golden test fails when
  one value is changed by one ulp (a cluster job); the tolerance mode
  fails when one value is changed by twice its class's tolerance (run in
  the golden-ab job). The refusal matrix, routing gate, corpus axes and
  API pins have their own mutation checks: one recorded outcome, route,
  tag or pin changed in a copy of the fixture must fail the test.
- **Heap perturbation:** every golden test also re-runs (unperturbed and
  perturbed) under `tests/pytest/_heap_perturb.py`, as the R14 gate does;
  the perturbed rounds must be bitwise identical to the unperturbed one in
  the same process on EVERY host (`_heap_perturb.patterns` digests),
  independent of the fixture comparison mode.
- **Known defects:** a value known to be wrong (an OI row) carries its OI
  number in the fixture.
- **Location:** generators are modules under `tests/pytest/` (leading
  underscore, not collected) with a `main()`; thin CLIs in
  `scripts/fixtures/`. Nothing new goes under `scripts/gate/`.

### 4.1 D15: `-ffp-contract=off`

- **CMake:** before the first target (`CMakeLists.txt:30`):
  `add_compile_options($<$<COMPILE_LANG_AND_ID:C,GNU,Clang,AppleClang>:-ffp-contract=off>
  $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-ffp-contract=off>)`.
  It reaches `libphasic`, `libphasiccpp`, the `pybind11_add_module`
  target (`:311`) and the test executables. The `test-cpp` /
  `coverage-cpp` tasks configure without a build type (`-O0`); noted.
- **MSVC:** Batch 0 reads the documentation for the toolset the wheels
  use: `/fp:precise` (the default) does not contract on VS2022, and x64
  without `/arch:AVX2` has no FMA; `/fp:contract-` is added only if the
  flag exists and the default contracts. Windows is untested (§4.13).
- **JIT:** `_jit_commands` adds `-ffp-contract=off` to both lists.
- **cppimport modules:** the four test modules (fact 14) get the flag in
  their `extra_compile_args`; the two docs modules per D-2.
- **The three Rcpp examples:** per D-2.
- **Also:** the ASan script gets the flag. Recorded, not changed: the
  standalone docs example's documented command (listed for the user,
  D-2), the dead `load_cpp_builder` command (phase 12).
- **Verification, x86_64 (cluster):** the `.text` sections of
  `phasic_pybind*.so` before and after are identical (Batch 0 picks the
  comparison, section hash or `objdump -d --no-addresses`, and shows it
  reports "identical" on two builds of the same commit); the FMA count
  stays 0; every generator's value sections are byte-identical before and
  after (the generators exist from Batch 1).
- **Verification, arm64 (one A/B dispatch, §4.12):** the job builds the
  pre-D15 head and the D15 head in one job against one environment,
  checks that their fingerprints differ only in commit and flags, and
  runs on each: (1) the FMA check: `fmadd|fmsub|fnmadd|fnmsub|fmla|fmls`
  instructions attributed to functions, in the extension, in one
  `pmf_from_cpp` JIT library and in one test cppimport module; on the D15
  head the job FAILS if any function's FMA count exceeds its entry in an
  allowlist (`scripts/fixtures/fma_allowlist.txt`: function pattern and
  expected count of explicit-intrinsic FMAs). The expected counts are
  set from the D15 head's listing in Batch 2, each justified against the
  source (the `vfmaq` sites reachable from that function after inlining
  and unrolling), and approved by the user at Batch 2's gate; Batch 0's
  smoke only drafts the list of functions. The check that does not rest
  on the listing: both heads are built with `-g`, and on the D15 head
  every remaining FMA's source line (`objdump -l`) must lie in
  `arm_neon.h` or Eigen's packet math (`pmadd`); any FMA attributed to a
  phasic source line fails the job. The allowlist's "count <= entry" rule
  then guards later growth. The JIT library and the cppimport module come from a small driver
  (`scripts/fixtures/fma_targets.py`), not from the generators, so the
  check works in Batch 0 before any generator exists. Eigen's `pmadd` is inlined, so its instructions are
  attributed to the enclosing functions; Batch 0's `fma=report` smoke on
  master lists which enclosing functions hold such instructions. The `pmf_from_cpp` library is
  disassembled by the generating process before it exits (it lives in a
  per-process 0700 directory);
  (2) every generator; the per-value ulp diff between the two heads is
  the D15 exception record.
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
  so the frozen gate does not depend on `experiments/`; Plan A's
  `m_cpp.cpp` and the committed g1/g2 jsonl it compares against are
  copied into `tests/pytest/data/plan_a/` with their source commit.
- **Plan A re-checked first (Batch 0):** `plan_a_grid.py` reruns g1/g2 on
  master and the result is diffed against the committed jsonl. Every
  difference is explained (e.g. 0d's OI-152 checks behind `dc_*`) and
  written to a committed allowlist `tests/pytest/data/plan_a_known_diffs.json`
  (cell, old, new, cause), which the agreement test applies; the list goes
  to the user at Batch 0's gate.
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
  `BuildInfo` (phase 5's C++ `refuses()` is checked against it). Plan A's
  `pred_refuse` is g1's hand-written `predicted()` (`g1_refusal_grid.py:
  149-153`, True by constant for cpp), not `model_refuses`; the agreement
  test compares outcomes with outcomes and reports `pred_refuse` versus
  `model_refuses` differences as findings, not failures. Message
  normalisation replaces probe values, platform-dependent numbers,
  temporary paths and hexadecimal addresses by fixed tokens; the rules are
  listed in the module and unit-tested.
- **Mapping to Plan A** (a table in the module): Plan A's site name gives
  this matrix's (site, rewards) (`pam_pybind_rw1d` → `pam_pybind` with 1-D
  rewards, `multivar_rw2d` → the multivariate site with 2-D rewards,
  `cdf_zero` → with rewards); Plan A's mode `"cpp"` → site `pmf_from_cpp`
  in linear mode; Plan A's `N<p>` columns → probe p; Plan A's `P0` → probe
  0; "refuses" = any `raise:`, "accepts" = `ok-*`. The agreement test
  compares the outcomes of every mapped cell of g1 and g2.
- **Fixture:** `tests/pytest/data/refusal_matrix.json`.
- **Gate:** `tests/pytest/test_gate_refusal_matrix.py` runs in-process a
  subset of the cells that is cheap (no JIT site) on every suite run. The
  FULL matrix is the CLI `scripts/fixtures/refusal_matrix.py --compare`,
  run as cluster jobs (cells grouped one process per (site group, kind,
  mode), as Plan A did, so a JIT route compiles once per process). It is a
  named step of EVERY phase gate from phase 2 on (not only the phases that
  mean to move a refusal, so an unintended move is caught), and is written
  into CLAUDE.md's "how to regenerate". No `slow` marker (gates never run
  it).
- **Cost:** Batch 0 enumerates the cells and measures the run time; the
  estimate and its submissions are recorded against the budget (§7).
- **Platforms:** one record for all platforms; an outcome that differs by
  platform is a finding. On arm64 only the cheap in-process subset runs
  (in `arm64-gates.yml`), so only those cells can show such a finding.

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
  - `method_of_moments` with fixed data and rewards {none, 1-D, 2-D}:
    which `Graph` classmethod it calls and with which routing kwargs
    (`use_ffi`, `discrete`, rewards shape); `probability_matching` with
    fixed data: whether it raises (and its message) or reaches
    `compute_sojourn_times_ffi`, and with which arguments; both captured by
    a spy that raises after recording, so no fit runs;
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
  tape length and the MPFR flag; the thread counts in the provenance block
  (§4.0).
- **Files:** `tests/pytest/_golden_elimination.py`,
  `tests/pytest/data/golden_elimination.json`,
  `tests/pytest/test_gate_golden_elimination.py`; rules of §4.0.

### 4.6 Golden fixtures for phases 2-4

- **Phase 2 (trace deletion):** a record of the public names phase 2
  removes, with their current behaviour where cheap
  (`get_all_cache_stats()` keys, `print_trace_cache_info()` output
  shape, `is_cache_disabled()`'s result under its current conditions,
  since phase 2 redefines them); the D17 oracle's results on its acyclic corpus (linear and log,
  continuous and discrete), so
  phase 2 shows the oracle computes the same after its move.
- **Phase 3 (construction):** for the four pybind builders and
  `phasic::Graph::from_callback` / `extend` (through the test cppimport
  module): the serialized graph (keys, dtypes, edge order) of a corpus of
  callbacks including parameterized IPV edges, zero-probability IPV
  entries and numpy-state callbacks; a callback that raises (type and
  message); the three IPV validations' errors; the per-transition
  wrapper's behaviour (`__init__.py:~1525`: its `assert` validation, int
  coercion, and the prints at `:1546`, `:1552`).
- **Phase 3 (exception mapping):** a census of the `throw` sites in the C++
  layer and the bindings reachable from Python (Batch 0, by reading
  `phasic_pybind.cpp`, `phasiccpp.cpp` and the C error paths that raise
  through `ptd_err`), and for each one a triggering call with its Python
  exception type and normalised message pinned
  (`data/golden_p3_exceptions.json`, platform-independent). Phase 3's
  exception-mapping layer and `register_*()` split are checked against it.
- **Phase 4 (moments, variance, covariance, discreteness):** on a corpus
  spanning continuous, native DPH and was_dph, rewards none / 1-D / 2-D,
  per ROUTE: pybind (`_moments`, `_variance`, `_covariance`, discrete
  forms), FFI / GraphBuilder, Python `_continuous_to_discrete_moments`,
  `phasic::Graph::moments` / variance through a C++ test module,
  generated-C++ `moments_from_graph`, and the constant `pmf_from_graph`
  (`pmf_from_cpp` route); `moments(k)` up to k = 25 (the k >= 13 and
  k >= 21 gates), `expectation` on a discretized graph (OI-078), matrix
  export, and the discrete refusals' types and messages.
- **Files:** `_golden_p{2,3,4}.py`, `data/golden_p{2,3,4}.json`,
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
  that claims a cell without containing it fails). Limitation: the tags
  are written by the generators, so this is a consistency check between
  the table and the fixtures, not a proof that a tag is accurate; the
  generators set each tag from the same variables that build the cell.
- OI-065's July gaps (ctypes-JIT paths, multivariate PMF, discrete and
  cyclic cross-path, CDF/sojourn/Laplace, SCC numeric equivalence, sizes
  above 7 vertices, gradient equivalence) are each mapped to a cell, a
  fixture or a waiver. **The waiver list goes to the user at Batch 1's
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
  constant) in `data/graph_cache_keys.json`, computed with
  `_phasic_build_id` and the numpy version monkeypatched to fixed strings,
  so the pin covers the walker's part of the key (what phase 6 must keep);
  keyed by Python minor version. Exact on every host. A separate test
  pins that the real key changes when the build id changes. If Batch 1's
  dispatch shows a macOS walker key differs, the file gains a per-platform
  entry from the artifact, listed for the user.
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
  load. A job runs one (model, size). Where a pair cannot fit 2 h (the
  ~600k joint_prob construction and SVGD iteration are the likely cases;
  Batch 0 measures), it is split over K jobs, each
  interleaved with at least 2 runs per side; each job gives a ratio of
  medians B/A, and the pair's result is the median of the K ratios (never
  pooled raw times across jobs). Batch 0 measures the durations and fixes
  K per (model, size).
- **Later phases:** the phase-1 side of any later comparison is rebuilt
  from phase 1's merge commit in a worktree (the tool takes two trees);
  no installed tree is kept. The D15 before/after pairs (Batch 2) cover
  the families of the next item; their after-side records ARE the Batch 3
  baseline for those families, and Batch 3 measures only what Batch 2 did
  not (codec latency, `pmf_from_cpp`).
- **Families (master plan §4):** coalescent ~60k and ~200k; two_island
  ~20k; two-locus as large as the cap allows; joint_prob_graph
  construction and SVGD iteration at ~45k and ~600k or as large as the cap
  allows (discrete); an epoch (daisy) model with exposure; a formula-mode
  model; construction at 60k and 600k states.
- **Where:** D-3. An A/A run first (Batch 0), in both forms (one job,
  N = 5; and the split form, K jobs x 2 runs per side), gives the noise
  floor of each. The rule: a form whose A/A ratio deviates from 1 by more
  than a third of the 5% threshold (1.7%) is not used for gating; the
  numbers and the resulting choice go to the user at Batch 0's gate
  (D-3).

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

New workflows are separate files, so `native-tests.yml`'s `mode` input and
`scripts/gate/ci_matrix.py` (fact 16) stay unchanged.

- **`.github/workflows/golden-ab.yml` (built in Batch 0).** Dispatch only.
  Inputs: `before_ref`, `after_ref` (optional), `change` (the name of the
  exception file, optional), `fma` (`off`, `report`, `enforce`). A matrix
  over `macos-latest` (required) and `ubuntu-latest` (optional leg). It
  reaches GitHub per D-11.
  - **Mechanics:** ONE pixi environment, created from the `after_ref`
    checkout's lock (`before_ref`'s when alone); two checkouts; each ref is
    installed into that environment as `install-dev` does
    (`pip install --no-build-isolation --no-deps --force-reinstall
    <checkout>` with `XLA_FFI_INCLUDE_DIR` set, run through the
    environment's interpreter, not `pixi run install-dev`, which installs
    the manifest's own root), then the installed Python sources are
    checked against the checkout (SHA-256 of each installed
    `.py` file under the installed `phasic/` tree, subpackages included,
    equal to the checkout's `src/phasic/` counterpart; the compiled
    module is not in the checkout, so `_phasic_build_id` is not used), then run, then the next. Refs whose
    `pixi.lock` differ are refused with the explanation "lock change:
    A/B not applicable". A lock-bump commit is exempt from A/B and is gated
    by the tolerance comparison plus a cluster regeneration (§4.0);
    phase branches carry no lock change unless the sub-plan declares one. Every run is under `scripts/gate/runcap.py` with a
    memory cap sized for the runner (about 7 GB on `macos-latest`). Generator
    outputs go to the artifact directory, never into `tests/pytest/data`.
  - **What it runs on each ref:** every generator in the ref's registry
    (`tests/pytest/_golden_registry.py`; a ref without the registry runs
    none and says so), with the heap-perturbation re-run; the fixture
    comparison tests (the measured spread against the cluster files);
    and the FMA check of §4.1 per the `fma` input.
  - **Pass rule:** one-ref runs are report-only. With both refs, the
    exception file is `tests/pytest/data/ab_exceptions/<change>.json` read
    from `after_ref` (none if `change` is empty). The job FAILS if any
    value differs, or any value or generator exists in one ref only, unless
    each is listed in that file (entry kinds: changed with ulp, added,
    removed; each with its listed source and the user's approval note); it
    FAILS if a generator raises on either ref. `fma=enforce` applies §4.1's
    allowlist rule to `after_ref`; `report` only lists.
  - **Time:** Batch 1 measures the run time of all generators on each
    runner; if a leg would exceed 2 h, the legs are split per generator
    group (a matrix dimension).
  - **Use by later phases:** the `macos-latest` leg is a named gate step of
    every phase from 2 on (A/B of the phase's base and tip; master plan §4
    "A/B on the same platform", "CI runs the gates on arm64 and x86");
    written into master plan §4 and CLAUDE.md in Batch 5. Each phase's
    sub-plan names its `change` file.
  - **Output:** one artifact per leg with the generator outputs, the
    per-value A/B diff, the spread report, the fingerprints, both commit
    ids and `SHA256SUMS`.
- **Hand-off into the box.** The user pushes the branch, runs `gh workflow
  run golden-ab.yml --ref <branch> -f before_ref=<sha> -f after_ref=<sha>
  -f change=<name> -f fma=enforce`, then `gh run download <run-id> -D
  ~/phasic/.p1_artifacts/<run-id>/` on the host. `.p1_artifacts/` is added
  to `.gitignore`. The session treats the artifact as untrusted data: it
  reads it with `python -I` from a script kept outside that directory,
  checks `SHA256SUMS` and the recorded commits against the ones it asked
  for, and commits only derived records (diff tables) with the run id.
- **arm64 gate job (Batch 4).** A `macos-latest` job in a new
  `.github/workflows/arm64-gates.yml` on pushes to master, pull requests
  and dispatch (D-5; phase 3's G6 gate dispatches it before its merge): the `test_gate_*` files (golden comparisons at the tolerance,
  §4.0), `-m equivalence`, `test_jit_source_rule.py` and the cppimport
  tests (phase 3's G6 gate needs `pmf_from_cpp` to compile on macOS), and
  CTest with `test_c` expected to fail (OI-141) until fixed. OpenMP on
  macOS: Batch 0 checks whether the pixi environment provides it (no
  `llvm-openmp` dependency is declared today); the fingerprint records it.
- **`.github/workflows/sanitizers.yml` (Batch 4).** Pushes to master and
  dispatch (D-11).
  - **ASan/UBSan:** the extension built with `-fsanitize=address,undefined
    -fno-omit-frame-pointer` (CMake option `PHASIC_SANITIZE`, default
    OFF), the runtime preloaded, a named subset of pytest files (builders,
    elimination, FFI handlers, serialize, thread-local teardown),
    `detect_leaks=0`.
  - **TSan:** clang and `libomp-dev` (Archer), `OMP_TOOL_LIBRARIES` set
    for Archer, the extension built with `-fsanitize=thread`, the runtime
    preloaded, `vm.mmap_rnd_bits` lowered if the runner needs it (the
    clang-18 failure on Ubuntu 24.04), XLA held to one thread by the
    §4.0 launcher's canonical `XLA_FLAGS` (multi-thread Eigen off, plus
    the cap or affinity pin if Batch 0 finds one; otherwise D-10 (d)) with `parallel_compile=False` set before
    activation; the first dispatch records the XLA thread count, so the
    claim "only phasic's OpenMP threads run concurrently" is checked, not
    assumed; runs one batched FFI
    test file and the SCC parallelism smoke test with
    `OMP_NUM_THREADS=4`.
  - **Pass rule (both):** the job fails on any report not in a committed
    known-findings file (`scripts/sanitizers/known_findings.txt`, one
    entry per finding with its OI row). No `continue-on-error`. Its
    dispatch on the phase branch is a named gate step of phases 3-14 (the
    master plan's native checklist), written into master §4 and CLAUDE.md
    in Batch 5, so a new report fails before the merge; the push-to-master
    run is a second line.
  - Not probe-able on the cluster except ASan (Batch 0 probes an
    ASan-preloaded interpreter importing phasic and jax and running one
    FFI call, under runcap with `--no-rlimit` and the RSS watchdog plus
    Slurm `--mem`, because shadow memory counts against `RLIMIT_DATA`;
    fact 10). TSan's first dispatch is its probe; D-10 covers the outcome.

### 4.13 Supported platforms

Recorded in README and the master plan: Linux x86_64 and macOS arm64
supported and tested in the pixi build (the released manylinux_2_28 wheels,
`pypi-release.yml:63-75`, and the conda packages, `conda-release.yml:75`,
use other toolchains and are not tested); Linux aarch64 wheels built (QEMU,
GCC, not tested); Windows wheels built, core API only: the JIT routes
(`pmf_from_cpp`, `moments_from_graph`) assume `/tmp`, `g++`/`cc` and POSIX
`mmap` and are unsupported there (D-6). The user confirms from the last
release run that Windows wheels build and publish.

### 4.14 Notebooks

- **The list.** `scripts/nbscan.py` can list the cells that call phasic's
  numeric API, not their stored outputs (fact 16). The list handed to the
  user: (1) the cells using the two docs cppimport modules
  (`state-space.ipynb` cells 47-51, 56-57) if D-2 (b); (2) the statement
  that D15 changes the last digits of elimination read-outs on arm64, so a
  notebook re-executed on the laptop may print different last digits,
  with the scan's list of cells that print phasic read-outs. Shipped in §9
  at Batch 0.
- **Smoke.** Batch 5 runs the memory-capped execute-smoke
  (`scripts/nbsmoke.py`) on the cluster of `state-space.ipynb` and the
  notebooks the scan lists, on read-only copies. It shows that cells run;
  arm64 digit changes are covered by the D15 record.

## 5. Decisions for the user

- **D-1. Orphan installed libraries.** (a) Stop installing them, behind an
  option. (b) Keep installing and document them for C++ users. (c) In
  addition to (a): build them only for the native tests
  (`EXCLUDE_FROM_ALL`), saving two `phasic.c` compiles per install.
  **Recommended: (a) + (c).**
- **D-2. Docs-side C++.**
  - Cppimport modules: (a) unchanged (digits can differ from the
    extension's on arm64); (b) add `-ffp-contract=off` to their `cfg`
    (they share graphs with the extension, D20). **Recommended: (b).**
  - The three Rcpp examples (fact 14; D15's approved scope names "the Rcpp
    example"): (a) add
    `#pragma STDC FP_CONTRACT OFF` (clang) and
    `#pragma GCC optimize("fp-contract=off")` (GCC) before each
    `#include` of `phasic.c`, in all three, checked on the A/B dispatch by compiling a
    stub translation unit holding the same pragmas and `#include` (no R on
    the runner) and running the FMA check on it; this verifies the clang
    pragma only: the GCC pragma has no FMA to remove on x86 and clang
    ignores it, so it stays unverified unless an aarch64 GCC build is
    available (recorded as a limitation); (b) amend the master
    plan's D15 scope to leave all three out (compiled by R, outside
    phasic's build). **Recommended: (a)**, with (b) if the pragmas do not take
    effect.
  - The standalone example's documented command: listed for the user.
- **D-3. Benchmark protocol and place** (a change to master plan §4's
  "fixed machine, no other heavy process"). (a) x86_64 on cluster gen5
  nodes in non-exclusive jobs (whole nodes are excluded by the cost rule),
  each comparison interleaved in one job, or split over K jobs with per-job
  ratios combined by their median (§4.9); node and CPU recorded; a form
  is used for gating only if its A/A deviation is under 1.7% (a third of
  the 5% rule; the A/A numbers come to the user at Batch 0's gate); arm64
  only for D15's before/after, on the laptop by the user, same
  interleaving. (b) Everything on the laptop. **Recommended: (a)**, and the
  master plan §4 wording amended accordingly.
- **D-4. Fixture comparison and the arm64 gate.**
  (a) As §4.0 and §4.12: one reference host (the cluster), bitwise there
  and "regenerate" on a reference-field change; on other hosts per-class
  tolerances; bit identity on arm64 (and optionally on ubuntu) by the
  golden-ab A/B job, which fails on any unlisted change and is a gate step
  of every phase from 2 on. This needs an amendment of master plan §4:
  "environment difference (CPU and ISA, libm, numpy kernels, XLA target)"
  becomes a listed source for the cross-host tolerance classes, and the
  per-merge arm64 gate is the A/B job plus the tolerance comparison,
  replacing a bitwise arm64 fixture. The classes, their sources and
  bounds come to the user at Batch 1's gate with the measured spreads
  (three dispatches, so more than one runner CPU of the `ubuntu-latest`
  fleet is seen; each bound is the largest measured spread times 10, but
  not below the class's floor, where a class's floor is its starting
  proposal below) (a starting proposal: elimination read-outs r = 1e-13, s = 1e-15; FD
  gradients r = 1e-8, since a one-ulp forward change becomes ~1e-16/eps
  relative after division by 2 eps; libm-heavy and near-MPFR cells set
  from the measurement). (b) Two reference hosts (cluster and `macos-latest`),
  each with its own bitwise file, regenerated on every runner-image change.
  (c) Tolerance everywhere, no A/B job. **Recommended: (a).**
  **Amended by the user 2026-12-23 (review finding F1):** the s*m term
  (m = the largest magnitude in the same array) is dropped for arrays whose
  entries span many decades by nature: moments, per-vertex sojourn and
  waiting times, moment corrections (`PURE_RELATIVE_RE` in
  `_golden_common.py`). There each entry is compared purely relatively at
  its class's r, so moments 1-21 of a 25-moment array reaching 1e99 are no
  longer unchecked off the reference host. Distribution grids and gradients
  keep s*m. The bounds r are unchanged and no fixture is regenerated: the
  Batch 1 spreads were measured as pure relative differences, so they pass.
- **D-5. CI policy.** The arm64 gate job on pushes to master and pull
  requests, gates only (macOS minutes cost about 10x). The sanitizer
  workflow on pushes to master and on dispatch, failing on any report not
  in the known-findings file. **Recommended** as stated; alternative: the
  sanitizers on every pull request too.
  **Amended by the user 2026-12-23:** the `macos-latest` job twice never
  got a runner (runs 51062562233 and 51281152968, cancelled after 15
  minutes with no steps; a third waited). A green run of
  `scripts/gate/arm64_laptop.sh` on the user's Apple-silicon laptop counts
  as the arm64 gate, as does a green `arm64-gates.yml` run; the script runs
  the workflow's steps in its order and records commit, host and the
  fingerprint. The workflow stays in the repository (dispatch, and the
  push/pull-request triggers at the phase merge as planned), but a red or
  unstarted GitHub arm64 run no longer blocks a gate that has a green laptop
  run of the same commit. Phase gates 3-14 that name the arm64 gate take
  either.
- **D-6. Windows.** (a) Record as core-only and keep building wheels.
  (b) Stop building Windows wheels. **Recommended: (a).**
- **D-7. The existing bitwise records and OI-128.** (a) Port the fd golden
  generator (`experiments/fd_domain_steps/batch1/capture_golden.py`) into
  `tests/pytest/` beside `_fd_golden_cells.py`; regenerate
  `fd_domain_steps_golden.json` and `discretize_pins.json` on the
  reference host from TODAY's code. Their meaning ("the values of the
  code before Plan A" for the fd record, "what Python `discretize` did"
  for the pins) is carried by the existing darwin gates: on the laptop,
  `test_fd_domain_steps.py` and `test_gate_discretize_pins.py` pass
  bitwise on master today, so today's code reproduces those records
  exactly on darwin (the user runs both at Batch 0, commands in §9).
  Regenerating at the old source commits is not used: the records mix
  provenances (`f5afcaf2`, an uncommitted phase-0b tree, `800bd220`'s Bug-4
  refresh), the old trees predate R14 and the generator, and their locks
  differ from today's.
  For `discretize_pins.json`, per section (`build_records()`,
  `_discretize_pins.py:378-397`): `cases` (except `native_dph_input`),
  `errors`, `roundtrip`, `epoch_output` (one of OI-128's Linux xfails,
  `test_gate_discretize_pins.py:123-126`) and `callback_arg` are
  regenerated; `inplace` is regenerated from `INPLACE_CASES` (`build_records()` is changed to compute it; today's
  `discretize()`, which these records already pin, `:172-174`) and stays
  compared by `test_inplace_matches_record` (`:83-92`) under §4.0;
  only `cases.native_dph_input` (now an intended refusal, compared by
  error type) keeps its frozen darwin values as history, compared on no
  host. The conversion retires `EXPECTED_CHANGES`
  (`_discretize_pins.py:261-273`) and `ROUNDTRIP_EXPECTED_CHANGES`
  (`:214-217`) and the assertion `not any(want["is_aux"])`
  (`test_gate_discretize_pins.py:120`); the regenerated record holds
  today's intended values, so every field is compared. Their users
  change with them: `test_intended_changes_have_their_new_values`
  (`:135-148`) is replaced by an explicit test that
  `param_skip_existing`'s edges equal `param_fixed`'s;
  `test_gate_discretize_cpp.py:74`'s `EXPECTED_CHANGES` read is removed,
  so the C++ shim is now also compared on `param_skip_existing`'s edges
  (a new failure there is a finding for the user, not a fixture edit). The meaning claim covers only the fields the darwin pass
  compares today; the formerly skipped fields' values are today's by
  definition (they were the intended changes). The laptop run uses
  production XLA flags, not the launcher's; the cross-host tolerance
  comparison below covers that difference. The cluster values are
  also compared with the darwin records at their class's tolerance, and any value outside it is
  listed for the user. If the laptop run fails, the change of meaning
  (to "phase-1 code") comes to the user as a D-7 sub-decision before
  anything is regenerated; convert `test_fd_domain_steps.py`,
  `test_gate_discretize_pins.py` and `test_gate_discretize_cpp.py` to the
  §4.0 rules (done in Batch 1, before D15, so the arm64 A/B dispatch runs
  them on both heads). OI-128 closes: its Linux xfails become bitwise
  gates on the cluster (on `ubuntu-latest` and macOS they compare at
  their class's tolerance, and their arm64 bit identity is kept by the A/B
  job). The darwin
  records' history is kept in git. (b) Keep the darwin records as they
  are and only re-capture them after D15; OI-128 stays open.
  **Recommended: (a).**
- **D-8. `pmf_from_cpp` tolerances** (§4.11): the list, per read-out, with
  the measured difference and its source, comes to the user at Batch 3's
  gate.
- **D-9. Corpus-axis waivers and OI-065** (§4.7): the waiver list comes to
  the user at Batch 1's gate.
- **D-10. TSan outcome** (§4.12): if TSan gives no usable signal on the
  runner (Archer not loading, the shared runtime refusing to preload into
  CPython, or reports dominated by uninstrumented jaxlib and CPython
  frames that suppressions cannot separate): (a) drop the TSan job and
  record why; (b) keep a C++ driver under TSan that links the GraphBuilder
  batch path and `scc_compose.c` without Python (new scope, about 150
  lines); (c) keep the job with OpenMP off (it then checks only XLA-thread
  calls into the FFI handlers); (d) if XLA threads remain despite the
  launcher: keep the job with suppressions for reports whose stacks lie
  wholly in jaxlib, recording the XLA thread count. Decided when the first dispatch shows the
  outcome.
  **Decided 2026-12-23 (user): none of the fallbacks; the TSan job stays
  as built.** Run 51283256606 showed Archer, LLVM libomp and the TSan
  runtime loaded and 0 reports, so no fallback condition holds. A
  positive control (a deliberate OpenMP race reported) is not yet shown.

- **D-11. How the new workflows reach GitHub** (a dispatch works only for
  a workflow already on master, fact 16). (a) A small early merge to
  master, from a separate branch `ci/p1-workflows` holding only the three
  workflow files (dispatch-only triggers; the push and pull-request
  triggers are added at the phase merge) and their helper scripts (no
  `src/`, `scripts/gate` or lock change), on the user's word, BEFORE
  Batch 0 step 9's smoke dispatch, then pushed. The stored gate base stays
  valid: `gate_match` compares nine settings (tools hash, sizes,
  `run_suite`, durations, constraint, shards, wide, scale, lock;
  `scripts/gate/slurm/gate_match.py:117`), not the commit, and the merge touches none, so scripts/README.md's "new base
  when master changes" applies to source changes; Batch 5 amends scripts/README.md to say so. The
  Batch 0 steps 1-8 run on the phase branch cut from
  master as §0 says, and master is merged into the phase branch
  (`--no-ff`, local) right after the D-11 merge, so `--ref <phase
  branch>` finds the workflow;
  later edits to the workflows (e.g. Batch 1's leg split) are made on the
  phase branch, used by its dispatches, and reach master with the phase
  merge.
  (b) A temporary `push:` trigger on `refactor/p1-*` in each new
  workflow, removed before the phase merge (every push then runs them).
  (c) A `pull_request` trigger and a draft pull request for the branch.
  **Recommended: (a)**; later phases then dispatch them on their branches.

## 6. What runs where (commands written into §9 by the implementing
session when each is due)

- **Cluster (the assistant):** every x86_64 build, fixture generation,
  gate, benchmark and probe, as jobs.
- **Laptop (the user):** Batch 0: `test_fd_domain_steps.py` and
  `test_gate_discretize_pins.py` on master (D-7). Batch 2: the D15
  benchmark pairs
  (`scripts/bench/bench.py --pair <before-tree> <after-tree> ...`). The
  arm64 FMA check and the arm64 values come from the A/B dispatch, not the
  laptop.
- **GitHub (the user pushes, dispatches, downloads artifacts into
  `~/phasic/.p1_artifacts/<run-id>/`):** Batch 0: `golden-ab.yml` (after the
  D-11 step) with `before_ref` = master and `fma=report` (a smoke of the job and the hand-off;
  no generators yet, so it reports "none"; the FMA listing drafts the
  allowlist). Batch 1: `golden-ab.yml` with
  `before_ref` = the Batch 1 head (the spread measurement). Batch 2:
  `golden-ab.yml` with `before_ref` = the pre-D15 head, `after_ref` = the
  D15 head, `change=d15`, `fma=enforce`. Batch 4: dispatches of `arm64-gates.yml` and
  `sanitizers.yml`. Batch 5: a `native-tests.yml` run on the merge
  candidate.

## 7. Batches

**Gating:** every cluster gate uses master's `scripts/gate` (the tools of
the stored base) and setup A, declaring new test files with `--new-file`.
Because D15 is expected to change no x86_64 bits, the master base serves
every batch; if a batch's x86 diff is not empty, the gate becomes setup B
against master. **Budget:** Batch 0 step 10 estimates the submissions per
batch against 100 a day.

### Batch 0: inventory, tools, de-risk (no change to `src/`)

1. Re-check §3 of the master plan on master; findings table.
2. Re-read §2's references; list every committed bitwise record (grep for
   `hex()`, `fromhex` and `"platform"` under `tests/`), every cppimport
   module and compile command with its flags, the release and conda
   workflows' use of `lib/`, the macOS OpenMP dependency, the
   `warnings.warn` census, the callback-mode cache round-trip test, the
   `throw` census for §4.6 phase 3.
3. MSVC `/fp` facts (documentation).
4. The MPFR signal; the `.text` comparison method on two builds of one
   commit.
5. `scripts/bench/` committed with its self-test; the A/A runs in both
   forms; the durations of the largest pairs and K per (model, size).
6. ASan feasibility probe on the cluster (§4.12). The launcher
   (`_golden_env.py`) with its checks: `SLURM_CLUSTER_NAME` in jobs (§4.0),
   the XLA cap flag or the affinity fallback and the thread counts with
   and without (§4.0), the import order.
7. Plan A grid rerun on master, diffed against the committed jsonl; the
   known-diffs allowlist; refusal-matrix enumeration and run time.
8. Notebook scan (§4.14).
8b. The user's laptop run of `test_fd_domain_steps.py` and
    `test_gate_discretize_pins.py` on master (D-7).
9. `golden-ab.yml`, `arm64-gates.yml` and `sanitizers.yml` skeletons
   (dispatch-only), the FMA driver and the generator registry (empty), on
   branch `ci/p1-workflows`; D-11 (recommended: its early merge to master
   on the user's word); then the user's smoke dispatch
   (`fma=report` on master) and artifact hand-off; the list of
   functions holding FMAs drafted from it.
10. Budget estimate.
- **Gate:** findings in §9. To the user: the A/A numbers (D-3), the Plan A
  known diffs, the notebook list, the drafted FMA function list, the
  laptop run's
  result (D-7). Each probe decides its item or comes to
  the user if it changes the plan.

### Batch 1: frozen gates and fixtures, on today's code

1. The generators and tests of §4.3-§4.8, registered in
   `_golden_registry.py`; D-7's port and conversion.
2. Reference fixtures generated on the cluster (the four §4.0 determinism
   runs) and committed.
3. Mutation checks; heap-perturbation runs; the full refusal matrix as
   jobs.
4. Three A/B dispatches on the Batch 1 head (user): the spread of
   `ubuntu-latest` and `macos-latest` against the reference files, the run
   times per generator, the subprocess cost per fixture file, whether any
   graph-cache key differs on macOS.
- **Gate:** cluster suite gate (setup A, new files declared) shows only
  new passing tests, D-7's converted xfails passing, and the removed or
  renamed test ids listed in advance in §9 (the conversion to one
  subprocess per fixture file and the retired `EXPECTED_CHANGES` test); the refusal matrix
  CLI passes. To the user: the measured spreads with the D-4 bounds, and
  the D-9 waiver list, the tolerance classes (D-4).

### Batch 2: D15 and the orphan libraries

1. Before: x86 `.text` hash and FMA count.
2. D15 (CMake, `_jit_commands`, the test cppimport modules, the ASan
   script, D-2); D-1 with its install-tree test.
3. After, x86: `.text` identical, FMA 0; every generator re-run on the
   cluster, value sections byte-identical to Batch 1's.
4. After, arm64 and ubuntu: the A/B dispatch (`before_ref` pre-D15 head,
   `after_ref` D15 head, `change=d15`, first with `fma=report`): its
   listing sets the allowlist counts and the source-line check runs; the
   per-value diff on `macos-latest` becomes `ab_exceptions/d15.json` (the D15
   exception record, approved by the user); the re-run with it and
   `fma=enforce` passes; the ubuntu leg's diff must be empty (same environment both
   sides, no FMA on x86); the Rcpp stub check (D-2). Informative: whether
   the linear-mode elimination read-outs are bitwise equal between
   `macos-latest` and the cluster after D15 (D15's stated purpose), recorded.
5. Benchmark pairs before/after (x86 on the cluster; arm64 by the user on
   the laptop).
- **Gate:** cluster suite gate (setup A, the same `--new-file` set as
  Batch 1) with no outcome change relative to Batch 1's gate; the A/B
  results; the user's approval of the FMA allowlist counts and of
  `d15.json`; the
  benchmark within 5% or the difference listed in the exception for the
  user.

### Batch 3: baselines

1. The families not covered by Batch 2's after-side records (§4.9).
2. Codec latency (§4.10); `pmf_from_cpp` tests and baseline (§4.11).
- **Gate:** raw records and tables committed; the D-8 list to the user.

### Batch 4: CI and platforms

1. `arm64-gates.yml` and `sanitizers.yml` (§4.12), the known-findings file
   from their first dispatches.
2. Platforms record (§4.13).
- **Gate:** the user dispatches; every job green against its rules; D-10
  if TSan gives no signal. The arm64 gate may be a green laptop run
  (`scripts/gate/arm64_laptop.sh`, D-5 as amended 2026-12-23).

### Batch 5: records, final gates, review, merge

1. Records: master plan §5 row 1, §3 header and the §4 benchmark wording
   (D-3); OPEN-ITEMS (OI-065 per D-9, OI-128 per D-7, new rows); CLAUDE.md
   (fixtures, baselines, how to regenerate, the refusal-matrix CLI as a
   gate step); master plan §4 also gets the golden-ab and sanitizer gate
   steps of every later phase and the D-4 amendment (listed sources);
   scripts/README.md's stored-base rule amended (D-11); findings.
2. Final gates on the merge candidate: cluster suite gate (setup A against
   the master base, or B if any x86 diff); the refusal-matrix CLI; a
   `native-tests.yml` run (user); the notebook execute-smoke (§4.14).
3. Adversarial implementation review; its findings folded in.
4. Merge on the user's word, `--no-ff`; afterwards a new stored base and
   the annotated playground tag `ssot-phase-1` on the merge commit (user
   decision 2026-12-14: every phase merge is tagged `ssot-phase-<n>`, not
   a `v…` tag, so nothing is built or published; the user pushes it).

## 8. Risks

- **Fixtures pin wrong behaviour.** By design; known defects carry their
  OI number (§4.0).
- **The reference environment drifts** (OS image, compiler, pixi.lock).
  The test fails with "regenerate", never silently; regeneration must
  reproduce the old values or list the difference.
- **Scope.** Phase 1 is wide; every batch is useful alone, and the master
  plan's stop-point rule ("fixes and gates only") holds after any batch.
- **Sanitizer jobs without signal.** ASan is probed in Batch 0; TSan's
  outcome is D-10.
- **Benchmark noise on shared nodes.** Interleaving and the A/A rule
  (§4.9, D-3).
- **Dependence on the user for GitHub and the laptop.** Each batch's
  cluster work runs first, so each hand-off is one list.

## 9. Findings

### Batch 0 step 1: master plan §3 re-checked at `d25683f8` (src = master `6c998e6e`)

Read-only re-check of every §3 row (one reviewer agent; line numbers mapped
with `git diff -U0 256c788a..HEAD` and each mapped line checked). Since
`256c788a`: 14 files under src/api/CMake changed in 19 commits (Plan A,
phases 0b-0d). Rows whose FACTS changed:

1. **Moment recurrence (phase 4):** the 32-bit `fac()` and the `long`
   factorial are gone (`6c852cec`, OI-088); both use the double
   `phasic_factorial` (`phasiccpp.h:54-63`, `phasic_pybind.cpp:268`). Four
   other factorial copies remain (OI-149).
2. **serialize / from_serialized (phase 5):** the reader refuses unknown
   top-level keys (`340e9e0a`); still no version field.
3. **User C++ models (phases 0d/12):** `load_cpp_builder` raises in both
   entry points (`e4384efa`); the `pmf_from_cpp` JIT hardened (`b38a9ed2`);
   4 cppimport tests (not 2) and the G5 fingerprint guard.
4. **discretize / widening / theta layout:** OI-033 DONE (`64acf6a8`); no
   phase-0c residual.
5. **Orphan installed libraries (phase 1):** the orphan claim holds
   (`CMakeLists.txt:48-52`, `:74-78`); the used `phasic/include/jit` tree
   (`:420-431`) is separate.

Claims already wrong at `256c788a`: `compute_repository` is not a
serialize-dict consumer, and the consumer list is incomplete
(`ffi_wrappers.py:652`, `:674`, `:734`, `:851`, `:1004`,
`hierarchical_trace_cache.py`); `joint_sojourn_graph` returns a Graph
(`epoch_context()`, `__init__.py:12441`, returns the EpochContext);
`auto_t` (`:13311`) and the `_c_trace_get_*` getters
(`phasic_pybind.cpp:3977-~4130`) lie outside their cited ranges; the
rewarded discrete variance is at `phasic_pybind.cpp:396` (was cited
`:393`, off by one already). `clear_caches()` also imports
`hierarchical_trace_cache` (`model_export.py:123`), not in the
public-API list.

All other rows: lines moved only. Today's references per row: Live tape
`phasic.c:1915`; `compute_trace` `__init__.py:11126`, `_ensure_trace`
`:2363-2387`, commented callers `:2791-2926`; public trace exports `:415`,
`:417`, `:439`, `cache_trace` `:2047-2062`; callback builders
`phasic_pybind.cpp:433-662`; variance/covariance `:286-422`,
`phasiccpp.h:787-888`; discrete correction `__init__.py:806-849`,
`graph_builder.cpp:836`, FFI `graph_builder_ffi.cpp:641`, `:668`, `:884`,
`:957`, `phasic.c:11756-11804`; rewarded moments `graph_builder.cpp:1000-1030`;
discreteness `__init__.py:2810-2815`, `:3061`; matrix export
`phasic_pybind.cpp:3297`, `:3383`; emitter `__init__.py:1201-1328`; graph
state clone `:11027-11048`, `_WIDEN_CARRIED_ATTRS` `:11054-11058`, C++
members `phasiccpp.h:288-294`; serialize `_graph_serialize.py:230-255`,
`:728-764`; add_epoch `__init__.py:3481`; joint_prob_graph
`:11439-12078`; epoch family `:12079`, `:12284`, EpochContext `:13153`;
joint_prob_table `:13136`; cache paths `phasic_pybind.cpp:3685`,
`phasic.c:3948-3972`; FFI handlers `graph_builder_ffi.cpp:404-2217`,
`:2466-2597`; load_cpp_builder `__init__.py:13459-13532`,
`phasic_pybind.cpp:5143-5148`; pmf_from_cpp `__init__.py:4723`; SCC order
`scc_compose.c:355-379`; builders `phasic.c:7470`, `:7850`, `:8260`,
`:8767`, `:9277`; profile `__init__.py:10956`. The master plan's §3 is
updated with these in Batch 5 (§3 header to the phase-1 merge commit).

### Batch 0 step 3: MSVC

VS2022 17.0 and later generate no floating-point contractions under the
default `/fp:precise` (only `/fp:contract` or `/fp:fast` enable them);
there is no flag to add. D15 needs no MSVC change. Sources: Microsoft's
`/fp` reference
(https://learn.microsoft.com/en-us/cpp/build/reference/fp-specify-floating-point-behavior?view=msvc-170)
and the C++ team blog
(https://devblogs.microsoft.com/cppblog/the-fpcontract-flag-and-changes-to-fp-modes-in-vs2022/).

### Batch 0 step 2: inventory

- Committed bitwise records under `tests/`: `fd_domain_steps_golden.json`
  (with `_fd_golden_cells.py`, `test_fd_domain_steps.py`),
  `discretize_pins.json` (`test_gate_discretize_pins.py`),
  `test_gate_r14_determinism.py` (in-process). No others.
- Compile commands: the four test cppimport modules (`-std=c++17`), the
  two docs modules (`cpp_callback_construction.cpp:113` sets `-std=c++17`,
  `cpp_state_spaces.cpp` none), three Rcpp examples, the ASan script
  (`c++ -O0 -g`). As fact 14.
- Release and conda workflows: nothing packages `lib/` or the include
  copies (grep of `.github/workflows/*.yml`), so D-1 (a) affects no
  workflow.
- OpenMP: `find_package(OpenMP)` (`CMakeLists.txt:205`), optional; no
  `llvm-openmp` dependency in `pyproject.toml`; macOS builds without it
  unless the toolchain provides it (recorded per fingerprint).
- `warnings.warn` census: 25 sites (`__init__.py` 7, `svgd.py` 6,
  `svgd_config.py` 5, `state_indexing.py` 2, `cache.py` 2, one each in
  `model_selection.py`, `mcmc.py`, `_graph_reward_validation.py`).
- `throw` census (C++ layer and bindings): `phasic_pybind.cpp` 60,
  `phasiccpp.cpp` 70, `phasiccpp.h` 29, `graph_builder.cpp` 23,
  `graph_builder_ffi.cpp` 9, `scc_graph.cpp` 6; by type 124
  `std::runtime_error`, 47 `std::invalid_argument`, 10 `wf_err`, 4
  `std::out_of_range`, 1 `std::bad_alloc`, 1 `py::error_already_set`. The
  per-site record (`golden_p3_exceptions.json`) is built in Batch 1.

### Batch 0 steps 4 and 6: probes (cluster, worktree p1 at `d25683f8`)

- **Reference-host classifier:** jobs see `SLURM_CLUSTER_NAME=genomedk`
  (job 13006266, partition `short`); the session itself does not. The
  classifier uses it with the CPU model.
- **XLA threads** (job 13006266, 4-CPU job, a jit matmul after phasic's
  activation): with the canonical `XLA_FLAGS` 3 `llvm-worker` threads and
  20 threads in all; adding `--xla_cpu_multi_thread_eigen=false` changes
  neither count; pinning the process to one CPU with
  `os.sched_setaffinity` before jax loads gives 1 `llvm-worker` and 6
  threads in all. No intra-op cap flag was found or guessed. Decision per
  §4.0: the launcher uses the affinity pin (kept for the whole
  subprocess); the 2-CPU and 4-CPU determinism runs remain the check.
- **MPFR signal** (jobs 13006880, 13006926): C log messages reach Python
  only after `phasic_pybind._c_log_set_callback(...)` and
  `_c_log_set_level(20)`; nothing in phasic installs them. With them, a
  forced run logs "Auto-activating MPFR for moment computation" and
  "MPFR-A: consuming double PRC at 128-bit precision"; every elimination
  logs "Conditioning summary: ... condition=..." with the condition number.
  The generator records both. The condition is max/min of the tape's
  multipliers: a chain with rates 1e-8 and 1e8 gives only 1e8, so the
  naturally-crossing cell needs a larger spread (Batch 1 picks it and
  checks the message).
- **Forcing MPFR:** `PHASIC_FORCE_MPFR=1` in the shell makes
  `import phasic` raise `PTDConfigError`, and any other value is removed
  at import (new OI-163). The forced cell therefore uses
  `phasic.configure(high_precision_mode='always')` (which sets the
  variable the C side reads), not the shell variable as §4.0 says.
- **Launcher** `tests/pytest/_golden_env.py` (job 13007402, 4-CPU job,
  started with `PHASIC_DYN_ORDERING=1`, `XLA_FLAGS` device count 8 and
  `OMP_NUM_THREADS=7` inherited): the classifier gives the three cases
  right (reference + match True; reference + changed CPU False; other
  host False; the job itself True); importing phasic before `launch()` is
  refused; inherited route variables are cleared; two runs record the same
  `XLA_FLAGS` (the canonical string), device count 1 and bitwise-equal
  values; pinned: 1 `llvm-worker` and 5 other threads, unpinned 2 and 17;
  `force_mpfr=True` logs the MPFR messages. **Deviation (OI-164):**
  `import phasic` already imports jax (`__init__.py:353` ->
  `method_of_moments` -> `svgd.py:18`), so `_ensure_jax_active()` always
  takes the `sys.modules` short cut and `jax_config`'s `apply()` never runs
  (spy, job 13007425). §4.0's "phasic's activation path runs" cannot hold
  without a `src/` change; the launcher records the effective flags,
  which are the canonical string. Fact 8's description of what phasic
  adds to `XLA_FLAGS` on activation does not hold in ordinary use.
- **Callback-mode graph-cache round trip** (step 2): no test pins it (the
  only test with the "no weight_callback set" message,
  `test_callback_svgd_kwarg.py`, is about the svgd kwarg). Batch 1 adds
  it (§4.8).
- **`.text` comparison** (jobs 13006266, 13006582): two builds of one
  commit in the SAME directory give byte-identical extensions (`.text`
  SHA-256 and the whole file). Builds in different directories differ
  in `.text` (same size) because path strings in `.rodata` (+0x220 bytes)
  shift RIP-relative offsets. Rule for Batch 2: before and after are built
  in the same worktree directory; the `.text` hash (`objcopy -O binary
  --only-section=.text`) is the comparison. The x86_64 extension has 0
  FMA instructions (confirmed).
- **ASan probe** (job 13006970, throwaway worktree `p1-asan` at
  `d25683f8`): `install-dev` with `CFLAGS/CXXFLAGS=-fsanitize=address,
  undefined -fno-omit-frame-pointer -g -O1` builds in 85 s (peak 4.5 GB);
  the extension links libasan. An interpreter with the system gcc-13
  libasan and libubsan preloaded (`detect_leaks=0`) imports phasic and
  jax, runs a jit FFI `pmf_from_graph` call, its gradient and
  `expectation()` with the same values as the normal build and no
  sanitizer report, in 8 s. Peak virtual size 20 TB (ASan's shadow
  memory), so the run needs `runcap --no-rlimit` with the RSS watchdog
  only, as §4.7 assumed. Feasible for Batch 4 on the cluster.

### Batch 0 step 7: Plan A grid rerun

`scripts/gate/plan_a_grid.py` on worktree p1 (job 13006282, 25 processes,
260 s, runcap `--mb 5000`): 127 g1 rows and 14 g2 rows, the same cells as
the committed jsonl (Plan A Batch 0, `21adec0a`, run on macOS). 71 cell
values differ, all written with their cause to
`tests/pytest/data/plan_a_known_diffs.json`:
- 59: gradient columns at slot values 0 and 5e-8 now succeed where they
  raised (e.g. `RAISE:neg(other)` -> `ok`). Cause: Plan A Batch 1
  (`a7fa7839`, domain-aware FD probes) came after the committed grid.
  Inferred from the commit order and the columns affected; not traced
  per cell.
- of those, 4 are daisy-chain sites (`dcjp`, `dc_exp`, `dc_noexp`,
  `dc_gran`) at slot 3: the gradient at 0 now returns `ok(nan)` instead of
  raising. **For the user:** a NaN gradient without a raise at a
  boundary value.
- 12: `formula_div` at slot value 5e-8 (rate 2e7) now raises
  `std::bad_alloc` in 6 sites (forward and gradient) where it was `ok`.
  Cause: the memory cap; the uniformization granularity is ~4e7 and the
  macOS run had no memory limit. These cells measure memory, not a
  refusal rule; the refusal matrix (§4.3) records them as
  `memory-bound` with the cap, so a cap change is not a refusal change.

### Batch 0 step 5: benchmark tool, A/A, durations, K

Tool `scripts/bench/` (self-test job 13006281 passes: a side slowed by
0.2 s inside its timed section is flagged, A/A is not). Two tool defects
found and fixed while measuring: the SVGD per-iteration time was the
difference of two whole fits 4 iterations apart, whose setup noise gave
negative times; it is now 40 iterations apart with the raw fit times kept.
The cyclic families' parameterized forwards exceed the job caps (OI-159,
OI-160), so they are benchmarked with constant rates (`island_c`,
`twolocus_c`, rates c . [1, 0.5], `expectation()` on a fresh clone, as
phase 0b did; the constant build matches the parameterized expectation
exactly at small size, job 13007077).

**A/A (D-3), gen5, 2-CPU jobs, worktree p1 against itself:**

| model, size | one job, N=5 | split, K=3 x 2 per side (per-job ratios) |
|---|---|---|
| coal 43 (63,262 v), forward | 0.9891 (1.1%) | 0.9966 (1.0149, 0.9966, 0.9875) |
| svgd_joint [6,5] (18,910 v), one SVGD iteration | 1.0380 (3.8%) | 0.9911 (1.044, 0.9529, 0.9911) |

By the 1.7% rule: the forward passes in both forms; for the SVGD
iteration only the split form passes (its single jobs reach 4.7%), and
the per-iteration time differs 2x between nodes (0.09 s vs 0.18 s), so
raw times are never pooled across jobs. One A/A run per form; to the user.

**Durations** (one run, reps 1-3, gen5, 2 CPUs; time = median per
repetition; RSS = peak):

| model, size | vertices | build | timed quantity | RSS |
|---|---|---|---|---|
| coal 43 | 63,262 | 13.8 s | forward 0.31 s | 0.8 GB |
| coal 50 | 204,227 | 56.8 s | forward 1.17 s | 2.2 GB |
| island_c 20 | 24,843 | 27.0 s | expectation 1.24 s | 1.0 GB |
| twolocus_c 10 | 59,522 | 33.3 s | expectation 10.8 s | 2.3 GB |
| twolocus_c 13 | 151,959 | - | killed at the 38 GB data cap and again at 60 GB (SIGSEGV at peak RSS 42.8 GB, VSZ 60.9 GB, after 31 min; OI-159) | >60 GB |
| jointprob [6,6] | 39,603 | - | construction 1.49 s | 0.4 GB |
| jointprob [7,7] | 604,364 | - | construction 23.4 s | 0.7 GB |
| svgd_joint [6,6] | 39,603 | - | 0.32 s / iteration | 1.4 GB |
| svgd_joint [7,7] | 604,364 | - | 5.0 s / iteration (fits of 2 and 42 iterations: 113 s, 313 s) | 11.4 GB |
| svgd_epoch [4,3] | 168 | - | 3.3 s / iteration | 1.6 GB |
| svgd_formula 10 | 43 | - | 11.5 s / iteration (linear mode, same graph: 0.60 s) | 2.2 GB |

Joint-prob sizes for the targets: [6,6] = 39,603 (~45k) and [7,7] =
604,364 (~600k) (survey job 13007114: [5,6] 5,597; [5,8] 14,755; [6,8]
133,663; [8,5] 684,226; [8,6] 1,946,732 built in 83 s).

**Profiled (user request; cProfile jobs 13034614-17, factor runs
13034699/700, gen5, 2 CPUs, 20 particles):**

- *Formula mode is not slow.* Same 43-vertex coalescent, same data:
  linear 0.610 s per iteration, formula `c0*t0` 0.615 s, formula
  `(c0*t0)^2` 4.46 s. The benchmark's first formula squared the rates
  (largest exit rate 2025 instead of 45); both modes take the same route
  (pybind `GraphBuilder` forward per particle through `pure_callback`,
  `__init__.py:9340`, plus the FD backward `_one`, `:8917`), with the same
  ~70 forward calls per profiled fit, 0.05 s each in linear mode and ~1 s
  each with squared rates. The uniformization PDF's cost follows the
  largest rate (pybind `pdf` at 200 times: 3.4 ms at rate 45, 13.2 ms at
  2025); the profiled fit spent 73 of 90 s there. Unexplained: the
  squared-rate fit's setup (fit of 2 iterations 76 s against 3.5 s). The
  bench model is now `c0*t0*t0` (nonlinear, the linear rates at the data's
  theta).
- *The epoch model's cost is the number of distinct exposure values.*
  168-vertex continuous joint-prob graph, 50 observations, per iteration:
  no epochs 0.014 s; `epoch_starts=[0.0]` 0.012 s; 3 epochs 0.095 s;
  3 epochs with exposure of 1 / 5 / 50 distinct values 0.089 / 0.355 /
  3.275 s (linear in the count, ~65 ms per value); 1 epoch with 50
  distinct values 0.035 s. In cProfile 40 of 44 s are inside XLA
  execution (the daisy-chain FFI). From the source (`__init__.py:5800-6060`):
  each distinct value is one daisy chain per particle (deduplicated by
  `np.unique`, documented with the advice to round exposures), and the FD
  backward re-runs the whole batch twice per free slot (3 free here), so
  20 x 50 x 7 = 7,000 chains per iteration, ~0.47 ms each on 3 epochs
  against ~12 us per chain on one epoch (inferred from the counts, not
  measured per chain). The bench model now uses 5 distinct values.
  Real data with per-locus tree spans has many distinct values, so the
  production cost of this path is O(particles x distinct exposures x
  (1 + 2 x free earlier-epoch slots)); the exact final-epoch gradient
  (`exact_final_grad`) removes only the final epoch's FD.

**K per (model, size)** (pair = A and B interleaved, N=5 per side; split
pairs 2 runs per side per job):

| model, size | one side-run | pair | K |
|---|---|---|---|
| coal 43 / coal 50 | ~20 s / ~75 s | ~4 / ~13 min | 1 / 1 |
| island_c 20 | ~35 s | ~6 min | 1 |
| twolocus_c 10 (largest that fits: 13 exceeds the 64 GB job maximum even with constant rates) | ~70 s | ~12 min | 1 |
| jointprob [6,6] / [7,7] construction | ~10 s / ~90 s | ~2 / ~15 min | 1 / 1 |
| svgd_joint [6,6] | ~95 s (reps 3) | ~16 min | 1 |
| svgd_joint [7,7] | ~16 min (reps 2) | ~2.7 h | 3 |
| svgd_epoch [4,3] | ~8 min (reps 3) | ~78 min | 1 |
| svgd_formula 10 | ~11 min (reps 1) | ~1.9 h | 3 |

### Batch 0 step 10: budget estimate

Submissions are walls' 100 a day; cost at 0.40 DKK per CPU-hour or per
8 GB-hour (the larger). Estimates from today's measurements, not
measured end to end:

| batch | main jobs | submissions | cost |
|---|---|---|---|
| 0 (rest) | twolocus_c retry, refusal-matrix timing | ~3 | <1 DKK |
| 1 | generators x 4 determinism runs (arrays), mutation and heap-perturbation runs, full refusal matrix (~145 process groups as a few arrays), suite gate (13 jobs), reruns | ~50 | ~25 DKK |
| 2 | before/after builds, generator rerun, bench pairs (9 with K=1, 2 with K=3 -> 15 jobs), suite gate | ~35 | ~15 DKK |
| 3 | codec latency, pmf_from_cpp baselines | ~8 | ~5 DKK |
| 4 | ASan/UBSan runs on the cluster | ~6 | ~5 DKK |
| 5 | final suite gate, refusal matrix, smoke | ~20 | ~5 DKK |

About 120 submissions over at least four days and about 55 DKK; the
largest uncertainty is Batch 1's reruns. GitHub dispatches (user) are not
counted.

### Batch 0 step 9: CI workflows (branch `ci/p1-workflows`)

`80c5c53b` adds `golden-ab.yml`, `arm64-gates.yml`, `sanitizers.yml`
(skeleton) and the helpers in `scripts/fixtures/`, all dispatch-only.
One adversarial review (Opus, read-only) found 1 blocker, 5 majors and 11
minors; fixed in `290cfb21` and re-tested on the cluster (job 13007029):
- blocker: scikit-build-core strips the installed extension, so FMAs were
  attributed to the nearest exported symbol. Now installed with
  `install.strip=false` and `-g`.
- the §4.1 source-line rule was missing: `fma_check.py --srcline`
  (enforce only) fails on an FMA whose source line is not `arm_neon.h` or
  under `Eigen/`, or that has no source line (tested on synthetic objects:
  a phasic-source FMA fails even when allowlisted; an Eigen-header FMA
  passes; the same object without debug info fails).
- `ab_compare.py`: per-element flattening of lists (per-value ulp), a
  whole generator can be listed as added/removed, a "changed" entry needs
  an exact integer ulp, duplicate entries are an error.
- arm64 CTest judged by exit codes (a crash in another test failed to
  fail the job).
- not done in Batch 0, for Batch 1's edit of the workflow on the phase
  branch: the heap-perturbation re-run and the spread comparison of
  §4.12 (they need the generators).
- minors fixed: ref inputs must be branches or full shas; enforce on a
  one-ref run refused; runcap around install and FMA targets; generators
  run with `-E -s` so they can import the launcher; fingerprint compares
  environment fields plus a hash of the installed distribution list and
  only reports `build_options` (ref-dependent). Not fixed: `mpfr` in the
  fingerprint comes from `get_available_options()`, which does not probe
  the build (`config.py:97-105`); Batch 1 reads it from the extension.

### Batch 0 step 9: smoke dispatch (run 49358640760, master `3680ece4`, `fma=report`)

GitHub has retired the `macos-14` image ("The configuration
'macos-14-arm64-us-default' is not supported"), so the macOS job never
started; all workflows (and this plan's text) now use `macos-latest`
(merge `bb76f1a0`, also `pypi-release.yml`'s arm64 wheels), with the
image recorded in each run's fingerprint. Only the
`golden-ab-ubuntu-latest` artifact arrived (checksums verify;
registry present and empty, so no generators ran). No macOS artifact:
the macOS job evidently failed before writing its output (log pending
from the user).
- **x86_64 on `ubuntu-latest` has FMAs.** The runner image is a newer
  Ubuntu (glibc 2.43, system GCC 15.2.0); its build of the extension holds
  145 FMA instructions and 18,983 VEX instructions (1,842 on ymm
  registers, BMI2 present), and the `pmf_from_cpp` JIT library 121 FMAs,
  all with no `-march` flag in CMake or `_jit_commands`. The cluster's GCC
  13.3 build has none. Inferred: the runner's GCC targets x86-64-v3 by
  default (not checked against Ubuntu's documentation). Consequence for
  Batch 2 step 4: "the ubuntu leg's diff must be empty (no FMA on x86)"
  does not hold on this image; D15 will change ubuntu-leg values too.
  To the user (plan change).
- **The listing was attributed to the wrong functions:** the extension was
  still stripped. `pybind11_add_module` (`CMakeLists.txt:311`) strips the
  module itself through `CMAKE_STRIP` in release builds, which
  `install.strip=false` does not reach. Fixed on `ci/p1-workflows`
  (`5944ef3a`, `CMAKE_STRIP` set to `true`); verified on the cluster (job
  13054800): same commit, same directory, `.text` byte-identical to the
  plain build, 2,376 local symbols and debug info kept.
- **Draft FMA list (x86_64, ubuntu-latest, JIT library, which has full
  symbols):** `ptd_b3_moments_core` 26 (+1 cold), `ptd_moments_grad_theta_dph`
  26 (+1), `ptd_moments_grad_theta_log` 13 (+1),
  `ptd_moments_grad_theta_formula` 12 (+1), `ptd_b3_sojourn_grad_core` 8,
  `ptd_expected_sojourn_time_subset` 6, `ptd_wf_grad_theta` 6,
  `ptd_expected_sojourn_time` 5, 2 each in `_ptd_graph_reward_transform`,
  `ptd_dph_stirling2` and the four `..._comp_graph[_dyn|_parameterized[_off]]`
  builders, 1 each in `ptd_evaluate_trace`, `ptd_expected_waiting_time`
  and the model's `build_model`.
- **Rerun (run 49378681053, master `bb76f1a0`):** the extension now keeps
  its symbols and debug info. x86_64 (`ubuntu-latest`) extension, 145 FMAs
  in 28 functions: `ptd_b3_moments_core` 26 (+1 cold),
  `ptd_moments_grad_theta_dph` 26 (+1), `GraphBuilder::continuous_to_discrete_moments`
  17, `ptd_moments_grad_theta_log` 13 (+1), `ptd_moments_grad_theta_formula`
  12 (+1), `ptd_b3_sojourn_grad_core` 8, `ptd_expected_sojourn_time_subset` 6,
  `ptd_wf_grad_theta` 6, `ptd_expected_sojourn_time` (OpenMP body) 5,
  2 each in `_ptd_graph_reward_transform`, `_variance_discrete`,
  `ptd_dph_stirling2` and the four elimination-graph builders, 1 each in
  `_covariance`, `_covariance_discrete`, `_variance`, `d_stirling2`,
  `GraphBuilder::compute_weight`, `ptd_evaluate_trace`,
  `ptd_expected_waiting_time`, `ptd_graph_ex_absorbation_time_comp_graph_mpfr`.
  JIT library as before (121); cppimport module 0. The CI macOS leg got no
  runner twice ("not acquired by Runner of type hosted", 15 min, arm64
  capacity); retried later for Batch 2.
- **arm64 list from the user's laptop** (2026-12-14, master `bb76f1a0`,
  Apple M1 Pro, macOS 27.2, Apple clang 21.0.0, built with `-g` and the
  strip no-op; `~/phasic/.p1_artifacts/laptop/`): extension 91 FMAs in 27
  functions: `ptd_b3_moments_core` 34, `ptd_expected_sojourn_time_subset` 7,
  `ptd_b3_sojourn_grad_core` 7, `ptd_wf_grad_theta` 6,
  `ptd_mph_random_sample` 5, 2 each in `_variance_discrete`, three
  elimination-graph builders, `_ptd_graph_reward_transform`,
  `ptd_expected_waiting_time`, `..._comp_graph_mpfr`,
  `ptd_dph_correct_discrete_moment_grad`, `ptd_backward_probabilities`,
  `GraphBuilder::continuous_to_discrete_moments`, 1 each in `_variance`,
  `_covariance`, `_covariance_discrete`, `..._parameterized_off`,
  `ptd_graph_update_weights`, `ptd_moments_grad_theta_dph`,
  `ptd_dph_stirling2`, the two conditioned path samplers,
  `ptd_evaluate_trace`, `GraphBuilder::compute_weight`, `d_stirling2`.
  JIT library 80 in 19 functions (`ptd_b3_moments_core` 39); cppimport 0.
  The two compilers contract in different places (x86 GCC 15 v3 and Apple
  clang), so the D15 exception records will be per platform.

### Batch 1: reference fixtures, determinism, D-7 comparison (gen5, 2026-12-15)

Reference fixtures written on gen5 by `scripts/fixtures/golden.py NAME`
(array job 13069976; api_pins after three trigger fixes, 13070100;
golden_p2 after pinning its cache-directory line, 13070182). Generator
wall times: golden_elimination 112 s, routing_gate 3 s, golden_p2 4 s,
golden_p3 5 s, golden_p3_exceptions 36 s, golden_p4 292 s,
refusal_matrix 129 s, api_pins 19 s, fd_domain_steps_golden 178 s,
discretize_pins 5 s (all with the default 2 heap-perturbed reruns, none
differing).

Determinism: every generator rerun without perturbation on a second node
at omp 4 and omp 1 (13069977, 13070109) and on 2-CPU allocations at omp 4
(13070039, 13070111) is bit-identical to its reference (values compared
bitwise, launch omp excepted). Every generator ran on at least two
distinct nodes (cn-1011/1013/1018/1036/1037/1039).

D-7 (`scripts/fixtures/d7_compare_darwin.py`, master's darwin records vs
the new gen5 records): 3,418 values bit-identical, 200 within their class,
105 outside, all FD gradients:
- discretize pins: every value bitwise or within class `elim`; the
  within-class ones are the 1-ulp pdf differences and ~1e-17 noise on
  structural zeros of OI-128 (relative spread 1.0 there, covered by the
  class's absolute term). Fields the darwin tests skipped are today's by
  definition: `has_callback` false -> true on the five constant cases,
  `indexed_constant` indexer length null -> 3, `param_skip_existing`'s
  edges, the round trips' `is_aux`, `native_dph_input` now a refusal.
- FD gradients: relative differences up to 1.1e-5 (`jix`), 3.8e-6
  (`dcjp`), 2.1e-6 (`pam_linear_rw`), 6.8e-7 (`dc_exp`), 3.5e-7
  (`multivar`), 1.3e-7 (`pfg_*`, `pam_*`), above the class `fd` floor of
  1e-8. They are the darwin/Linux forward differences amplified by the
  2-eps division (and production vs canonical XLA flags on the laptop).
  For the user at the gate: the `fd` bound is set from the measured spread
  (largest x 10, D-4), i.e. ~1.1e-4 if the darwin spread is taken as the
  cross-platform measurement.

Gate tests on gen5 (array 13070112, one file per task, runcap 7 GB): all
pass except `test_gate_golden_p2` (the cache-directory line, fixed and
regenerated). Time and peak RSS per file: test_golden_common 5 s/278 MB;
test_gate_golden_elimination 85 s/2.8 GB; test_gate_routing 12 s/614 MB;
test_gate_golden_p2 8 s/585 MB; test_gate_golden_p3 13 s/583 MB;
test_gate_golden_p3_exceptions 73 s/750 MB; test_gate_golden_p4 215 s/
840 MB; test_gate_refusal_matrix 23 s/967 MB; test_gate_api_pins 30 s/
894 MB; test_gate_corpus_axes 15 s/281 MB; test_fd_domain_steps 230 s/
1.7 GB (182 passed, the OI-132 xfail); test_gate_discretize_pins 12 s/
587 MB; test_gate_discretize_cpp 12 s/587 MB (one refused case skipped).

Corpus axes (`tests/pytest/data/corpus_axes.json`): 240 cells, 78
covered, 39 n/a, 123 gaps (D-9 waiver list for the user; 86 of the gaps
are on the SCC route).

### Batch 1: A/B dispatch 1, ubuntu-latest (run 50162711979, head `bdec1eb0`)

Artifact checked (`SHA256SUMS` ok, both commits `bdec1eb0`). Only the
ubuntu-latest leg was downloaded; no macOS artifact for this run. Runner:
Xeon Platinum 8573C, GCC 15.2 (266 FMAs in the extension with no -march flag,
`fma_b.json`; the cluster's GCC 13 emits none), glibc 2.43. A vs B (same
commit, two installs): no difference. Spread step against the gen5
reference fixtures (largest relative difference per class):

| class | ubuntu spread | current bound | cells over |
|---|---|---|---|
| elim | 1.46e-13 (`golden_p4` two_island_dph covariance_2d, pybind and C++) | 1e-13 | 2 |
| mpfr | 3.96e-15 (`golden_elimination`) | none yet | 25,392 (all "no bound") |
| fd | at least 2.67e-6 (jix; dcjp 3.2e-7; see dispatch 2 on the report bug) | 1e-8 | 27 in 4 cells |
| libm | no cell measured | none yet | 0 |

Bitwise fixtures (`api_pins`, `golden_p3_exceptions`): api_pins equal.
golden_p3_exceptions differed by 4 ulp in one cell, a bug in the fixture:
the trigger `wasdph_variance_discrete_not_validated` recorded the
variance itself in an exact-class, platform-independent fixture. It now
records only that the call returned a finite value, the fixture is
regenerated on gen5 (job 13668526; only that cell and provenance
changed), and a new test refuses any non-integer float in that record.
Mutation check rerun: all 10 fixtures catch their mutant. Graph cache
keys equal on ubuntu (`test_graph_cache_keys` passed). Gate-test time on
the runner: 636 s total (p4 221 s, fd 168 s, elimination 118 s, p3
exceptions 79 s, rest under 21 s each); peak RSS 3.0 GB.

### Batch 1: macOS spread on the user's laptop (`spread_local.sh`, head `248febfd`)

GitHub's macOS arm64 runners did not start in any of the three dispatches
(capacity), so the macOS spread was measured on the user's M1 Pro (macOS
27.2, Apple clang 21, libomp) with the new `scripts/fixtures/spread_local.sh`
(artifact `.p1_artifacts/laptop-spread`, `SHA256SUMS` and commit checked).
98 test ids, 652 s, peak RSS 2.6 GB.

- **Refusal matrix: 34 cells differed, all one cause.** glibc prints a NaN
  as "-nan", macOS as "nan"; the message normaliser kept the sign
  ("-<num>" vs "<num>"). Fixed in `NORMALISE_RULES` (the sign of a NaN is
  dropped; the sign of inf is kept), with unit cases. All ten fixtures were
  regenerated on gen5 (array 13945425): only `refusal_matrix.json`
  changed, in exactly 64 strings, all NaN signs; the other nine differed in
  provenance only and were kept as committed. Mutation check 11 of 11,
  refusal matrix / API pins / p3 exceptions 36 passed (job 13945426).
- **Spreads** (largest relative difference against gen5; "covered" = within
  the class's absolute term s x the array's largest magnitude):

| class | macOS | ubuntu (GCC 15) | notes |
|---|---|---|---|
| elim | 1.46e-13 (`golden_p4` two_island_dph covariance_2d) | 1.46e-13 (same cells) | discretize C++ group 1.0 relative on a structural zero, covered |
| mpfr | 3.96e-15 | 3.96e-15 | same cells on both |
| libm | 9.8e-15 (FFI pmf of formula graphs) | none measured | three was_dph pmf tail values (7e-20, 3e-10) differ up to 100% relative but by under 1e-19 absolute, covered by s = 1e-15 |
| fd | 1.09e-5 (`jix`; agrees with the darwin D-7 comparison, 1.1e-5) | at least 2.67e-6 (`jix`) | 105 values over 1e-8 on macOS |

- **Proposed D-4 bounds (largest measured x 10, not below the floor), for
  the user's decision:** elim r = 1.5e-12; mpfr r = 4e-14; libm r = 1e-13;
  fd r = 1.1e-4; s = 1e-15 everywhere (unchanged).

### Batch 1: A/B dispatch 2, ubuntu-latest (run 50175850711, head `8e8cc9b9`)

Artifact checked (`SHA256SUMS`, both commits `8e8cc9b9`); again only the
ubuntu-latest leg. Runner: AMD EPYC 9V45 (run 1 was Intel), same GCC 15.2.
A vs B: no difference. Every spread equal to run 1 to the last digit, so
the spread is set by the compiler, not the CPU. golden_p3_exceptions now
equal bitwise (the fix above holds); 6 failures remain, all the class
bounds above. Gate-test time 524 s, peak RSS 2.9 GB.

Tooling bug found reading it: the spread report was one file per
generator, but `test_fd_domain_steps` checks the FD fixture one group per
call, so each call overwrote the last and the recorded FD spread (3.17e-7)
was the last group's (dcjp) only. The real FD maximum on ubuntu is at least
2.67e-6 (jix, from the failure lines). Fixed: `spread_file_name()` puts
the groups in the name (unit test in `test_golden_common.py`, 25 passed,
job 13809875). Runs 1 and 2 give the full FD spread only through the
failure lines (values over 1e-8).

### Batch 1: cluster suite gate (setup A, `.gate_p1_b1`, head `44580520`)

Against the stored base `.gate_a2_base_cd3ffe72` (tools `c9d0f0e7`, 12
shards + wide + 2 scale, all 15 jobs completed; a first attempt was
discarded because a file was added to the tree while its shards ran).
`compare.py --new-file <the 10 new files> --expect-change
.jobs/p1/b1/expect_change.tsv`: 183 of 183 declared changes happened; 98
new tests, all passing; candidate 3,571 passed / 2 failed / 51 skipped /
39 xfailed (base 3,542 / 1 / 125 / 80). GATE FAIL on ONE test:
`test_scc_parallelism_smoke::test_cpu_time_exceeds_wall_time_on_warm_path`
passed -> failed (cpu/wall 0.98 over 20 warm calls). Not caused by this
branch (no `src/` change; job 13070394 on one gen5 node: the branch passed
5 then failed 5 runs, master failed 3 of 3 right after): the closed OI-162
recurs under node load, now OI-176. For the user: accept the gate with
this one listed load-dependent failure, or fix OI-176 first.

### Batch 1: mutation checks and the refusal-matrix CLI (gen5, job 13070237)

`scripts/fixtures/mutation_check.py` (one value changed in a copy of each
fixture, its cheapest group rerun, bitwise mode on the reference host): all
10 fixtures catch the mutant (a float moved one ulp in 8, an outcome
string marked in api_pins and refusal_matrix), and a changed corpus-axes
tag makes the table differ from the one built from the fixtures. 52 s,
597 MB. `scripts/fixtures/refusal_matrix.py --compare`: "refusal matrix
unchanged (bitwise)", 107 s, 565 MB. The tolerance-mode mutation (a value
moved by twice its class tolerance) runs in the golden-ab CI job.

Heap perturbation: every golden test reruns its generator with
`_golden_common.check_fixture`'s perturbed round (perturb=1; the exception
census and API pins use 0 by design: their triggers mutate process state),
and the reference runs used 2 perturbed rounds per cell, none differing.

### Batch 1: test ids retired or added (declared before the suite gate)

Base: the stored setup-A base `.gate_a2_base_cd3ffe72` (master `cd3ffe72`;
master `bb76f1a0` differs from it only in scripts, plans, CI workflows and
`_golden_registry.py`, not in `src/`, the tests, the build files or
`pixi.lock`). Expected changes (`.jobs/p1/b1/expect_change.tsv`, 183 ids,
FROM = base outcome, TO = absent):
- `test_fd_domain_steps.py::test_undeclared_gradients_are_bit_identical_to_master[*]`:
  74, skipped on Linux (darwin-only record); replaced by
  `test_undeclared_gradients_match_the_record[<cell name>]` (17) and
  `test_record_has_every_cell`.
- `test_gate_discretize_pins.py`: `test_case_matches_record[*]` (2 passed,
  20 OI-128 xfailed), `test_epoch_output_matches_record` (xfailed),
  `test_error_matches_record[*]` (26), `test_inplace_matches_record[*]`
  (2), `test_roundtrip_matches_record[*]` (2),
  `test_callback_argument_matches_record`,
  `test_intended_changes_have_their_new_values[*]` (6); replaced by
  `test_python_group_matches_record`, `test_record_covers_every_case`,
  `test_record_errors_show_their_error`,
  `test_skip_existing_on_a_discretize_result_keeps_the_stored_weights`,
  `test_roundtrip_keeps_the_aux_flags[*]`.
- `test_gate_discretize_cpp.py`: `test_case_through_cpp[*]` (2 passed, 20
  xfailed), `test_error_through_cpp[*]` (26),
  `test_callback_argument_through_cpp`; replaced by
  `test_cpp_group_matches_record` and `test_record_cpp_equals_python`.

New files (`--new-file`): `test_golden_common.py`,
`test_gate_golden_elimination.py`, `test_gate_routing.py`,
`test_gate_golden_p2.py`, `test_gate_golden_p3.py`,
`test_gate_golden_p3_exceptions.py`, `test_gate_golden_p4.py`,
`test_gate_refusal_matrix.py`, `test_gate_api_pins.py`,
`test_gate_corpus_axes.py`.

### Batch 1: findings while building the generators (worktree p1, 2026-12-14)

Read from source (file:line at master `bb76f1a0`) or recorded by a trial
generator run on gen5 (job outputs under `.jobs/p1/b1/out/`). New
OPEN-ITEMS rows: OI-167 to OI-175.

Defects (OPEN-ITEMS §2):
- OI-167: `Graph.covariance(r1)` with the second reward vector omitted
  SEGFAULTS (the `golden_p4` child died with -11; faulthandler put it in
  `_covariance`). `_covariance` (`phasic_pybind.cpp:310-322`) and
  `_covariance_discrete` (`:401`) default `rewards2` to an empty vector
  and read `rewards2[i]` for every vertex; any `rewards2` shorter than
  the vertex count reads out of bounds. The phase-4 fixture does not call
  it (comment in `_golden_p4.py`).
- OI-168: `phasic::Vertex::add_edge_parameterized` (`phasiccpp.cpp:1856`,
  self-loop), the sibling at `:1820`, and the sub-intensity matrix failure
  at `:1810` use `throw new`, so pybind cannot translate the exception:
  Python sees "RuntimeError: Caught an unknown exception!" and the heap
  object leaks. Pinned as such by the exception census.
- OI-169: a failed `_save_param_compute_graph` leaves the C error state
  (`ptd_err`) set; the next unrelated call that checks it (`add_edge`,
  `scc_decomposition`) raises the stale "ptd_save: cannot open temp file"
  message. The census clears the state before every trigger
  (`_clear_ptd_err`) and pins the leak with one trigger
  (`stale_ptd_err_scc_decomposition`).
- OI-170: silent NaN results, recorded by the refusal-matrix trial: at a
  parameter slot of exactly 0, `expected_sojourn_time` returns NaN without
  raising (9 g1 cells) where expectation, variance and moments on the same
  graph raise "Computation produced NaN ... numerical catastrophe"; the
  joint-index host forward (`jix_hostfwd`, 8 cells) and its FD gradient
  (`jix_fd`, 2 cells) return NaN too. (The daisy-chain NaN is OI-166.)
- OI-171: the per-transition callback wrapper (`__init__.py:1574`) has
  `assert "Use lists of lists not lists of tuples for transitions"`, which
  asserts a non-empty string and never fires: a callback returning
  tuple coefficients gets `None` back with no error.
- OI-172: no error for invalid arguments: `laplace_transform(-100)` and
  `stop_probability(-1)` return values; `expected_sojourn_time([99])`
  (an index past the vertex count) raises a RuntimeError with an EMPTY
  message.

- OI-174: `Graph(g)` on a joint graph drops its joint classification
  (`Graph.__init__` resets `_joint_prob_base_graph_indexer`): the routing
  fixture shows the wrapped `joint_prob`/`joint_stop_prob` graphs accepted
  with rewards and exposure and refused with `epoch_starts`, i.e. treated
  as standard graphs.
- Rule R3 refuses rewards only on `joint_prob` graphs; `joint_stop_prob`
  accepts 1-D and 2-D rewards (`validate` ok). The corpus-axes waiver for
  joint x rewards is therefore a gap, not "n/a"; epoch x rewards stays
  "n/a" (epochs require a `joint_prob` graph).
  *Corrected at the gate (golden_p4 groups `joint` / `joint_scc`):* the
  validator passes rewards on a `joint_stop_prob` graph, but `Graph.svgd`
  refuses that graph whatever the rewards (ValueError: its table cannot
  map observations; with exposure, SvgdConfigError: no route). So no svgd
  route accepts rewards on any joint graph; R3's narrowness is a validator
  inconsistency only. The reward read-outs on joint graphs give no finite
  value: `moments` / `variance` / `covariance` raise "Computation produced
  NaN", and `expectation(rewards=)` returns inf on `joint_prob` graphs
  without raising.

Divergences and smaller points (OPEN-ITEMS §5, OI-173):
- C++ `from_callback` refuses an initial-probability entry of 0; Python
  `Graph(cb, ipv)` accepts it.
- `Graph(cb, ipv, <int kwarg>)` converts the kwarg to float before the
  wrapper, so the wrapper's notice about int kwargs never shows through
  `Graph`; `discretize()` results (`was_dph`) skip `_validate_native_dph`;
  for `PHASIC_MODEL_MEMORY_CACHE_SIZE`, `pdf` at a negative time and
  `variance` with a wrong rewards length a Python check fires before the
  C++ one (so the C++ messages are unreachable from Python). All pinned
  as they are.
- `Graph.update_weights(theta)` uses `log=False` and no callback unless
  passed (`__init__.py:2647-2650`): on a graph with `weight_mode='log'` or
  a `weight_callback` it applies the LINEAR dot product. The docstring
  points the JAX pipeline at `weight_mode`, but the direct read-outs after
  `update_weights` silently use linear weights.
- `probability_matching`'s grid search (`probability_matching.py:146`)
  catches every exception and skips the value, so a model error looks like
  "no better value".
- The refusal matrix's hand-written `predicted()` (g1/g2) disagrees with
  the outcome in 3 cells: `pam_ffi`/`pam_pybind` linear at slot 0 are
  predicted to compute but raise the NaN catastrophe; `jix_fd` discrete is
  predicted to refuse but returns NaN. The fixture records both columns.

- OI-175: `StateIndexer` cannot be pickled (its `IndexResult` class is
  made at run time by `make_dataclass`); `Property`, `PropertySet` and the
  SVGD/MCMC result dicts round-trip. The committed old pickles
  (`tests/pytest/data/pickles/`) therefore hold those four only.
- `SVGD(precompile=...)` warns of the deprecation only for
  `precompile=False` (`svgd.py:6123`); `True` passes silently.

Counts and deviations from the plan text:
- Exception census: Batch 0's grep counted 197 `throw` lines; without
  comments and string literals (delimited raw strings included) there are
  187 throws plus 36 `PTD_THROW_AND_CLEAR()` uses, 223 sites
  (`graph_builder_ffi.cpp` has 3 real throws, not 9). 162 are triggered,
  61 carry a reason (allocation, invariant, C++-only first check, D19 dead
  code, Windows-only, NULL self, synthetic SCC).
- Warning census: 23 live `warnings.warn` calls, not 25 (Batch 0 also
  counted a docstring mention, `svgd_config.py:116`, and a commented-out
  call, `__init__.py:2070`). Each has one trigger; the test
  `test_every_warning_site_has_one_trigger` ties them by AST.
- The SCC-route group runs at `min_omp=2` (phasic refuses
  `parallel_elimination` below 2 threads); its launch record holds the
  count used. The generators run one subprocess per group, not per file,
  so groups with different launch variables cannot share a process.
- The SCC route changes values: all 24 SCC cells of the elimination
  fixture differ from their plain-route twins (so the route is exercised,
  not silently plain).
- Exposure is legal on plain (non-joint) graphs: rules R7, R8 and R10
  apply there, R9 only requires epochs on joint graphs.
  `from_svgd_call` does not validate; the routing fixture records
  `svgd_config.validate` separately.
- CI follow-up: `actions/checkout@v4`, `actions/upload-artifact@v4` and
  `prefix-dev/setup-pixi@v0.8.10` target Node.js 20, which GitHub now runs
  on Node 24 with a deprecation annotation; bump them in all workflows
  (versions cannot be checked from the box).

### Batch 2 steps 1-3: D15 and D-1 on the cluster (worktree p1, 2026-12-18)

Records: `plans-and-findings/p1-batch2-records/` (README there). Before =
`d4fea05e` (the Batch 1 handoff head), after = `6019eb1f`. Both built in the
same worktree directory, gen5, 1-CPU jobs (the box's limit this session,
`slurm.max_cpus = 1`).

- **Change (`6019eb1f`).** CMake: `add_compile_options` with
  `-ffp-contract=off` for C and C++ (GNU/Clang/AppleClang) before the first
  target; `PHASIC_INSTALL_C_LIBS` (default OFF) guards the four install
  calls; `libphasic`/`libphasiccpp` are `EXCLUDE_FROM_ALL` unless it or
  `PHASIC_BUILD_TESTS` is on (that option moved to the top so it is known
  there). `_jit_commands`: the flag in both lists. The flag in the six test
  cppimport modules (four in fact 14, plus `_cpp_p3_fixture.cpp` and
  `_cpp_p4_fixture.cpp` from Batch 1), the inline module of
  `test_g5_api_fingerprint.py`, the two docs modules (D-2 (b);
  `cpp_state_spaces.cpp` gets a new `extra_compile_args` line) and the four
  compile lines of the ASan script. The three Rcpp examples (D-2 (a)): the
  pragmas before the `#include` of `phasic.c`, guarded by compiler
  (`__clang__`: `STDC FP_CONTRACT OFF`; other `__GNUC__`: `GCC optimize`).
  `fma_targets.py` gains `rcpp_stub/`: a stub per example made of the
  example's own lines up to its `phasic.c` include (Rcpp/GSL includes
  dropped, paths pointed at the tree), compiled as C++ `-O2 -g`. New test
  `tests/pytest/test_install_tree.py` (7 tests; a `--new-file` for the
  gate).
- **x86 `.text` (step 1 and 3):** before and after `.text` SHA-256
  `76ce8d1d…` IDENTICAL; FMA count 0 on both. install-dev 75 s -> 60 s
  (two `phasic.c` compiles fewer).
- **D-1:** before, `importlib.metadata.files('phasic')` held 8 top-level
  entries (`lib/liblibphasic{,cpp}.so*`, `include/phasic.h`,
  `include/phasiccpp.h`); after, none, and `site-packages/lib` and
  `site-packages/include` are gone from disk; `phasic/include/{c,cpp,jit}`
  hold 3/5/15 files on both sides. `test_install_tree.py` passes.
- **Generators (step 3):** all 10 re-run on `6019eb1f` (array 13966380):
  `values` and `meta` byte-identical to the committed Batch 1 reference
  files in every group. Only `reference` and `provenance` differ, because of
  the image change below.
- **FMA targets, x86:** extension, `pmf_from_cpp` JIT library (flags
  confirmed in the job), cppimport module and the three Rcpp stubs: 0 FMAs
  each.
- **D-2 GCC pragma verified (lifts the limitation D-2 records):** at
  `-march=x86-64-v3`, where GCC contracts, the stubs of the pre-D15 examples
  hold FMAs (`coalescent_with_freqbins` 48 in 14 functions, among them
  `ptd_b3_moments_core` 15 + 1 in a second copy, `ptd_b3_sojourn_grad_core` 8) and the stubs of
  the D15 examples hold 0. Control: `phasic.c` alone at v3 has 120 FMAs
  without the flag and 0 with it. The clang pragma is checked by the A/B
  dispatch (macOS leg).
- **Tests touched by the change** (job 13966381): `test_install_tree`,
  `test_jit_source_rule`, `test_g5_api_fingerprint`,
  `test_cpp_from_callback`, `test_cpp_api_assignment`,
  `test_cpp_add_epoch_lossless`: 49 passed. ASan script on `6019eb1f`:
  every case passes.
- **The box image changed between Batch 1 and Batch 2 (to the user).** The
  Batch 1 fixtures were generated earlier on 2026-12-18 (job 13945504) on
  Ubuntu 24.04.5, GCC 13.3.0, glibc 2.39. This box (started 20:33 the same
  day) and its jobs run Ubuntu 26.04.1, GCC 15.2.0, glibc 2.43. The
  before/after comparisons above are within the new image (both sides), so
  they stand, and the generator values are unchanged across the image change
  too. But every golden fixture test now stops in `regenerate` mode
  ("reference environment changed: extension_compiler, jit_cc, jit_cxx,
  libc, os"; job 13966475, `test_gate_golden_p2`), and the stored setup-A
  base `.gate_a2_base_cd3ffe72` was collected on the old image. GCC 15.2 here
  emits no FMA without `-march` (extension 0), so `ubuntu-latest`'s 145 FMAs
  (Batch 0 step 9, also GCC 15.2 and glibc 2.43) do not come from the GCC
  default as inferred there; cause not traced.
- **Not done yet (at that point):** step 4 (A/B dispatch: user), step 5
  and the suite gate waited for the CPU limit and the decision on the image.

### Batch 2 steps 1-3 again, on the reference image (2026-12-18, later)

The user continued the session in a box with the old image (Ubuntu
24.04.5, GCC 13.3.0, glibc 2.39; jobs up to 2 CPUs), so steps 1-3 were
repeated there; the GCC 15 results above are informative only. Records in
`p1-batch2-records/old-image/`. One job checked out `d4fea05e`, built, then
the next checked out the branch head `319e17bf` (source as `6019eb1f`) and
built, in the same directory (jobs 13967027, 13967028, gen5, 2 CPUs).

- **x86 `.text`:** before and after SHA-256 `9215cc7e…` IDENTICAL; FMA 0
  both. install-dev 44 s -> 37 s.
- **D-1:** 8 top-level entries before, 0 after; include trees 3/5/15.
- **Generators:** all 10 re-run (array 13967029): `values`, `meta`,
  `classes`, `reference`, `schema` and `generator` byte-identical to the
  Batch 1 files; only `provenance` differs. RESULT IDENTICAL.
- **Checks (job 13967030):** the 49 tests pass; every x86 FMA target 0;
  Rcpp stubs at `-march=x86-64-v3` 45 FMAs each before, 0 after (GCC
  pragma verified on the reference compiler); `phasic.c` at v3 123 -> 0
  with the flag; ASan script passes.
- OI-177 is moot for this batch (the old image is back); kept open as a
  record that the image can change under a session, with its side finding.
- **Suite gate:** cannot be submitted from this box: the stored base's wide
  shard ran with `--cpus-per-task=4` (`group.txt`) and the box allows 2;
  setup A requires the same options, so it waits for `slurm.max_cpus = 4`
  (user).
- **Benchmark (step 5):** second worktree `.claude/worktrees/p1-pre` at
  `d4fea05e` with its own environment (job 13967403); pairs submitted as
  arrays 13969162 (8 single-job pairs), 13969163 (`svgd_joint` [7,7], K=3)
  and 13969164 (`svgd_formula` 10, K=3).

### Batch 2 step 4: A/B dispatch, `fma=report` (run 50473260458, 2026-12-19)

`before_ref` `d4fea05e`, `after_ref` `6019eb1f`, both legs; artifacts in
`~/phasic/.p1_artifacts/50473260458/` (SHA256SUMS verified), small files in
`p1-batch2-records/ab-50473260458/`. macos-latest: Apple clang 21, M1;
ubuntu-latest: GCC 15.2.0-16ubuntu1, glibc 2.43, EPYC 7763.

- **FMA listing.** Before: 567 (arm64) and 410 (x86_64) FMAs across the
  extension, JIT and Rcpp stubs. After: 0 in every target on both legs.
  The only nonzero after-count (195, macOS) sat in the Rcpp stubs'
  `.dSYM` debug-info copies, which `fma_check.py` globbed as libraries;
  fixed (it skips `.dSYM/`), else `fma=enforce` would fail on them. The
  source has no explicit FMA intrinsic, so **the allowlist stays empty**
  (header in `fma_allowlist.txt` records why), for the user's approval.
- **Per-value diff.** Every difference is `changed` (no value added or
  removed, no generator failure):
  | generator | macOS n | median / max ulp | ubuntu n | median / max ulp |
  |---|---|---|---|---|
  | golden_elimination | 13,182 | 1 / 36 | 26,888 | 1 / 36 |
  | golden_p4 | 1,628 | 2 / 1,021 | 1,594 | 2 / 1,024 |
  | fd_domain_steps_golden | 86 | 8.8e6 / 2.0e10 | 88 | 1.1e7 / 2.0e10 |
  | golden_p2 | 12 | 2 / 11 | 14 | 2 / 10 |
  | discretize_pins | 10 | 1 / 1 | 10 | 1 / 1 |
  FD gradients amplify the forward's last-bit change by about 1/step
  (2e10 ulp is 4.5e-6 relative on a gradient of -2.1e-4).
- **The ubuntu leg is not empty**, as Batch 0 decision 2 expected: its
  GCC 15 contracted to FMA before D15 (410). Both legs' diffs go into
  `tests/pytest/data/ab_exceptions/d15.json` as per-platform sections
  (2.5 MB, exact ulp per value; written by `jobs/make_d15.py` from the two
  `ab_report.json`). `ab_compare.py` gained that form and `--platform`
  (the workflow passes `matrix.os`); one `entries` list could not hold
  two platforms' ulps, and an entry absent on one leg would fail there as
  stale. Replayed locally on the downloaded outputs: both legs pass with
  it, and the macOS outputs fail against the ubuntu section. Tests:
  `tests/pytest/test_ab_compare.py` (new file). Approved by the user 2026-12-19 (`d15.json` and the empty allowlist).
- **Informative: D15's purpose.** After D15, the ubuntu-latest values equal
  the cluster's committed fixtures (GCC 13.3) bitwise in all 10 fixtures.
  macOS equals them except for values that go through the platform libm
  (`exp`/`log`: PDFs, PMFs, densities, log-weight-mode and epoch cells)
  and the FD gradients built on them (e.g. `golden_elimination` 112,034 of
  112,208 equal, the rest all `ffi_pmf`); the linear-mode elimination
  read-outs (moments, expectations, sojourn) are bitwise equal between
  macOS and the cluster.
- **Next:** the
  re-run with `change=d15`, `fma=enforce`, `after_ref` = the branch head
  (which carries `d15.json`; the extra commits since `6019eb1f` change no
  compiled source).

### Batch 2 step 4: A/B re-run, `change=d15`, `fma=enforce` (run 50486744684, 2026-12-20)

`before_ref` `d4fea05e`, `after_ref` `325c4fda` (approved `d15.json`),
dispatched by the user with `scripts/gate/gh_run.sh`; SHA256SUMS verified;
small files in `p1-batch2-records/ab-50486744684/`.

- **Values:** macOS 14,918 differing values, 14,918 listed, 0 failures;
  ubuntu 28,594 / 28,594 / 0. Same sets and ulps as run 50473260458.
- **FMA, enforced on `after_ref`** (allowlist empty, `--before`,
  `--srcline`): 0 in every target on both legs (extension, JIT, cppimport,
  the three Rcpp stubs). Before: 387 arm64 (the `.dSYM` copies no longer
  counted; 567 with them in run 50473260458), 410 x86_64. The Rcpp stub
  check (D-2) is the stubs' 0 on both legs.
- **Spread tests:** 98 passed, 1 skipped on each leg; no class over bound.
- The run's overall conclusion is the user's `gh_run.sh` RUN line (not in
  the artifact).

### Batch 2 gate: cluster suite gate (setup A), 2026-12-20

`~/phasic/.gate_p1_b2`, side `cand` = worktree p1 at `325c4fda`, against the
stored base `.gate_a2_base_cd3ffe72/base`, options as Batch 1's
(`jobs/gate_args.txt`); every setting matched the base (tools
`c9d0f0e7`, sizes, run_suite options, durations, gen5, 12 shards, wide at 4
CPUs, both scale specs, lock). The box allows 4 CPUs since the user's
`slurm.max_cpus = 4`. The tools came from a worktree
`.claude/worktrees/gate-runner` re-created at `c9d0f0e7` (no environment;
`gate_submit.sh` takes tools only from a clean checkout). Jobs: array
14108247, wide 14108248, scale 14108249/14108250. Collected with the Batch
1 `--new-file` set plus `test_install_tree.py` and `test_ab_compare.py`,
and Batch 1's `expect_change.tsv`. Record: `p1-batch2-records/gate_collect.txt`.

- **GATE PASS.** Expected changes 183 of 183 (as Batch 1). Candidate 3594
  passed, 1 failed, 51 skipped, 39 xfailed, 235 files (Batch 1: 3571
  passed, 2 failed, 233 files; the difference is the two new files' 22
  tests and OI-176).
- **No outcome change relative to Batch 1's gate,** apart from OI-176
  (`test_scc_parallelism_smoke::test_cpu_time_exceeds_wall_time_on_warm_path`,
  load-dependent): failed in Batch 1's gate, passed here.
- Failing on both sides, as in Batch 1:
  `test_fd_domain_steps_batch2::test_gradients_at_fixed_particles_match_master[epoch-1e-05]`.
- Resources (report only): as Batch 1 (discretize pins +310/+301 MB,
  `test_fd_domain_steps.py` 98 -> 224 s), plus one new note:
  `test_weight_formula_theta_dim.py` peak RSS 3450 -> 3975 MB (+525 MB,
  15%; not in Batch 1's notes). Not traced; listed for the user.
- Total runcap time base 138.4 min, candidate 146.8 min.

**Batch 2 gate items, for the user's sign-off:** suite gate PASS (above);
A/B results (enforce run passes both legs); `d15.json` and the empty
allowlist approved 2026-12-19; benchmark: x86 within 5% except
`svgd_joint` [6,6] 0.906 (after faster, read as noise, step 5 below);
arm64 benchmark pairs on the user's laptop within 5% on every family
(step 5b below).

### Batch 2 step 5: x86 benchmark pairs (2026-12-19)

Before = `.claude/worktrees/p1-pre` (`d4fea05e`), after = `.claude/worktrees/p1`
(source as `6019eb1f`); jobs 2 CPUs, gen5, all ran on cn-1052. Ratio = B/A
(after/before) of medians; >1 means after is slower. Records in
`p1-batch2-records/bench/` (job script `jobs/bench.sh`).

| family | size (vertices) | form | ratio |
|---|---|---|---|
| coal | 43 (63,262) | one job, N=5 | 0.9869 |
| coal | 50 (204,227) | one job, N=5 | 0.9663 |
| island_c | 20 (24,843) | one job, N=5 | 1.0179 |
| twolocus_c | 10 (59,522) | one job, N=5 | 1.0032 |
| jointprob | [6,6] (39,603) | one job, N=5 | 1.0014 |
| jointprob | [7,7] (604,364) | one job, N=5 | 1.0025 |
| svgd_epoch | [4,3] | split K=3 x 3/side | 1.0004 (1.0004, 0.9694, 1.0303) |
| svgd_formula | 10 | split K=3 x 3/side | 1.0004 (0.9815, 1.0047, 1.0004) |
| svgd_joint | [6,6] (39,603) | split K=3 x 3/side | **0.9057** (0.9493, 0.8076, 0.9057) FLAGGED |
| svgd_joint | [7,7] (604,364) | split K=5 x 2/side | 1.0486 (1.0629, 1.0486, 0.9457, 0.9555, 1.0537) |

- **Protocol slip, corrected.** The first submission ran `svgd_joint`
  [6,6] and `svgd_epoch` as single jobs and the two split pairs at 2x3 per
  side, against D-3 (SVGD: split form only, N = 9 per side). Those results
  are kept in `bench/first/` and do not count; the four SVGD families were
  rerun as in the table (arrays 13969827, 13969828, 13969833, 13969834).
  The forward families come from the first submission (array 13969162;
  either form is allowed for forward). [7,7] runs 5 jobs x 2 per side
  (N = 10), since 3 per side does not fit 2 h.
- **Within 5%:** every forward family, `svgd_epoch`, `svgd_formula`, and
  `svgd_joint` [7,7] (1.049, just inside).
- **Outside 5%: `svgd_joint` [6,6], 0.906, after FASTER.** Read as noise,
  not an effect of D15, for three reasons: (1) the x86 extension `.text` is
  byte-identical before and after (steps 1-3), and `svgd_joint` runs
  through the extension, so the measured code is the same; (2) the same
  family at [7,7] moves the other way (1.049), and its job ratios span
  0.946-1.063, and the first, non-protocol [7,7] run gave 0.907; (3) the
  per-iteration times scatter by up to 2x within a job (e.g. A 0.194-0.484
  s in [6,6] job 0), with the first A block of each job inflated: the
  pairs always open with A, and the warm-up fit (bench.py line 261) does
  not absorb all of it. Dropping each job's first block gives [6,6]
  0.998/0.906/0.916 (median 0.916) and [7,7] median 1.043: still noisy,
  still in opposite directions. The 14 jobs shared one node, so load
  between them adds to the scatter. `svgd_joint` at these sizes is not
  resolvable to 5% on this node with this N; listed for the user (Batch 2
  gate item).
- **Side finding for the benchmark tool:** a pair always starts with A, so
  any residual warm-up cost falls on the before side. Alternating the
  starting side per job (or an untimed A and B block first) would remove
  that bias; not changed here (the tool is fixed for phase 1, §4.9).

### Batch 2 step 5b: arm64 benchmark pairs (user's laptop, 2026-12-21)

Run by the user with `jobs/bench_laptop.sh` on an Apple M1 Pro (10 CPUs,
macOS; runcap applies no rlimit there, RSS watchdog only). Before =
`d4fea05e`, after = `a27544c8`; same families, sizes and forms as the x86
run (forward one job N=5; SVGD split, K=3 x 3/side, [7,7] K=5 x 2/side).
Run 14:36-19:53 UTC, about 5.3 h (sj77 pairs about 12 min each against
about 110 min on 2 cluster CPUs). Ratio = B/A of medians, as printed by
`compare.py`; >1 means after is slower.

| family | size | ratio |
|---|---|---|
| coal | 43 | 0.9919 |
| coal | 50 | 0.9974 |
| island_c | 20 | 1.0112 |
| twolocus_c | 10 | 1.0054 |
| jointprob | [6,6] | 0.9787 |
| jointprob | [7,7] | 1.0009 |
| svgd_joint | [6,6] | 0.9826 (0.9988, 0.9826, 0.9732) |
| svgd_epoch | [4,3] | 0.9915 (0.9866, 0.9915, 1.0122) |
| svgd_formula | 10 | 1.0162 (1.0370, 1.0162, 1.0147) |
| svgd_joint | [7,7] | 1.0285 (0.9791, 1.0184, 1.0285, 1.0472, 1.0767) |

- **Within 5% on every family.** One [7,7] job reaches 1.077; its
  per-iteration times scatter 2.16-2.74 s within a side, and the job
  ratios rise steadily over the run (0.979 -> 1.077), which reads as
  drift on the laptop (thermal or background load), not a code effect.
- **Read-out values:** coal 43, island_c 20 and twolocus_c 10 are
  bitwise equal before and after. coal 50 changes on arm64 from
  `0x1.f5c28f5c28f51p+0` (before) to `0x1.f5c28f5c28f54p+0` (after),
  which is the x86 value before and after: D15 removes the arm64
  contraction and the two platforms now agree, as the A/B fixtures showed
  (step 4).
- Peak RSS: sj77 5.9-7.5 GB (cluster 14 GB with 2 CPUs).
- The raw per-pair JSON lines were given in the conversation, not copied
  into the records; the table above is the `compare.py` output.

### Batch 3 step 1: families already covered by Batch 2 (2026-12-21)

§4.9: the after-side records of the D15 pairs ARE the Batch 3 baseline for
their families. `src/`, `api/`, `CMakeLists.txt`, `pyproject.toml` and the
lock are unchanged between the D15 commit `6019eb1f` and the Batch 3 head
(`git diff --stat` empty), so those records stand for this head. Family
list of §4.9 against them:

| §4.9 family | record (side B) |
|---|---|
| coalescent ~60k, ~200k | coal 43 (63,262), coal 50 (204,227): elimination + read-out, build time |
| two_island ~20k | island_c 20 (24,843, constant rates, OI-160) |
| two-locus as large as the cap allows | twolocus_c 10 (59,522, constant rates, OI-160) |
| joint_prob_graph construction ~45k, ~600k | jointprob [6,6] (39,603), [7,7] (604,364) |
| joint_prob_graph SVGD iteration ~45k, ~600k | svgd_joint [6,6], [7,7] |
| epoch (daisy) model with exposure | svgd_epoch [4,3] (3 epochs, 5 exposure values) |
| formula-mode model | svgd_formula 10 |
| construction at 60k and 600k states | coal 43 `build_s` (63,262), jointprob [7,7] (604,364) |

x86: `p1-batch2-records/bench/` (split SVGD families) and
`bench/first/` (forward families), records tagged `d15:B:*`; arm64: the
user's laptop run (step 5b, `d15-arm64:B:*`, not copied). Nothing left to
measure for item 1.

### Batch 3 step 2a: `pmf_from_cpp` values (§4.11, D-8)

Model: two-deme coalescent with migration (cyclic), `tests/pytest/_cpp_two_deme.py`,
written once as a C++ file and once as a Python `Graph` with the same
vertex and edge order; parameterized edges carry `w*s` in one slot and 0
in the other so the linear weight is the same double as the C++
`theta_k * (w*s)`. Sizes n=5 (21 vertices) and n=44 (1,035); constant and
parameterized; continuous (`pdf`, times 0.05-5) and discrete (`dph_pmf`,
jumps 1-100, rates scaled so every row sum is at most 1).

- **Probe** (job 14246275, `p1-batch3-records/cpp_probe-14246275.jsonl`):
  all 8 cases bitwise equal to the Python graph's `pdf` / `pdf_discrete`;
  the 4 parameterized cases also bitwise equal to `pmf_from_graph` (FFI
  route) in the forward and in the FD gradient of `sum(pmf)`.
- **Test** `tests/pytest/test_pmf_from_cpp_values.py` (new file, declare
  with `--new-file` at the Batch 5 gate): 15 tests, all bitwise, 15 passed
  in 76 s (job 14246316). Each C++ file compiles in about 9.5 s.
- **D-8 list:** no read-out needs a tolerance. Both routes run the same C
  functions on the same graph, compiled from the same sources with
  `-ffp-contract=off`; the JIT copy's missing MPFR and OpenMP are not on
  these paths (`pdf`, `dph_pmf`). Proposed: bitwise for every read-out
  tested (forward continuous and discrete, FD gradient); a future read-out
  that differs comes to the user with its measured difference.

### Batch 3 step 2b: `pmf_from_cpp` baseline (§4.11)

`scripts/bench/cpp_latency.py`, job 14246361 (cn-1052, 2 CPUs, 5 cold
processes per size and kind, 5 steady calls each);
`p1-batch3-records/bench/cpp_two_deme-14246361.jsonl`. Every forward
rebuilds the graph in C++ and evaluates continuous `pdf` at t = 0.001,
0.01 or discrete `dph_pmf` at 1, 10, 100 jumps. The points are short on
purpose: the continuous cost is uniformization steps = 2 * max rate * t
times the edges, and at 60k vertices the largest rate is ~4e4, so a point
in the bulk of the distribution (t ~ 1) would cost ~4 min per call. Most
values at these points are 0 or underflow (pinned in the records; equal
across all 5 processes).

| vertices | kind | compile (s) | first call (s) | steady per call (s), median [range] | peak RSS (MB) |
|---|---|---|---|---|---|
| 1,035 | continuous | 9.77 | 0.0147 | 0.0121 [0.0096-0.0131] | 308 |
| 1,035 | discrete | 9.49 | 0.0184 | 0.0160 [0.0157-0.0232] | 308 |
| 20,100 | continuous | 9.64 | 0.254 | 0.240 [0.232-0.253] | 320 |
| 20,100 | discrete | 9.52 | 0.137 | 0.127 [0.118-0.137] | 321 |
| 60,031 | continuous | 9.46 | 2.86 | 2.95 [2.76-3.24] | 346 |
| 60,031 | discrete | 9.54 | 0.480 | 0.470 [0.423-0.539] | 348 |

Compile time does not depend on the model size (it is the JIT source set).

### Batch 3 step 2c: codec latency baseline (§4.10)

`scripts/bench/codec_latency.py`: the two-locus ARG built through a
`StateIndexer` (`descendants` = {loc1, loc2}) and its Python callback
(copied from `experiments/dr_d1_e0_scale.py` so the pin cannot move).
Per repetition, three passes in one process: the build with nothing
wrapped (total build time); the build with `index_to_props`,
`props_to_index` and the `state_length` property wrapped by a counting
`perf_counter_ns` timer (outermost calls only); and the same timer around
a no-op called as many times (the wrapper's own overhead, recorded beside
the numbers). Sizes: n=10 (59,522 vertices) and n=13 (927,623; n=12 gives
379,694, so n=13 is the first size at or above 600k). Jobs 14246363 (n=10,
5 repetitions in one process) and 14246364-6 (n=13, 1 repetition each,
the three jobs at the same time on cn-1052); 1 CPU each.
Records `p1-batch3-records/bench/codec_twolocus-*.jsonl`.

| vertices | build, plain (s) | codec calls | time in codec, net of calibration (s) | share of build | us per call: index_to_props / props_to_index / state_length | calibration (s) |
|---|---|---|---|---|---|---|
| 59,522 | 29.4 [28.7-30.0] | 2,586,365 | 13.6 [13.3-14.1] | 0.47 | 6.78 / 5.53 / 0.13 | 0.26 |
| 927,623 | 747 [739-753] | 52,325,124 | 295 [292-307] | 0.40 | 7.18 / 5.74 / 0.14 | 5.7 |

(medians over repetitions, [range].) The calibration is ~0.11 us per
call, so the `state_length` figure is mostly wrapper; the two codec
functions cost 5.5-7.5 us per call at both sizes. Peak RSS 5.1 GB at
927,623.

- **Memory leak found (OI-178):** in the n=10 process the peak RSS rises by
  about 220 MB per repetition (488, 712, 934, 1157, 1381 MB), each
  repetition building two graphs. Traced at the user's request (job
  14282023, `p1-batch3-records/memprobe/`): two-locus n=9 (22,653
  vertices), 5 builds per mode, current RSS after `del`, `gc.collect()`
  and `malloc_trim(0)`:

  | mode | RSS per build, after trim | Python object collected |
  |---|---|---|
  | `Graph(callback)` | +37 MB each time (302, 339, 376, 414, 451 MB) | yes |
  | `Graph.from_serialized` of the same graph | 0 (back to 324 MB) | yes |
  | `clone()` of the same graph (38 MB while alive) | 0 (back to 302 MB) | yes |

  So the whole graph leaks on every callback build. Cause, from source:
  `build_state_space_callback_tuples_parameterized` and
  `build_state_space_callback_tuples` (`src/cpp/phasic_pybind.cpp`) do
  `graph = new phasic::Graph(...)` and `return *graph;`. The copy shares
  the reference-counted `rf_graph`; the heap object is never deleted, so
  the count stays >= 1 and the `ptd_graph` and AVL tree are never freed.
  Fix (not applied; a `src/` change, the user's decision): hold the graph
  in a `std::unique_ptr` and `return std::move(*graph)`. Values do not
  change; the codec baseline measures build time and codec calls, which
  the fix does not touch, but its peak-RSS numbers include the leak.

**Batch 3 gate items, for the user's sign-off:** raw records and tables
committed (steps 1, 2b, 2c; scripts `scripts/bench/codec_latency.py`,
`scripts/bench/cpp_latency.py`); `pmf_from_cpp` value tests bitwise
(step 2a, new test file for the Batch 5 gate); **D-8: no tolerance needed,
bitwise for every read-out tested** (user decision); OI-178 (the
callback-build leak above): fix now or later (user decision).

### Batch 3 gate: PASSED, signed off by the user 2026-12-22

User decisions: **D-8: no tolerance; bitwise for every `pmf_from_cpp`
read-out tested** (forward continuous and discrete, FD gradient); a
future read-out that differs comes to the user with its measured
difference. **OI-178** (the callback-build leak): fixed on a separate
branch from master (`fix/oi178-callback-leak`), not on this branch, so
phase 1's gates keep measuring the same `src/`.

### Batch 2 gate: PASSED, signed off by the user 2026-12-21

Signed off on the items listed under "Batch 2 gate" above: the cluster
suite gate (setup A, `.gate_p1_b2`), the A/B results (enforce run
50486744684 passes both legs in its artifacts), `d15.json` and the empty
FMA allowlist (approved 2026-12-19), the x86 benchmark (within 5% except
`svgd_joint` [6,6] 0.906, after faster, read as noise) and the arm64
benchmark (step 5b, within 5%). The workflow's own conclusion line for
run 50486744684 was not reported back; the artifacts show 0 failures on
both legs.

### Batch 1 gate: PASSED, signed off by the user 2026-12-18

User decisions at the gate: the D-4 bounds as proposed (elim r 1.5e-12,
mpfr 4e-14, libm 1e-13, fd 1.1e-4, s 1e-15 everywhere; `DEFAULT_CLASSES`
in `_golden_common.py`); the suite gate accepted with its one failure
listed (`test_scc_parallelism_smoke`, load-dependent, fails on master
too: OI-176); and the D-9 waivers accepted after two gap groups were
closed first (user: "add fixtures for the joint-with-rewards and SCC gaps
first"):

- **SCC (24 cells):** `golden_elimination` group `scc_extra`
  (`PHASIC_HIERAR_ELIMINATION=1`): two_island (21 vertices) x {linear,
  log, formula, callback} x {continuous, native DPH, was_dph}, the grid's
  read-outs plus `covariance` of two reward vectors and `moments` with a
  2-D reward array (refused by pybind with a TypeError, as in golden_p4).
  `update_weights(log=True)` refuses the was_dph log graph (discretize's
  rate slot has a zero coefficient); that cell records the refusal only.
- **Joint with rewards (28 cells):** `golden_p4` groups `joint` and
  `joint_scc`: joint_prob and joint_stop_prob graphs x four weight modes,
  the reward read-outs and the svgd entry (no rewards, 1-D, 2-D, with and
  without exposure; model builders spied). Findings in the correction to
  the R3 finding above.

All ten fixtures regenerated on gen5 (array 13945504; the class table
changes in every file): every existing group's values and metadata equal
to the committed ones, only the new groups added (job 13945505). Corpus
axes now 130 covered, 39 n/a, 71 gaps (36 SCC with exposure, 20 exposure
on non-linear native DPH / was_dph / epoch, 10 SCC on joint/epoch, 5
non-linear joint/epoch), the remaining waivers as accepted. Mutation
check 11 of 11; test_golden_common 28, corpus axes 4, elimination,
p4, refusal matrix 27 passed. OI-128 closed by the D-7 conversion
(commit `56ca24a1`).

### Batch 0 gate: PASSED, signed off by the user 2026-12-14

Decisions taken as recommended:
1. D-3: SVGD comparisons use the split form only, N = 9 per side;
   forward comparisons either form.
2. Batch 2 step 4: the `ubuntu-latest` leg's D15 diff is a per-platform
   exception record for approval (like macOS), not required empty; the
   cluster stays the x86 bit-identity check.
3. §4.0: the launcher records the effective flags; phasic's activation
   path cannot run while OI-164 stands; its fix is left to a later phase.
4. The forced-MPFR cell uses `phasic.configure(high_precision_mode='always')`
   (OI-163), not `PHASIC_FORCE_MPFR`.
5. The refusal matrix records the 12 `formula_div` cells as
   `memory-bound` under the cap.
6. Benchmark sizes as in the step-5 table (two-locus 59,522; formula and
   epoch by duration; joint_prob 39,603 and 604,364).
7. The daisy-chain NaN gradient at a slot of 0 becomes OPEN-ITEMS OI-166,
   not fixed in phase 1.

### Batch 0 step 8b: laptop run (D-7)

`test_fd_domain_steps.py` and `test_gate_discretize_pins.py` on master
`bb76f1a0`, the user's M1 Pro (fingerprint above): 298 passed, none failed,
skipped or xfailed, 63.8 s (`~/phasic/.p1_artifacts/laptop/d7.txt`). The
`[ERROR]` log lines are the expected refusals those tests assert.

### Batch 0 step 8: notebook list (for the user)

`scripts/nbscan.py --patterns scripts/nbscan_patterns/core_ssot_p1.py`:
- D-2 (b): the docs cppimport modules are used in
  `tutorial/state-space.ipynb` cells 49, 51, 56, 57. After phase 1 they
  compile with `-ffp-contract=off`; on arm64 their read-outs may differ in
  the last digits.
- D15: 133 cells in 28 notebooks call elimination read-outs
  (expectation, moments, variance, covariance, sojourn, pdf/pmf/cdf, ...);
  re-executed on the laptop after phase 1 they may print different last
  digits. Largest: `tutorial/properties.ipynb` (27 cells),
  `popgen/moran-coalescent-derived.ipynb` (14), `tutorial/discrete.ipynb`
  and `tutorial/finite-markov-chains.ipynb` (10 each). Full list from the
  scan. No notebook is edited.

## 10. Review dispositions

### Round 9 (Opus, adversarial, read-only, v9 at `f9c95849`): PASS

0 blockers, 0 new majors, 8 minors, folded into v10: the FMA check gains
a listing-independent source-line rule (`-g`, `objdump -l`); the first
D15 dispatch runs `fma=report` to set the counts, enforcement on the
re-run; who approves the FMA list aligned (Batch 0 drafts functions, Batch
2 approves counts); D-11's branch-order clause removed; the README
amendment in Batch 5; the XLA-cap leftovers point at the fallback; the
affinity pin kept for the whole subprocess; three line references
corrected.

### Round 8 (Opus, adversarial, read-only, v8 at `a3848062`): CHANGES REQUIRED

0 blockers, 3 majors (a fourth possibly a refinement of round 4's M4), 7
minors. Folded into v9:

- **M1** `inplace` "compared on no host" dropped a passing gate →
  regenerated from `INPLACE_CASES` and still compared; only
  `cases.native_dph_input` is history (D-7).
- **M2** recorded thread counts made the gate fail by construction →
  thread counts in the provenance block; only `XLA_FLAGS` and the device
  count are compared (§4.0, §4.5).
- **M3** the XLA cap flag may not exist → no guessed flag; affinity
  fallback; else the determinism runs mark allocation-dependent values,
  which come to the user (§4.0).
- **M4** FMA allowlist drafted from pre-D15 counts could not fail →
  counts set from the D15 head with source justification, approved at
  Batch 2; strict decrease where contractable scalar code exists (§4.1).
- Minors: `epoch_output` and `callback_arg` sections listed; the users of
  `EXPECTED_CHANGES` handled; line references corrected; branch order
  fixed (phase branch from master, master merged in after D-11); four
  determinism runs in Batch 1, `OMP_NUM_THREADS` of the 2-CPU run; the
  launcher and its checks in Batch 0; removed test ids listed for Batch
  1's gate; variables set before any phasic import; the laptop run's
  production flags noted; scripts/README.md amended; the installed-source
  check covers subpackages.

### Round 7 (Opus, adversarial, read-only, v7 at `496809e0`): CHANGES REQUIRED

0 blockers, 3 majors, 6 minors. Folded into v8:

- **M1** `parallel_compile=False` alone does not make XLA single-threaded,
  and phasic skips its config when jax is already imported → one launcher
  (`_golden_env.py`) sets a canonical `XLA_FLAGS` with Eigen threading
  off and the intra-op cap, `parallel_compile=False`, then activates
  phasic before any `import jax`; the cap is verified in Batch 0; D-10
  arm (d) for remaining XLA threads (§4.0, §4.12).
- **M2** the discretize pins are not fully reproduced, partly frozen, and
  regeneration breaks `:120` → per-section rule; `EXPECTED_CHANGES`,
  `ROUNDTRIP_EXPECTED_CHANGES` and the `:120` assertion retired; the
  meaning claim limited to compared fields (D-7).
- **M3** CPU allocation 4 vs 2-CPU gate shards; XLA pool axis unmeasured
  → XLA threads capped so allocation does not matter; shards are valid
  reference runs; a 2-CPU determinism run (§4.0).
- Minors: the phase branch cut after the D-11 merge, later workflow
  edits on the phase branch; Batch 2's gate relative to Batch 1's; the
  laptop run in Batch 0's steps and gate; phasic excluded from the
  package-list hash; fixed import order and the test's `OMP_NUM_THREADS`
  (2); `gate_match`'s nine settings quoted.

### Round 6 (Opus, adversarial, read-only, v6 at `812df21b`): CHANGES REQUIRED

0 blockers, 3 majors, 5 minors. Folded into v7:

- **M1** `PTDALG_CPUS=1` is a no-op once `XLA_FLAGS` holds a device
  count (inherited from an earlier test); the device count is a route;
  the JAX compilation cache is persistent → canonical `XLA_FLAGS` set (not
  inherited) with device count 1, fresh `JAX_COMPILATION_CACHE_DIR`,
  resulting flags and device count recorded and checked; fact 8
  corrected to "on JAX activation" (§4.0, fact 8).
- **M2** the TSan `XLA_FLAGS` setting is overridden by phasic's appended
  flag → `set_default_config(parallel_compile=False)` before activation,
  thread count recorded on the first dispatch (§4.12).
- **M3** regenerating "from the source commit" has no single commit, old
  trees predate R14 and the generator, locks differ → regenerate from
  today's code; the meaning is carried by the darwin gates passing
  bitwise on master today (laptop run at Batch 0); cluster values
  compared with the darwin records at tolerance; a sub-decision if the
  laptop run fails (D-7).
- Minors: D-11 merge before the smoke, from a separate branch, triggers
  dispatch-only until the phase merge; the stored base stays valid
  (tools hash and lock untouched); the build-id check replaced by
  source-file hashes; the D-4 floor defined; `PTDALG_CPUS` not used;
  determinism runs separate node and thread effects; CPU allocation
  fixed at 4 and recorded.

### Round 5 (Opus, adversarial, read-only, v5 at `e859c1f0`): CHANGES REQUIRED

1 blocker, 5 majors, 12 minors. Folded into v6:

- **B1** a new dispatch-only workflow cannot be dispatched from a branch
  → D-11 (recommended: early merge of the workflow files to master).
- **M1** cache keys include the build id and numpy version → pinned with
  both monkeypatched; a separate test that the real key follows the build
  id (§4.8, fact 16).
- **M2** the lock rule made lock bumps un-A/B-able → lock-bump commits
  exempt, gated by tolerance plus regeneration; phase branches carry no
  undeclared lock change; the refusal message says why (§4.12).
- **M3** golden-ab's pass rule undefined for added/removed values,
  errors, exception-file choice, one-ref runs, FMA mode → `change` input,
  file read from `after_ref`, entry kinds, errors fail, one-ref runs
  report-only, `fma` off/report/enforce (§4.12).
- **M4** D-7's regeneration changed what the records mean → regenerate
  from each record's source commit, then show today's code reproduces
  them; a D-7 sub-decision if an old tree cannot build.
- **M5** two more Rcpp examples → fact 14 and D-2 cover all three.
- Minors: sanitizer dispatch as a pre-merge gate step; `arm64-gates.yml`
  dispatch trigger; master §4 records in §3 and Batch 5;
  `probability_matching` facts and spy; environment package-list hash as a
  reference field; XLA device count fixed (`PTDALG_CPUS=1`); generators
  refuse off-reference writes, `--constraint gen5`; per-function FMA
  counts and the same-job pre-D15 comparison; an FMA driver independent of
  the generators; golden-ab installs as `install-dev` does and checks the
  build id; tolerances from three dispatches with a margin; mutation
  checks for the non-golden fixtures; Plan A files copied into
  `tests/pytest/data/plan_a/`; `is_cache_disabled` pinned; where the
  tolerance-mode mutation check runs; thread-dependent values reported to
  the user.

### Round 4 (Opus, adversarial, read-only, v4 at `2a5b134d`): CHANGES REQUIRED

0 blockers, 4 majors, 12 minors. Folded into v5:

- **M1** reference vs other host undefined → a classifier
  (`SLURM_CLUSTER_NAME` + CPU model), separate from the compared fields,
  unit-tested (§4.0).
- **M2** D15's flags were reference fields → repo-defined flags are code,
  not reference fields (§4.0).
- **M3** arm64 bit identity not carried past phase 1 → golden-ab fails on
  any change not in a user-approved exception file, runs the
  heap-perturbation re-run, refuses refs with different locks, and is a
  gate step of every phase from 2 on (master §4 and CLAUDE.md, Batch 5);
  D-4 names the master-plan amendment.
- **M4** one tolerance for all values → tolerance classes per value group
  with listed sources and measured spreads (FD gradients at ~1e-8), and
  "environment difference" as a listed source by amendment (D-4).
- Minors: Batch 2 ubuntu leg must be empty; golden-ab mechanics (one env,
  two checkouts, pip install, lock refusal, runcap, outputs to the
  artifact, time budget); FMA allowlist drafted from Batch 0's smoke and
  approved, inlined `pmadd` attribution, the JIT library disassembled
  before exit; heap perturbation bitwise in-process on every host; cache
  keys exact everywhere, a per-platform entry only if measured; D-7
  wording; two MPFR cells; laptop suite dropped; fact 8 (`JAX_PLATFORMS`,
  Apple performance cores); the GCC pragma unverified (limitation); D15's
  cross-platform purpose recorded informatively; subprocess per fixture
  file, measured; refusal-matrix platform findings only from the arm64
  subset.

### Round 3 (Opus, adversarial, read-only, v3 at `a8ae8bd8`): CHANGES REQUIRED

0 blockers, 8 majors, ~17 minors. Folded into v4, which also replaces the
cross-environment bitwise design (the source of most findings in rounds
1-3) by one reference environment plus same-job A/B checks:

- **M1** `mode=golden` would fail `ci_matrix.py` → separate workflow files
  (`golden-ab.yml`, `arm64-gates.yml`, `sanitizers.yml`); `native-tests.yml`
  and `scripts/gate` unchanged (§4.12).
- **M2** XLA as an arithmetic owner; missing variables → value classes
  dropped (tolerance outside the reference covers every owner); fact 8
  lists `XLA_FLAGS`, `PTDALG_CPUS`, `SLURM_*`, `JAX_COMPILATION_CACHE_DIR`;
  fact 4 records the XLA-computed fd golden values.
- **M3** no rule for "reference environment" → a named set of fingerprint
  fields; a reference-field change fails with "regenerate" (§4.0).
- **M4** FMA check without a pass criterion; JIT and cppimport not counted
  → committed allowlist, the job fails outside it, and the check covers
  one JIT library and one cppimport module (§4.1).
- **M5** sanitizer jobs that cannot fail; TSan with uninstrumented XLA
  threads; TSan setup details → known-findings file, fail on anything
  new, no `continue-on-error`; XLA single-threaded; Archer and
  mmap settings; D-10 widened to "no usable signal".
- **M6** D-7 conversion after the dispatch that needs it; the fd
  generator unnamed and in `experiments/` → D-7 ported and converted in
  Batch 1; the generator named (fact 4, D-7).
- **M7** no mechanism for the ubuntu spread → `golden-ab.yml` has an
  `ubuntu-latest` leg (§4.12).
- **M8** the phase-3 exception surface unpinned; int coercion → the
  `throw` census and `golden_p3_exceptions.json`; int coercion (§4.6).
- Minors: §4.7 waiver timing (Batch 1); Batch 0/1 dispatch refs and the
  generator registry for refs without generators; the
  `b3-scale-reality-findings.md:31` citation removed; Batch 3 reuses Batch
  2's after-side; the split form's noise floor and the A/A rule (D-3);
  `OMP_NUM_THREADS` is set by phasic, not by the gate (fact 16, §4.0);
  the test's comparisons in a subprocess with a fresh cache dir (§4.0);
  mutation check per comparison mode; the refusal fixture named, the CLI
  at every phase gate, the known-diffs allowlist, `pred_refuse` vs
  `model_refuses` (§4.3); the Rcpp stub check (D-2); one pixi env per leg
  (§4.12); JIT compilers in the fingerprint; `.p1_artifacts/` in
  `.gitignore` and artifacts treated as untrusted; `--no-rlimit` for the
  ASan probe (§4.12, fact 10); fact numbering; `graph_builder_ffi.cpp:1717`;
  epoch graphs classify as `'standard'` (fact 6); the corpus-axis tags'
  limitation (§4.7).

### Round 2 (Opus, adversarial, read-only, v2 at `40168da4`): CHANGES REQUIRED

1 blocker, 7 majors, ~20 minors. All folded into v3:

- **B1** arm64 generation used three batches before the job existed; no
  artifact hand-off → the generation part of the `macos-latest` job moves to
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
- **M4** no arm64 reference environment → `macos-latest` dispatch (§4.0, D-4).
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

### Batch 4 step 1: sanitizer build and ASan on the cluster (2026-12-22)

Built (commit `66feed9d`): CMake option `PHASIC_SANITIZE` (empty by
default, so the normal build is unchanged; a value goes to `-fsanitize=` on
every compile and link, with `-fsanitize-recover=all` for ASan/UBSan and
`-shared-libsan` under clang), and `scripts/sanitizers/`:
`build.sh asan|tsan TREE` (symbols kept), `run.sh asan|tsan TREE OUT`
(runtime preloaded, reports to `OUT/logs`, pytest through `run_pytest.py`
under runcap `--no-rlimit` plus the RSS watchdog), `run_pytest.py` (golden
launcher first; prints the launch record with thread counts),
`check_reports.py` (signature = report kind + first frame in `src/` or
`api/`; fails on any signature not in `known_findings.txt`) and an empty
`known_findings.txt`. `sanitizers.yml` runs the same scripts (ASan job:
GCC; TSan job: apt clang + libomp/Archer, `vm.mmap_rnd_bits=28`).

Cluster ASan run (job 14283255, GCC 13, throwaway worktree `p1-asan`):
build 105 s, peak 4.0 GB; the 13 files ran in 66 s, 202 passed, 6
xfailed, peak RSS 2.3 GB. Launch record: one device, one llvm-worker
thread, `OMP_NUM_THREADS=2`. One report, so the job FAILS as designed:

    AddressSanitizer: heap-buffer-overflow | ptd_b3_moments_core
    (src/c/phasic.c:11429; READ of 8 bytes just past an 8-byte array
    allocated by ptd_graph_add_edge / ptd_clone_graph)

Found by test (job 14283286):
`test_ffi_explicit_batch.py::test_public_pmf_and_moments_grad_of_direct_2d_theta_refused`.
Cause: the linear case of the moment-gradient contraction reads
`coefficients[j]` for every j < `param_length` from every tape-input edge,
including the starting vertex's edge, which carries one coefficient
(`s.add_edge(a, 1.0)` on a 2-parameter graph). The log, discrete and formula
cases skip starting-vertex edges; linear does not. Recorded as OI-179.
Values: the exact Jacobian equals central FD to 1.3e-10 on that graph, on
a start weight of 0.5 and on two start edges (probe
`p1-batch4-records/oi179_probe.py`, job 14283375; identical on the plain
and ASan builds), because the start edge's adjoint is 0. The defect is
the undefined read, and NaN if the stray word is inf or NaN. Report:
`p1-batch4-records/asan-14283255-report.txt`.

No UBSan report. TSan cannot run on the cluster (no clang in the box);
it runs on GitHub only.

### Batch 4 step 2: OI-179 fixed on master; ASan job passes (2026-12-22)

OI-179 was fixed on `fix/oi179-linear-start-edge` (`71dc8a28`): the linear
contractions of the moment and sojourn gradient cores (and the validator)
skip starting-vertex edges. Suite gate (setup A, `.gate_oi179`): PASS,
3548 passed, the known `test_fd_domain_steps_batch2[epoch-1e-05]` failing
on both sides. Merged into master `7eaf4650` on the user's word; master
merged into this branch `02872184` (OI-178 and OI-179 rows dropped from §2).

ASan job on the merged branch (cluster job 14287586, build and tests in one
job): 202 passed, 6 xfailed, 0 reports; `known_findings.txt` stays empty.
One intermediate rerun (build in one job, tests in a later job on another
node) failed 4 graph-cache tests with "package files changed while phasic
was being imported"; the stat tables agreed when re-read (job 14283571:
54 files, 0 differing) and the same tests passed in the next rerun, so it
was NFS attribute timing after a reinstall, not a defect. sanitizers.yml
builds and tests in one job on one runner.

Remaining for the Batch 4 gate: the user pushes this branch and dispatches
`sanitizers.yml` (ASan and TSan; TSan's result decides D-10) and
`arm64-gates.yml`.

### Batch 4 step 3: first GitHub dispatch of sanitizers.yml (run 51062528735, 2026-12-22)

ASan + UBSan (ubuntu-26.04, GCC 15): build OK, 202 passed, 6 xfailed,
0 reports, PASS. One device, one llvm-worker thread, OMP 2.

TSan (clang 21.1.8, libomp-21, `vm.mmap_rnd_bits=28`): build OK, the
runtime preloaded into CPython, 105 passed (1 deselected, OI-176), 0
reports, PASS; one llvm-worker thread, 28 Python-visible threads at the end.
But no Archer message appeared, and the log cannot show which OpenMP
runtime ran (the build output is filtered), so a green TSan job was not
yet evidence of a usable signal (D-10). `8e2f699c` makes it decidable:
build.sh prints the linked runtimes and refuses a TSan build without LLVM
libomp; run_pytest.py prints the runtimes mapped into the process
(`SANITIZER_LIBS`); run.sh fails the TSan job unless libomp and libarcher
were both loaded. The second dispatch decides D-10.

arm64-gates.yml (run 51062562233): its saved log was empty (saved before
the run finished); to be re-saved.

### Batch 4 step 4: second dispatch (sanitizers 51283256606, arm64 51281152968, 2026-12-23)

sanitizers.yml, with the `8e2f699c` checks: both jobs PASS.
- ASan + UBSan: links libgomp (GCC); mapped `libasan`, `libubsan`,
  `libgomp`; 202 passed, 6 xfailed, 0 reports.
- TSan: the extension links LLVM `libomp.so.5`; mapped at the end of the
  run: `libclang_rt.tsan-x86_64.so`, `libomp.so.5`, `libarcher.so` (no
  libgomp); 105 passed, 1 deselected (OI-176), 0 reports; one llvm-worker
  thread. So TSan runs with OpenMP under Archer and no D-10 fallback
  condition holds (Archer loads, the runtime preloads into CPython, no
  reports from jaxlib or CPython frames). Not shown: a positive control
  (that a deliberate race in an OpenMP region of the extension is
  reported).

arm64-gates.yml: cancelled again with no steps after 15 minutes
(07:57:20 to 08:12:20), as run 51062562233. The workflow's runner and
job settings equal golden-ab.yml's, whose macos-latest job ran on
2026-12-18 to 12-21; the job never started on a runner.

### Batch 4 step 5: D-5 amended, laptop arm64 gate (2026-12-23)

The GitHub arm64 job never got a runner (two runs cancelled after 15
minutes with no steps, a third waiting). The user decided: a green run of
`scripts/gate/arm64_laptop.sh` on the user's laptop counts as the arm64
gate (D-5 amended, see §5). The script: `arm64_laptop.sh TREE OUTDIR [--mb
MB] [--allow-dirty]`; refuses anything but an arm64 Mac and a dirty tree
(unless told, then the diff is kept); steps build, fingerprint,
equivalence, gate-files, jit-cpp, ctest (OI-141's test_c must fail by
assertion), each pytest step under runcap with a junit XML; the CTest
build goes to a temporary folder outside the tree. OUTDIR holds meta.txt
(commit, host, times), one log per step, fingerprint.json and
summary.txt, whose last line is ARM64 GATE PASS or FAIL.

### Batch 4 step 6: first laptop arm64 run (47c5faa9, 2026-12-23)

`arm64_laptop.sh` on the user's M1 Pro (macOS 27.2, Apple clang 21.0.0),
14 minutes: build, fingerprint, equivalence (88 passed), jit-cpp (57
passed; `pmf_from_cpp` compiles on macOS) and ctest (9/9; test_c fails as
OI-141 expects) PASS; gate-files FAIL: 216 passed, 2 failed, both in
`test_gate_golden_p3_exceptions.py`. Fingerprint: MPFR on, XLA FFI on,
OpenMP linked to libomp (the §4.12 question of whether macOS builds use
OpenMP: they do).

Cause, platform-independent: the OI-178 fix (master `56f9b788`, merged
here in `02872184`) added a throw site to each pybind callback builder
("the state-space callback returned no starting states"); no census rule
claimed them. The OI-178 gate ran on master, which lacks this phase-1 test,
and the gate files were not rerun after the merge. Fix: two rules and two
triggers (`callback_tuples_no_start`, `callback_tuples_param_no_start`);
fixture regenerated on the reference host (job 14349309, gen5 cn-1054):
only the two new cells and provenance/timing metadata change. Same job:
equivalence 88 passed, all `test_gate_*.py` 218 passed, mutation check
PASS for every fixture. Lesson: after merging master into a phase branch,
rerun the gate files before dispatching.

### Batch 4 step 7: laptop arm64 gate PASS (c98df391, 2026-12-23)

`arm64_laptop.sh` on the same M1 Pro, clean tree, 13 minutes
(18:30-18:43 UTC): build, fingerprint, equivalence (88 passed, 11
xfailed), gate-files (218 passed, 2 skipped, 11 xfailed), jit-cpp (57
passed) and ctest (9/9; test_c fails as OI-141 expects) all PASS;
summary ends ARM64 GATE PASS. This is the arm64 gate under amended D-5.
Record: `p1-batch4-records/laptop-arm64-c98df391/` (summary, meta,
fingerprint). With the sanitizer jobs green (step 4), Batch 4's gate waits
only on the user's sign-off and the D-10 decision.

### Batch 4 gate: signed off (2026-12-23)

The user signed off the Batch 4 gate: sanitizers.yml green (run
51283256606, ASan + UBSan and TSan), the arm64 gate green on the laptop
(step 7), the platforms record in README.md. D-10 decided: the TSan job
stays as built (see §5). Open, optional: a TSan positive control.

### Batch 5 step 1: records (2026-12-23)

- Master plan: §3 references re-checked at `ad8f10a1` (header says so;
  every reference opened at that commit; the callback-builder leak row now
  says OI-178 fixed it; the orphan-library row DONE by D-1). §4: the D-4
  listed source (environment difference, cross-host classes only) and how
  the fixtures, the A/B job and the arm64 gate work (D-5 as amended); the
  named gate steps of every phase from 2 on (golden-ab A/B, refusal-matrix
  CLI, arm64 gate, sanitizers dispatch for phases 3-14); the D-3 benchmark
  protocol and where the baselines are; the sanitizer job in the native
  checklist; supported platforms. §5 row 1: status.
- Windows confirmation (§4.13): the last release run, v0.32.2 (run
  27230368149, 2026-06-09), built and published Windows wheels (checked
  with `gh`, read-only).
- OPEN-ITEMS: OI-065 closed (D-9); OI-180 new (TSan positive control,
  optional); a phase-1 status paragraph. OI-128 was closed in Batch 1.
- CLAUDE.md: a section on the fixtures, how to regenerate them, the
  baselines and the gate steps of later phases.
- scripts/README.md: the stored-base rule amended (D-11); the box can read
  GitHub runs.
- Workflows: `arm64-gates.yml` gets push-to-master and pull_request
  triggers, `sanitizers.yml` push-to-master (D-11, at the phase merge).

### Batch 5 step 2: final gates on the merge candidate (2026-12-23)

- **Cluster suite gate, setup B** (`.gate_p1_b5`): base master `7eaf4650`
  (worktree p1-pre, rebuilt; the stored base `cd3ffe72` predates OI-178/179's
  `src/` changes) against p1 `b05fd979`, 6 shards each, scale tier
  included. `compare.py` with the 13 new files declared and Batch 1's
  `expect_change.tsv`: **GATE PASS**; 183 of 183 expected changes; baseline
  3548 passed, candidate 3615 passed, 135 new tests; the one failure is
  `test_fd_domain_steps_batch2[epoch-1e-05]` on both sides. Note: the scale
  test `test_coalescent_likelihood_and_gradient_at_scale[63262v]` took 654 s
  (master 559 s in the same gate). Record: `p1-batch5-records/gate_compare.txt`.
- **Refusal-matrix CLI** (job 14393402, gen5): unchanged, bitwise.
- **Notebook execute-smoke** (`nbsmoke.py`, the 28 notebooks of the
  Batch 0 scan, candidate p1 against master's library, jobs 14399294-97):
  no failure due to phase 1. One notebook reported "new",
  `popgen/coalescent-derived.ipynb` cell 13: both libraries raise the same
  RuntimeError (a discrete row sum above 1) at a different vertex and value,
  because the cell runs SVGD on unseeded sampled data. Every other failing
  cell fails with master's library too. Records:
  `p1-batch5-records/nbsmoke_part*.txt`.
- **`native-tests.yml`**: the user dispatches it on the final commit.

### Batch 5 step 3: adversarial implementation review (2026-12-23)

Two read-only reviewers, independent of each other: the fixture framework,
and build/CI/sanitizers/benchmarks. No blocker; no defect in `src/`. Every
claim was checked against the code before a fix; one was wrong (F3: the
installed `phasiccpp.cpp` ends with a fingerprint of every installed
header, phase 0c's G5, so the cppimport fixtures do rebuild on a header
change). The user chose to fix all listed findings and to amend D-4 for F1
(§5). Fixed in `64570831`: S1-S7, S10, F1, F2, F4, F5, F7-F10, and the
inherited-variable parts of F3 and F11. Recorded: OI-181 (S8), OI-182 (S9,
a notebook edit for the user), OI-183 (F6), OI-184 (rest of F11).

Verification on gen5 (`64570831`): every gate file passes in bitwise mode
(the mode is now printed); unit tests 36 + 13 + 11; mutation check 11 of 11
under the stricter rule (the failure must name the mutated cell and value).

**Found by the new positive control** (ASan job 14399328): the use after
free was reported, the signed overflow was not. Beside GCC's ASan, UBSan
ignores `log_path` and writes to stderr, and pytest's fd capture discarded
stderr of passing tests; so no ASan job before could have seen a UBSan
report in a passing test (no old log shows one, which proves nothing).
Fixed in `e4c9d16e` (pytest `-s`, stderr scanned). ASan job 14399395 on
`e4c9d16e`: build OK, install check OK, 202 passed, 6 xfailed, 0 reports,
control OK (both reports written and parsed): **PASS**. Record:
`p1-batch5-records/asan-14399395.out`. The TSan control runs only on GitHub.

### Batch 5: laptop arm64 gate on `72c8ed88` (D-5)

`scripts/gate/arm64_laptop.sh` on the Apple M1 Pro, macOS 27.2, clean tree,
13 minutes: **ARM64 GATE PASS**. It is the first arm64 run of the review
fixes: the moment-like arrays compared purely relatively (D-4 amendment)
pass in tolerance mode (`golden_elimination`, `golden_p2`, `golden_p3`,
`golden_p4`, `discretize_pins`); `api_pins`, `golden_p3_exceptions` and
`routing_gate` are compared bitwise (platform-independent); junit_check
passes on every step (equivalence 11 modules, gate files 23, jit-cpp 6).
Equivalence 88 passed, 11 xfailed; gate files 219 passed, 2 skipped, 11
xfailed; jit-cpp 57 passed; ctest 9 of 9. Record:
`p1-batch5-records/laptop-arm64-72c8ed88/`.

GitHub on `72c8ed88`: `native-tests.yml` run 51428785457 failed in the
Aggregate job only (all five shards, equivalence and CTest passed);
`sanitizers.yml` run 51428756352: ASan + UBSan passed, the TSan build step
failed. Logs read 2026-12-26 (after the user gave the box a read token and
the log host):

- **TSan build**: the extension was built correctly (linked
  `libclang_rt.tsan` and LLVM `libomp`), but the check
  `nm -D | grep -q __tsan_` failed. The review fix added `set -o pipefail`
  to `build.sh`; `grep -q` exits at the first match (line 378 of the
  symbol list), `nm` dies with SIGPIPE (141) and the pipeline fails:
  100 of 100 times on the cluster's ASan extension. The ASan branch has
  no `-q`, so it passed. Fixed: the two checks read all input
  (`> /dev/null`); 0 of 100 false negatives, a missing symbol still
  fails. A defect of the review fix, caught by the dispatch.
- **Aggregate**: one failed file, `test_fd_domain_steps_batch2.py`, every
  shard job green. Master's push run on `7eaf4650` (51062521512, same
  runner image `ubuntu-26.04`, provisioner 20261207.648) passed it. On the
  cluster the test's `[epoch-1e-05]` case fails identically on master and
  p1 (OI-157: 1.11e-6 against rtol 1e-6, deterministic on AMD EPYC); so
  the likely cause is the runner's CPU, which GitHub varies. Not
  confirmed: which case failed is only in the shard artifacts, which the
  box could not download then. `native-tests.yml` now prints the runner's
  CPU and every failed testcase's name and message in each shard's log.
  *2026-12-27 (artifacts readable):* shard 3 has exactly OI-157's case,
  `[epoch-1e-05]`, with the cluster's numbers (element 1, 4.729926 against
  4.729921, relative 1.10972e-6; 61 passed). The artifact does not record
  the CPU.
- *2026-12-27, user decision:* the case's tolerance is raised to 2e-6 in
  both of its checks (the reference allclose, and the slack in
  "no worse than today's error"; the second also failed on the cluster at
  5.25e-6 against 4.79e-6, hidden on GitHub because the first raised
  first). The test's 20 cases pass on gen5 (job 14522926); OI-157 closed.
  The known failure of the suite gates is gone: a later gate expects none.

### Batch 5 step 2 completed: GitHub runs on `8598f26a` (2026-12-27)

- **`sanitizers.yml` run 52082702829: PASS.** ASan + UBSan: build OK, 202
  passed, 6 xfailed, 0 reports; control OK (use after free and signed
  overflow written and parsed). TSan (clang 21, Archer, libomp): build OK
  (the pipefail fix), 105 passed, 0 reports; control OK (the OpenMP data
  race in `phasic_sanctl_race` reported and parsed). OI-180 closed. The run
  on `29340461` (52013195696) had passed the same way.
- **`native-tests.yml` run 52082717067, mode suite: PASS.** Equivalence
  gates, CTest + coverage, five shards, Aggregate "0 problem line(s)".
  `test_fd_domain_steps_batch2.py` 62 passed (shard 3, an Intel Xeon
  Platinum 8370C runner; the other shards: EPYC 9V45 x2, EPYC 7763, Xeon
  6973P-C). The run on `29340461` (52013198765) failed only that test's
  `[epoch-1e-05]` case, on an EPYC 7763, before the OI-157 tolerance.
- With the laptop arm64 gate on `72c8ed88` (nothing since touches that
  gate: sanitizer scripts, workflows, one test tolerance, records), every
  step-2 gate has passed. Waiting for the user's word on the merge (step 4).

### Batch 5 step 4: merge (2026-12-27)

On the user's word: `refactor/p1-inventory-gates` (`0eb66cba`) merged into
master with `--no-ff` as `4e92f4f0`; annotated tag `ssot-phase-1` on
`4e92f4f0`. New stored gate base: a one-side 12-shard gate of `4e92f4f0`
(worktree p1-pre, normal build), `~/phasic/.gate_a2_base_4e92f4f0/base`,
replacing `cd3ffe72`'s. Later phases rebuild the phase-1 benchmark side
from `4e92f4f0`. **Phase 1 done.**
