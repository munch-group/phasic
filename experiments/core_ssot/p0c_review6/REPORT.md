# Review 6 (Opus, adversarial): phase 0c Batches 1-4 against the Batch 0 findings

Scope: the remaining plan (v6, `core-ssot-p0c-core-fixes-plan.md`) Batches 1-4,
the Batch 0 findings (`core-ssot-p0c-findings.md` on `derisk/p0c-core-fixes`
at `35a63d2e`), and the prototype diff `master..derisk/p0c-core-fixes`
(master `d13ec650`). Focus requested by the user: regressions of caching and
of JAX compatibility (jit/grad/vmap, multi-CPU, multi-machine).

All probes ran under `scripts/gate/runcap.py` (peak RSS <= 1.1 GB), with
`PHASIC_SOURCE_DIR` unset on the prototype and set to the base worktree on
base. Probe scripts and logs are in this directory.

## Verdict

No BLOCKER for Batch 1. One MAJOR for Batch 2 (a measured regression in the
prototype's JIT library naming). Six MINOR, folded into Batches 1-2. NOTEs
record what was checked and found sound.

## Verification by the main session (2026-12-06)

The reviewer could not write this file, so the main session saved it and
checked the load-bearing claims:

- **M1 confirmed** from source (prototype `src/phasic/__init__.py:1329-1331`:
  fixed `lib_path + '.tmp'`, then `os.replace`) and from the logs
  (`probe_jit_fork_race_{tip,base}.log`: tip 4/4 fail, base 4/4 ok). The
  probe calls the real `_compile_wrapper_library`.
- **m1 confirmed** (`probe_jit_long_name_{tip,base}.log`).
- **m2 confirmed** (`_JIT_COMPILERS` is a process-wide cache,
  prototype `__init__.py:673-699`).
- **m5 confirmed** (prototype `graph_builder.cpp:794`: the non-finite test
  comes before `v < 0.0`).
- **N1 graph-cache key confirmed** (`callback_hash.py:806-808`: the build id
  is in the key).
- **m6 CORRECTED.** The crash is reproduced on master (base) with
  `probe_native_mv_race.py native`, 4 runs each: OMP_NUM_THREADS=4 gave 3
  segfaults (-11) and one abort (-6) after printing the result;
  **OMP_NUM_THREADS=1 ALSO crashed** (2 x -11, 1 x -6, 1 ok). The reviewer's
  "0 crashes at OMP=1" came from single runs of a different probe. So it is
  NOT shown to be an OpenMP race; the cause is undiagnosed (memory error in
  the explicit-2-D-theta discrete FFI path, or a misuse of that call form,
  both guesses). Still pre-existing (base and tip alike); the vmap route
  did not crash in the reviewer's runs (0/5 each).

## Findings

### M1 (MAJOR, Batch 2): concurrent compiles of the same key fail

The prototype links to the fixed name `<lib>_<key>.so.tmp` and then
`os.replace`s it. The artifact directory is shared on purpose with forked
processes (`_secure_artifact_dir` docstring, `__init__.py:739-753`:
"inherited across multiprocess forks, so parallel trace workers share the
parent's secure location"), and threads share it too. 4 forked children
compiling one wrapper: prototype 4/4 FAIL (3 x `ld: open() failed, errno=17
(File exists)` on the `.tmp`, 1 x `FileNotFoundError` from `os.replace`;
directory empty afterwards); base 4/4 OK. Linux not measured (base JIT never
compiled there, OI-127). Exposure: user code (a fork-start multiprocessing
pool or a thread pool building `pmf_from_cpp` / `moments_from_graph` models
before the parent compiled); no phasic-internal caller compiles in forked
workers (grep).

Fix (Batch 2): link to a unique temporary
(`f"{lib_path}.{pid}.{thread id}.{token_hex(4)}.tmp"`), keep the atomic
`os.replace` (last writer wins, identical bytes), remove the temporary in a
`finally`, optionally return `lib_path` if a concurrent builder installed it
after a link failure. Test: N >= 3 forked children and a threaded variant
compiling one key concurrently, macOS and Linux CI.

### m1 (MINOR, Batch 2): long model file names fail

`user_model_<stem>_<64 hex>.so.tmp`: a 200-byte stem exceeds the 255-byte
filename limit. Prototype: `RuntimeError ... linker command failed`; base
(8 hex): OK. Fix: truncate and sanitise the stem (e.g. 32 characters); the
full key keeps names unique.

### m2 (MINOR, Batch 2): tests against process-wide JIT state

`_jit_compilers()` caches `shutil.which` in `_JIT_COMPILERS` for the whole
process, so monkeypatching `shutil.which` to None after any earlier compile
in the same pytest process changes nothing. Fix:
`monkeypatch.setattr(phasic, "_JIT_COMPILERS", None)` or a subprocess. The
"`PHASIC_SOURCE_DIR` deleted" test should also assert that
`_jit_source_root()` equals `Path(phasic_pybind.__file__).parent/'include'/'jit'`.

### m3 (MINOR, Batch 1): the G5 definition of done was narrowed

Findings 0.8 replaces definition of done 3.1 (a real rebuild test) with a
static check, which cannot detect a fixture or docs module that stops
listing the installed `phasiccpp.cpp`. A real test needs no `install-dev`:
copy the installed `include/{c,cpp}` to `tmp_path`, build a minimal
cppimport module on the copied `phasiccpp.cpp`, edit a header in the copy
and regenerate it with `cmake -P cmake/phasic_api_fingerprint.cmake`, assert
the next import rebuilds and the one after reuses. If not built, record the
narrowed definition of done as a plan change for the user.

### m4 (MINOR, Batch 1): two test specs pass on base

- Continuous misuse: the base cell already refuses with the same message,
  because the rate-3 vertex carries a reward. D-6 (a)'s listed change holds
  only when every row with rate above 1 is on a ZERO-reward vertex; the test
  must use that shape and D-6's wording should be narrowed to match.
- "Fresh joint accepted": all-1 rewards are refused on base too (findings
  0.3 (iii)). Use zero rewards on the invalid rows (n=2: 3/9, n=3: 12/24
  invalid rows), with a positive control that fails if the was_dph
  exemption is removed.

### m5 (MINOR, Batch 1): -inf message

The prototype tests `!std::isfinite(v) || v > INT_MAX` before `v < 0`
(`graph_builder.cpp:794-799`), so -inf gets the "finite non-negative ...
got -inf" message, not the negative-reward branch findings 0.8 states.

### m6 (MINOR, Batch 1): pre-existing crash in the batched discrete FFI

Explicit 2-D theta into `compute_pmf_multivariate_ffi` or the 1-D
`compute_pmf_ffi` on discrete graphs (native or `discretize()`) segfaults
non-deterministically, base and tip alike (reviewer: 3-6 of 5-8 runs crash
at OMP=4; main session: crashes at OMP=1 as well, see Verification). Under
`jax.vmap` 0/5 crashes per route. Batch 1: write the new FFI refusal tests
unbatched or under vmap, never with an explicit 2-D theta; add an OI row
(cause undiagnosed).

## Notes

- **N1 caches.** `pmf_from_cpp` `_lib_cache`: correct key, no stale hits; the
  model file's PATH is now in the key (same text at a new path recompiles;
  `_fd_golden_cells.build("cpp")` recompiles every call, base hit by
  stem + md5); `discrete` left the key. `moments_from_graph` wrapper: an
  IMPROVEMENT (base recompiled every call at one path, where a same-path
  dlopen served the OLD code; now once per key per process). Graph cache:
  key includes the build id (`callback_hash.py:806-810`), so every rebuild,
  0c included, is a miss: no stale hits, no load failures; D-9's
  `GraphCacheLoadError` wrap is reachable only via a planted or corrupt entry
  under the current digest, so the Batch 3 test must plant one. `include/jit`
  adds no `.py`/`.so`, so the build-id file set is unchanged.
  `hierarchical_trace_cache` feeds `serialize()` output through JSON into
  `from_serialized` (safe under the strict reader); `deserialize_scc_synth`
  does not use `from_serialized`; no pickle support for `Graph` exists (no
  `__reduce__`, no `py::pickle`). Elimination tapes (in-memory, rev-3 mmap,
  per-SCC, `scc_compose`), `trace_cache`, `cloud_cache`, `compute_repository`:
  untouched. FFI thread_local caches: the multivariate check only reads the
  built graph; no new thread_local or destructor. cppimport (G5): one rebuild
  per header change; an identical reinstall does not thrash.
- **N2 JAX and multi-process.** Per particle: one added O(V+E) check in the
  multivariate handler (native discrete only); 0.79% of the transform at 60k
  vertices (findings 0.3 (iv)); continuous graphs unchanged. Refusals in the
  batched loop are caught per element (InvalidArgument); unbatched they reach
  the outer catch (Internal, `graph_builder_ffi.cpp:1110-1113`), a
  pre-existing split. `ptd_err` is `__thread` (`phasic.h:112`). The was_dph
  exemption holds on the FFI path (JSON `graph_builder.cpp:149-152`, set at
  `:293-296`; `probe_wasdph_ffi`: identical pmfs base vs tip for fresh joint
  graphs). JIT under jit/vmap/pmap unchanged (compile at model construction;
  evaluation via `pure_callback`). `_jit_key` ~9.6 ms per call, twice on a
  `pmf_from_cpp` miss; compiler `--version` once per process; never per
  particle. SLURM modules (`srun_magic`, `cluster_configs`, `parallel_utils`,
  `distributed_scc`, `scc_worker`) never read `PHASIC_SOURCE_DIR` or use the
  JIT; workers now find the installed tree (improvement for non-editable
  cluster installs); differing compilers give differing keys; spawned
  workers get separate directories; forked workers hit M1.
- **N3 C dialect.** The five JIT C files compile under clang with c11,
  gnu11, gnu17, gnu2x, c2x; they fail under gnu89 (only GCC < 5, which also
  lacks full `-std=c++14`). Optional: pin `-std=gnu11` (would refine signed-off
  D-5 (a); not required).
- **N4 message order.** Native rows are validated in index order before the
  rewarded-vertex check; a graph invalid in several rows may name a
  different vertex. No refusal added; Plan A grid 0 changes.
- **N5 continuous OI-119 defect.** Weakens no gate (one process per file);
  the same stale-`ptd_err` mechanism remains on the discrete transform for
  exempt was_dph graphs with negative weights; extending OI-119 covers it.
- **N6.** Rewards just below INT_MAX still exhaust memory (one auxiliary
  vertex per unit); do not test huge valid rewards.
- **N7.** §8 names no Batch 1 `--expect-change` file; use an empty,
  comment-only one (still enforces exact match).
- **N8 prototype fidelity.** Apart from M1/m1 the prototype matches §4 (G5
  byte-exact copy + newline + fingerprint, DEPENDS on the hashed files; D-1;
  D-2 pointer members, `_edge` copied, private constructor deleted; D-6
  checks, NULL checks, dead `vertices` removed, index mapped back via
  `new_graph_indices`; D-3/4/5 layout, `Path` in both branches, include list
  complete, `-I{root}/include` dropped, absolute compiler paths). Update the
  stale docstring `test_omp_exception_safety.py:207` ("Needs
  PHASIC_SOURCE_DIR") in Batch 2.
- **N9.** Master is still `d13ec650`; no rebase needed.

## Probe files

`probe_jit_fork_race.py` (+ `_tip`/`_base` logs), `probe_jit_long_name.py`
(+ logs), `probe_c_dialects.sh` (+ log), `probe_wasdph_ffi.py` (+ logs; both
runs hit m6), `probe_disc_mv_segv.py` (+ tip/base/repeat logs),
`probe_native_mv_race.py` (+ log), `probe_1d_disc_race.py` (+ log).
