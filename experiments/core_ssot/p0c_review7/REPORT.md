# Review 7 (Opus, adversarial): phase 0c Batches 1-2 implementation at fe601722

Scope: the code diff `d13ec650..fe601722` outside experiments/ and
plans-and-findings/ (34 files), against plan v8 §3, §4, §5, §7 (Batches 1-2)
and §12. Probes ran under `scripts/gate/runcap.py --mb 4000`,
`PHASIC_SOURCE_DIR` unset on the tip; base runs used the p0c-base worktree's
interpreter (`PHASIC_SOURCE_DIR` set to that worktree only for its JIT
probe). Probe scripts and logs are in this directory.

## Verdict

0 BLOCKER, 2 MAJOR, 4 MINOR. Both MAJORs are pre-existing (measured on
master too) but sit inside what Batches 1-2 claim to close (D-11's batch
axis; Batch 2's one source rule and key over every input). One regression
against master (m1), on a call form outside the documented contract.

## Verification by the main session (2026-12-06)

The reviewer returned this report as text; the main session saved it and
checked the load-bearing claims:

- **M1 confirmed** from source (`graph_builder_ffi.cpp:714-725`, the guard's
  batch size uses theta and times only; `:729` the branch; `:847` the
  unbatched branch; `:42` the check is `declared < required`) and from
  `probe_pam_vmap_rewards_only_{tip,base}.log` (rows 1-3 zero on both).
- **M2 confirmed** from source (`__init__.py:1305`,
  `tempfile.NamedTemporaryFile(suffix='.cpp', ...)` with no `dir=`; quoted
  `#include "phasiccpp.h"` at `:1259`, `:4524`, `:4750`) and from
  `probe_jit_tmpdir_header_plant_{tip,base}.log` (the planted `#error`
  header is compiled on both).
- **m1 confirmed** from `probe_d11_leading1_{base,tip}.log` line 11: master
  gives grad `[-1.0596, -0.4548]` for theta `(P,)`, times `(1,n)`; the tip
  raises `TypeError: dot_general ... (2,) and (1,)`; and
  `probe_d11_times_batch_grad_tip.log` (exact off: the gradient equals the
  sum of per-row gradients).

## Findings

### M1 (MAJOR, pre-existing, D-11 scope): vmap over rewards alone returns zero rows from compute_pmf_and_moments_ffi

The handler parses a rewards batch (`rewards_batch_size`,
`graph_builder_ffi.cpp:699-703`), but its batch rule (the guard's `nb`,
`:714-725`, and the branch, `:729`) looks at theta and times only. Under
`vmap_method="expand_dims"` mapping only `rewards` delivers theta `(1,P)`,
times `(1,n)`, rewards `(B,V)`, so the handler takes the unbatched branch
(`:847`) and writes row 0; JAX declared `(B,n)` and `(B,nr)`, so rows
1..B-1 are uninitialised buffer memory (zeros in the probe runs), with no
error. DoD 9a asks to refuse a result buffer "whose size does not match";
the implementation checks "smaller than" (`ptd_ffi_check_result_size`,
`:42`), so an under-write passes. Evidence:
`probe_pam_vmap_rewards_only.py` (tip and base identical). The default
route (`use_ffi=False`) fails loudly on the same call form. phasic itself
never vmaps over rewards (the multivariate wrapper loops in Python,
`__init__.py:10748`, `:10779`).

Failure scenario: `jax.vmap(lambda r: model(theta, times, rewards=r))(R)`
on a `use_ffi=True` model returns zero rows silently.

Fix: include `rewards_batch_size` in the batch rule, broadcasting theta and
times as the multivariate handler does; optionally make the guard exact for
the 1-D-rewards case. Test: vmap over rewards only, bitwise equal to
stacked per-row calls, on both FFI routes.

### M2 (MAJOR, pre-existing, Batch 2 scope): the JIT wrapper is written to the shared temp directory, which becomes a hidden first include root

`_compile_wrapper_library` writes the wrapper with
`tempfile.NamedTemporaryFile(suffix='.cpp')` into the default temp
directory (`__init__.py:1305`; world-writable `/tmp` on Linux). Every
wrapper does `#include "phasiccpp.h"` (quoted), and a quoted include
searches the including file's directory before any `-I`. So a
`phasiccpp.h` in the temp directory is compiled in, though it is neither
in `_jit_key` nor under `_jit_source_root`: the one source rule (§4.3, R7)
and "the key covers every input" both fail. `_secure_artifact_dir`'s
docstring (`:739-753`) names this planting risk on shared nodes.
Evidence: `probe_jit_tmpdir_header_plant.py` (tip and base).

Failure scenario: on a shared cluster node another user plants
`/tmp/phasiccpp.h` and gets code execution in every phasic JIT build; or a
stale copy in `/tmp` is compiled silently.

Fix: `NamedTemporaryFile(dir=_secure_artifact_dir(), ...)` (0700, per
process). Test: plant a `#error` header in a TMPDIR the test controls;
`moments_from_graph` must still compile.

### m1 (MINOR, regression vs master on an off-contract form): gradient through pmf_and_moments_from_graph(use_ffi=True) breaks when the batch rides on times

With 1-D theta and 2-D times, D-11 now declares moments `(B,nr)`
(`ffi_wrappers.py:786-788`); the model backward contracts the exact
Jacobian as `_exactJ.T @ g_moments` (`__init__.py:9590`), assuming
`(nr,)`; `exact_moment_grad` defaults to True.

| call (theta 1-D) | master | tip |
|---|---|---|
| times (1,n), grad, exact on | correct `[-1.0596, -0.4548]` | TypeError (dot_general (2,) vs (1,)) |
| times (2,n), grad, exact on | moments buffer overrun | custom_vjp shape error |
| any 2-D times, exact off | | correct (sum of per-row gradients) |
| use_ffi=False, 2-D times | refused | refused |

Fix: in `model_bwd`, reduce `g_moments` (and `g_pmf` where needed) over
leading axes when theta is 1-D, or refuse a 2-D times there with the same
"use jax.vmap" message the 2-D theta gets. Test: gradient with times
`(1,n)` and `(2,n)` equals the sum of per-row gradients, exact on and off.

### m2 (MINOR): pmf_from_cpp computes the key twice

`cache_key = _jit_key(wrapper_code, cpp_path)` (`__init__.py:4799`) and
`_compile_wrapper_library` recomputes it (`:1297`). If the model file or
`PHASIC_SOURCE_DIR` changes between the two hashes, `_lib_cache[K1]` holds
the library built for K2. Millisecond window; a guess-level risk, not
measured. Fix: compute once and pass it in, or return it.

### m3 (MINOR): a leftover PHASIC_SOURCE_DIR silently overrides the installed tree

Logged once at INFO (`:638`), invisible by default. Not a regression (the
variable won on master too), but now unnecessary, so a stale value is more
likely to go unnoticed. Suggestion: WARNING when it is set and its source
bytes differ from the installed tree (`_jit_key` reads both already).

### m4 (MINOR, merge state): Batches 1-2 alone leave the records stale

OPEN-ITEMS would still show OI-019/020/033/088/118/127 open though fixed;
CLAUDE.md lacks the JIT-rule paragraph; no OI row for the explicit-2-D-theta
overflow. The code is not broken by stopping after Batch 2 (Batch 3 is
independent); misleading records only, already scheduled for Batch 4.

## NOTEs: checked and not refuted

- D-6 transform (`phasic.c:6907-7146`): the negative check and native row
  validation run before any allocation; every new allocation NULL-checked;
  each error path frees `non_zero_rewards`, `new_graph_indices` and `graph`
  exactly once; the dead `vertices` copy and its double free are gone;
  `new_graph_indices[i]` in the index-mapping message stays in range.
- `rewards_to_int_or_throw`: `isfinite` before `< 0` (review 6 m5); throws
  inside per-element try blocks in the OMP loops; the pybind route has no
  OMP region. Multivariate handler check throws inside the loop's try
  (batched) or outer try (unbatched); `ptd_err` is thread-local.
- D-1: `phasic_factorial` (double product) exact to 22!, so k <= 20 is
  bit-identical; the C++ API no longer depends on `long` width.
- D-2: pointer members keep the old reference lifetime semantics; implicit
  copy constructors still copy the handle; `_edge` now copied on
  assignment; the private aliasing constructor is gone with no other user;
  the 7 CTest and cppimport cases assert values.
- D-11: wrapper batch rules match each handler's dims code (compute_pmf
  `:427`, moments, multivariate, backward, sample-path); the vmap route is
  unchanged; nested vmap fails as on master; B=0 direct `(0,P)` returns
  `(0,3)` on the tip vs a segfault on base (`probe_d11_empty_batch.log`);
  backward refusals use per-example ndim under `vmap(grad)`; a leading
  dimension of 1 now returns `(1,n)` instead of `(n,)` (plan §4.5's choice;
  only the times case above affects gradients).
- JIT: installed `include/jit` equals the checkout byte for byte (15 files);
  every quoted include in the set resolves inside it; installed beside
  `phasic_pybind` (right for wheel, conda and editable installs). The key
  covers the wrapper text, user file path and bytes, the 15 files, the
  include/C/C++ flag lists (root included) and absolute compiler paths plus
  `--version`; it omits compiler-affecting environment variables (CPATH,
  SDKROOT), negligible because the artifact directory is per process.
  Unique temporary plus `os.replace` publishes only complete libraries; the
  link-failure fallback can only return a same-key library; replacing a
  dlopen'd library is safe. Names: stem sanitised and cut to 32 characters,
  longest ~150 bytes. No silent fallback: missing files or compiler raise
  naming the root or compiler. CMake does not pin the C standard (D-5).
- G5: the CMake script copies byte-exactly and adds a newline only when
  missing; `DEPENDS` covers the hashed files and the script; the rebuild
  test re-derives the installed file.
- Tests: D-11 tests compare bitwise with vmap and stacked rows; the
  handler-guard test uses a hand-made undersized result; OI-146 strict
  xfails pin plausible exception classes; compare.py's expect-change mode
  fails on unlisted and on listed-but-missing changes; no vacuous asserts.
- Project rules: no new pointer-address ordering (R14), no notebook, SVGD,
  pyproject.toml or pixi.lock changes.

## Probe files

probe_d11_leading1.py (+ _tip.log, _base.log), probe_d11_times_batch_grad.py
(+ _tip.log), probe_pam_routes_times2d.py (+ .log), probe_pam_vmap_rewards_only.py
(+ _tip.log, _base.log), probe_jit_tmpdir_header_plant.py (+ _tip.log,
_base.log), probe_d11_empty_batch.py (+ .log).
