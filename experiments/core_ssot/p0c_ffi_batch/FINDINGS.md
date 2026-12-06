# Explicit 2-D theta into the FFI wrappers writes past the output buffer (review 6 m6)

Investigated on master `d13ec650` (worktree p0c-base, `PHASIC_SOURCE_DIR`
unset), 2026-12-06, before phase 0c Batch 1, at the user's request.

## Cause (read from source)

Six wrappers in `src/phasic/ffi_wrappers.py` declare an output buffer
WITHOUT a batch axis, whatever the shape of theta:

- `compute_pmf_ffi`: `times.shape` (:523-600)
- `compute_moments_ffi`: `(nr_moments,)` (:664-667)
- `compute_pmf_and_moments_ffi`: `(times.shape, (nr_moments,))` (:754-767)
- `compute_pmf_multivariate_ffi`: `times.shape` (:914-922)
- `backward_probabilities_ffi`: `(n_vertices,)` (:1147)
- `sample_path_conditioned_ffi`: `(max_length,)` twice (:1099-1106)

Their C++ handlers in `src/cpp/parameterized/graph_builder_ffi.cpp` read a
2-D theta as a batch and write one row per theta row, for example
`ComputePmfFfiImpl` (:332; dims at :361-395; loop writes
`result_data + b * n_times` at :396-450). `BackwardProbabilitiesFfiImpl`
reads the result dims but takes `batch_size = max(theta, target, result)`
(:1378), so it overflows too. `sample_path_conditioned_ffi` is affected by
source reading only (not probed).

Under `jax.vmap` (`vmap_method="expand_dims"`) JAX itself adds the batch
axis to the declared output, so the vmap route is correct. The sojourn
wrapper (:1036-1046) and the daisy-chain wrappers (:1459, :1515) already
declare `(batch, ...)` when `theta.ndim == 2`; they are not affected.

## Measured

- `explicit_batch_base_omp1.log` (`probe_explicit_batch.py`, raw wrappers,
  B=64, OMP_NUM_THREADS=1): every explicit-2-D case returns one row or
  crashes (-11 segfault / -6 abort), continuous and discrete alike;
  continuous moments returned exit 0 with shape (2,) (silent corruption).
  Every vmap case: exit 0, correct (64, ...) shape.
- `public_2d_base_omp1.log` (`probe_public_2d.py`): the PUBLIC route
  `Graph.pmf_from_graph(parameterized graph)` called as `model(theta_2d,
  times)` without vmap returns shape (3,) instead of (64, 3) in 3 of 3
  runs and segfaulted in 1 of 3. So a user reaches it through the public
  API; the usual outcome is a silently wrong result, sometimes a crash.
  The same call under `jax.vmap`: (64, 3), 3 of 3.
- Not thread-dependent (crashes at OMP_NUM_THREADS=1), not graph-kind
  dependent. Nested vmap (3-D theta) is refused cleanly
  (`graph_builder_ffi.cpp:375-377`).

## Does phasic or its suite reach it?

Suite run on the base with a logging plugin (`p0c_ffi_spy.py`, control
`test_spy_control.py` / `spy_control.log` passed) wrapping the six
wrappers. Output `spy_suite_base.log`; gate output
`/Users/kmt/phasic/.gate_p0c_ffispy` (outside the repo).

- Outcome identical to the earlier base run (`compare.py`: 3399 passed,
  0 failed, 113 skipped, 209 files both; GATE PASS). The plugin changed
  nothing.
- 0 calls with a 2-D theta (HIT lines: 0).
- 20,548 calls with a 1-D theta (SEEN lines), from 21 test files, covering
  five of the six wrappers: sample-path 20,002 (bffg under vmap), pmf 443,
  pmf-and-moments 56, multivariate 32, moments 15. Theta types:
  concrete arrays, `BatchTracer` (under vmap) and `DynamicJaxprTracer`
  (under jit).
- `backward_probabilities_ffi` has no caller in `src/phasic` (only its
  `__all__` export, `ffi_wrappers.py:1540`), so 0 calls is expected.
- Every in-package import of these wrappers is function-local
  (`__init__.py:4213`, `:9095`, `bffg.py:465`), resolved at call time,
  so the plugin's patch is seen; there is no direct `ffi_call` outside
  `ffi_wrappers.py`.

Conclusion: no phasic code path and no test reaches the overflow today;
user code does, through the public parameterized `pmf_from_graph` model
(and `pmf_and_moments_from_graph(use_ffi=True)`, same pass-through at
`__init__.py:9095-9116`, by source reading) called on a 2-D theta
without vmap. Not in OPEN-ITEMS.md before this investigation.

## Side finding

`probe_import_order_raw.py` / `import_order_raw_base.log`: calling a raw
wrapper with jax imported BEFORE phasic gives `XlaRuntimeError
INVALID_ARGUMENT: Failed to decode all FFI handler operands (bad operands
at: 3, 4)`; importing phasic first works. The public route works in every
order (`import_order_base.log`, with a RuntimeWarning when x64 is enabled
late).
