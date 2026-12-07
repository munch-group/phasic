# Review 8 (Opus, adversarial): phase 0c review 7 fixes, Batch 3, Batch 4 at aad5a7f7

Scope: the code diff `fe601722..aad5a7f7` (commits f89b6163, 340e9e0a,
12adc127) and the records commit b0313d46. Probes ran under
`scripts/gate/runcap.py --mb 4000`, one process at a time, with
`PHASIC_SOURCE_DIR` unset on the tip; master comparisons used the p0c-base
worktree (d13ec650). The reviewer returned this report as text (it could not
write files); the main session saved it here and added the verification
section.

## Verdict

0 BLOCKER, 2 MAJOR, 2 MINOR, 5 NOTE. Both MAJORs are pre-existing (master
behaves identically) but sit next to what D-11 and review 7's M1 fix claim
to close. No regression against master was found in the three code
commits. The three changed test files pass on the tip (56, 25, 16 passed;
tip_new_tests.log).

## Verification by the main session (2026-12-07)

- **MAJOR 1 confirmed** from source: `graph_builder_ffi.cpp:747`
  (`if (bs[k] > 1 && bs[k] != batch_size)` lets a batch of 0 through) and
  `:775-776` (broadcast only for a batch of exactly 1); and from
  `probe_batch_shapes_{tip,base}.log`: theta (0,P) with times (3,n), theta
  (3,P) with times (0,n), and compute_pmf with theta (0,P) and times (3,n)
  exit -11 on tip and master.
- **MAJOR 2 confirmed** from source: `__init__.py:8878-8879` (exact
  Jacobian callback, `rw = rw[0]`) and `:9389-9392` (pybind forward
  callback, "take first reward vector"); from
  `probe_grad_vmap_rewards_{tip,base}.log` (vmap(grad) over theta and
  rewards: rows 1-2 wrong for ffi-exact, pybind-exact and pybind-fd,
  right for ffi-fd; tip and master identical) and
  `probe_forward_vmap_theta_rewards_{tip,base}.log` (use_ffi=False forward
  under vmap over theta and rewards: rows 1-2 wrong, [1.944, 5.710] for the
  true [2.778, 11.728]; tip and master identical). The cdf-zero callback
  (`__init__.py:~9420`) loops over theta rows with one rewards vector too
  (read from source).
- MINOR 1 and MINOR 2 confirmed against the cited lines. N1's stale comment
  confirmed (`graph_builder_ffi.cpp:30-37`).

## Findings

### MAJOR 1 (pre-existing): a zero-size batch on one operand segfaults

`graph_builder_ffi.cpp:747`: the mismatch rule accepts any operand batch of
0 or 1, but the broadcast flags (`:775-776`) are true only for exactly 1, so
a batch-0 operand is neither refused nor broadcast and the loop reads
`data + b*len` from an empty buffer. compute_pmf's check (`:459`) only
applies when both batches are above 1. The wrapper `_explicit_batch`
(`ffi_wrappers.py:116`) declares max(sizes), so it declares a full (B,n)
result. compute_pmf_and_moments_ffi with theta (0,P) and times (3,n) (also
theta (3,P) with times (0,n), and compute_pmf_ffi likewise) exit -11 on tip
and master. Reachable from the public models with direct batched operands
(for example an empty particle selection with a per-row times matrix); if it
does not crash, the result is computed from garbage theta and returned. vmap
is safe (B=0 returns empties). Fix: refuse any operand batch that is
neither 1 nor batch_size; refuse unequal sizes in `_explicit_batch`. The
sojourn, multivariate and sample-path handlers (`:1065-1067`, `:1500`,
`:1606`) likely share the pattern (guess, not probed).

### MAJOR 2 (pre-existing): under vmap with rewards mapped, the default route and the exact gradient silently use reward row 0

Two host callbacks assume a batched rewards operand holds identical rows:
`_exact_moments_jac_np` (`__init__.py:8878-8879`) and the pybind forward
callback (`:9389-9392`). Measured with `jax.vmap(jax.grad(loss))(TH, R)`:
exact gradient (default) on the FFI and pybind routes, and pybind FD, give
wrong rows 1-2 silently (row 1 [-1.080, -1.989] vs per-row [-2.623, -2.195];
row 2 [-2.628, -1.334] vs [-19.886, -1.953]); FFI FD is correct. The pybind
forward under vmap over (theta, rewards) gives wrong moments for rows 1-2.
vmap over rewards alone with the exact gradient raises (loud). Master is
identical, except that FFI FD over rewards alone returned zero rows there.
phasic's own callers are not hit (SVGD shares rewards across particles; the
multivariate wrapper loops in Python), so this is user-level only. The
review 7 M1 closure (OPEN-ITEMS.md:341) and the findings file present "vmap
over rewards" as fixed; only the FFI forward and FFI FD gradient are. Fix:
index rewards per row when the leading axis matches theta's batch, refuse a
mismatch. Test: vmap(grad) over (theta, rewards) equals stacked per-row
gradients on both routes, exact on and off.

### MINOR 1 (records): D-11's handler check recorded as exact

The findings Batch 1 paragraph ("exact result-size checks in their
handlers") and the closed D-11 row (OPEN-ITEMS.md:340, "refuse a result
buffer of the wrong size") overstate: only compute_pmf_and_moments uses
`ptd_ffi_check_result_size_exact` (`:759-762`); the others (`:442`, `:583`,
`:1054`, `:1495`, `:1595-1599`) refuse only `declared < required` (`:42`).
Batch 1's commit message (6c852cec) says "smaller than". Impact limited to
raw `ffi_call` users declaring an oversized result.

### MINOR 2 (records): OI-151 wrong about who can reuse a library

OPEN-ITEMS.md:301 says the artifact directory is per process "so only that
process can reuse it"; `_secure_artifact_dir` (`__init__.py:777-796`) is
inherited across forks (its docstring says so), so a forked child can reuse
a library named from stale bytes. Read from source.

### NOTES

- N1: stale comment `graph_builder_ffi.cpp:30-37` (justifies not refusing a
  larger buffer by "the unused 2-D-rewards branch", which the review 7 fixes
  removed).
- N2: override warning: same bytes at another path cost ~1.6 ms vs 1.0 ms
  per key (972 KB reread), negligible; WARNING visible at the default log
  level; a symlink to the installed tree does not warn; a relative path
  warns under its relative name and the once-set keyed on that string could
  hide a second warning after a chdir (cosmetic); the set is GIL-protected
  (worst case a duplicate warning). probe_override_warning.log.
- N3: shapes that work: vmap over theta, times, rewards, times+rewards, B=1,
  bitwise equal to per-row; vmap B=0 empties; nested vmap and vmap over a
  direct 2-D operand fail loudly; the exact size check is right for the
  unbatched branch and discrete graphs; nothing in src/phasic passes 2-D
  rewards to the wrapper (`_check_rewards_len`, `__init__.py:9040`, refuses
  them first); the model_bwd reduction (`__init__.py:9641`) only applies
  with 1-D theta and 2-D times.
- N4: serialize reader: every from_serialized call
  (`hierarchical_trace_cache.py:442/730/758/864`, `graph_cache.py:347`) is
  fed serialize() output only; distributed_scc and `_apply_weight_callback`
  do not reach it; no pickling or deepcopy hooks; GraphCacheLoadError
  propagates uncaught through Graph.__init__. Nit (pre-existing): a dict
  missing only `vertex_indices` raises a bare KeyError, not ValueError.
- N5: JIT wrapper directory and cache: temporary wrapper names unique per
  create (no fork/thread collision); the user model is included by absolute
  path; `_lib_cache` keyed on a key-bearing path cannot alias two builds; the
  other `_lib_cache` writer (`__init__.py:4671`) is unreachable; the
  artifact directory is never removed at exit (pre-existing).

## Probe files

probe_batch_shapes.py, probe_grad_vmap_rewards.py,
probe_forward_vmap_theta_rewards.py, probe_override_warning.py, their
`_tip` / `_base` logs, and tip_new_tests.log.
