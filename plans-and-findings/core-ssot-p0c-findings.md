# Refactor phase 0c (cheap core fixes): Batch 0 findings

Plan: [core-ssot-p0c-core-fixes-plan.md](core-ssot-p0c-core-fixes-plan.md)
v6 (signed off 2026-12-06, decisions D-1..D-10 all option (a)). Batch 0
runs on branch `derisk/p0c-core-fixes` (worktree
`/Users/kmt/phasic/.claude/worktrees/p0c-derisk`), which is never merged.
Evidence (scripts and logs) is in `experiments/core_ssot/p0c_batch0/`
(results in its `results/` subdirectory).

Labels used below, in plain words: D-1 = one factorial helper (OI-088,
moments overflow); D-2 = pointer members in the C++ `Vertex` / `Edge` /
`ParameterizedEdge` wrappers (OI-118, copy-assignment rebinding the graph);
D-3/D-4/D-5 = the JIT's installed source tree, its per-process library
cache keyed in the file name, and the compiler dialect (OI-089, OI-127);
D-6 = refusing invalid rewards and validating native discrete rows in the
discrete reward transform (OI-019, OI-020); D-7 = classifying the 36 tests
that newly run; D-9 = the serialize reader's error class; G5 = the
cppimport fingerprint line; "base" = the library at master `d13ec650`;
"tip" = the prototype on this branch.

**Status (2026-12-06): 0.0-0.7 measured except the items marked PENDING.**

## Setup

- Base `d13ec650` (master after the 0b merge); master CI run 47556603186
  green (checked 2026-12-05).
- Worktrees, each with its own pixi environment, built by
  `install-dev` with `PHASIC_SOURCE_DIR` unset: `p0c-base` (detached at
  base), `p0c-derisk` (this branch). `install-dev` did not modify
  `pyproject.toml` or `pixi.lock` in either.
- Prototype commits on this branch: `d2f63d52` (0.0 gate tools),
  `699d5ba0` (ASan script + D-2), `568a6945` (D-6), `8ae9bd2e` (D-1),
  `524e8326` (JIT set + rule + key, G5), `326ce63e` (grid driver + probes),
  then evidence commits.

## 0.0 Gate tools

`compare.py --xfail-class` / `--expect-change FILE` (tab-separated
`ID FROM TO`; refuses together with `--allow-change`, exit 2) and
`provenance.py` fields `phasic-source-dir` and `compilers`. The self-test
(`scripts/gate/selftest_tools.py`, 8 expect-change checks incl. an id with
a space and the refusal of both options) passes.

## 0.1 Base baseline (macOS, `PHASIC_SOURCE_DIR` unset)

`/Users/kmt/phasic/.gate_p0c_base`: 209 files; every file exits 0 except
three with no non-slow tests (exit 5: `test_mcmc.py`, `test_svgd.py`,
`test_trace_recording.py`). Provenance: clean tree, source dir unset,
`cc=/usr/bin/cc g++=/usr/bin/g++`.

## 0.2 D-2 (C++ API copy-assignment)

ASan + UBSan build of `scripts/asan/cpp_api_cases.cpp`, one process per
case (`results/asan_{base,derisk}/`):

| case | base | tip |
|---|---|---|
| prev_assign (`prev = v`) | heap-use-after-free | ok, clean |
| cross_vertex | assertion: left graph's C graph replaced | ok, clean |
| cross_edge | assertion: left graph's C graph replaced | ok, clean |
| cross_pedge | assertion: left graph's C graph replaced | ok, clean |
| edge_update (`update_weight` after `e1 = e2`) | assertion: weight 3, expected 7 | ok, clean |
| vec_erase (middle element) | heap-use-after-free | ok, clean |
| vec_sort (unsorted) | heap-use-after-free | ok, clean |

The same seven cases through cppimport against the INSTALLED headers
(`p0c_asan_cases_fixture.cpp`, `run_cppimport_cases.py`, no ASan): tip 7/7
pass; base 7/7 fail (3 segfaults, 1 abort, 3 assertions). The existing
cppimport tests (`test_cpp_add_epoch_lossless.py`,
`test_cpp_from_callback.py`: 17 passed, fixtures freshly rebuilt) and both
docs modules (`cpp_state_spaces`, `cpp_callback_construction`, read-only
copies; `coalescent(4)` returns a 6-vertex graph) build and run on the tip.

## 0.3 Discrete reward transform (D-6)

**(i) Double free / "Failed to clone edge": not reproduced; recorded as
unreachable from public input, with the reasons, plus one new base defect.**

- The double free sits on the error path of the SECOND check (base
  `phasic.c:6993-7012`), which examines transformed-graph vertices whose
  reward is not 1. A search over 144 non-negative shapes (an invalid
  zero-reward row feeding a reward-2/3 vertex, row sums up to 5;
  `probe_double_free.py`, `results/double_free_search_base.log`) never
  reaches it: every input is accepted. The elimination of zero-reward
  vertices redistributes their mass proportionally and absorbs self-loops,
  so a rewarded vertex whose own row passed the first check keeps a valid
  row (this explanation is read from the outcomes, not traced line by line
  through `_ptd_graph_reward_transform`).
- Negative weights on a zero-reward vertex (set through parameterized edges;
  `probe_double_free_neg.py`, `probe_dropped_edge.py`,
  `results/double_free_neg.log`, `dropped_edge.log`) do not reach it either,
  for a worse reason. **New base defect:** when the negative share lands on
  another vertex (a -> b 0.6, b -> d -0.5), the elimination's internal
  `add_edge` refuses the -0.3 edge, the transform carries on WITHOUT it and
  returns a graph in which d is unreachable (pmf [0.9, 0.09, …], wrong), and
  the refusal message stays in the C error buffer: the next, unrelated
  `add_edge` (weight 1.0 on a fresh graph) raises "Edge weight evaluates to
  non-positive value '-0.300000'". So §2.5's "a NEGATIVE weight on a
  zero-reward vertex also returns a clean pmf" was a wrong pmf. The tip
  refuses this input up front (finite non-negative weights on every native
  row) and the next call is clean. A weight of exactly 0 does not trip it
  (base creates a 0-weight edge, no stale error; `dropped_edge_zero.log`).
- "Failed to clone edge" (`phasic.c:1344`): `ptd_graph_add_edge` refuses only
  NULL/empty coefficients, a self-loop, a non-positive weight at theta = 1,
  or an allocation failure (`:4948-`), and every edge of an existing graph
  passed the same checks when it was made. Reachable, as far as read from
  source, only on allocation failure or via an internal edge creator that
  bypasses `add_edge` (not audited).
- Under ASan + UBSan (`run_cpp_direct_cells.sh` with `SAN=1`,
  `results/cpp_direct_cells_asan.log`): base negative reward = "calloc
  parameters overflow: count * size (-1 * 8)" at `phasic.c:7021` (§2.5's
  prediction); on the tip, both refusal paths (invalid row, negative
  reward) exit 0 with no report.
- The tip removes the double free in code regardless (the dead `vertices`
  array is gone).

**(ii) Plan A grid** (`scripts/gate/plan_a_grid.py`; base with
`PHASIC_SOURCE_DIR` = the base worktree, no installed JIT tree; tip unset,
with the JIT tree; `install-dev` immediately before each):
`compare_grid.py` checked both provenance records and compared **1816
cells: 0 changed**; the g3 summaries are byte-identical
(`results/plan_a_grid_compare.log`, `grid_provenance_{base,tip}.txt`).
As §2.5 predicted, the grid does not reach the changed routes.

**Dedicated cells** (`results/dedicated_cells_*.log`,
`cpp_direct_cells.log`; one process per cell, 3 GB cap):

| cell | base | tip |
|---|---|---|
| direct transform, valid (pybind) | pmf | same pmf |
| direct, invalid native row (pybind) | ACCEPTED, pmf [0.3, 0.21, …] | refuses: "outgoing rate <= 1. Is '1.5'" |
| direct, negative reward (pybind) | CRASH (exit 245) | refuses: "Expected a non-negative integer reward … Is -1." |
| direct, valid / invalid row / negative (C++ API) | 3 vertices / ACCEPTED / CRASH (245) | 3 vertices / refuses / refuses (same messages) |
| continuous graph to `reward_transform_discrete` | refuses ("outgoing rate <= 1. Is '3'") | same |
| multivariate FFI: valid | pmf | same pmf |
| multivariate FFI: invalid row | ACCEPTED | refuses (row message) |
| multivariate FFI: negative | refuses | same |
| multivariate FFI: NaN | ACCEPTED (= reward-0 pmf) | refuses ("finite non-negative integer … no larger than 2147483647; got nan") |
| multivariate FFI: > INT_MAX | killed (exit 247, memory) | refuses (same message, got 2147483648) |
| multivariate FFI: +inf | not run (exhausts memory) | refuses (got inf) |
| 1-D FFI: invalid row / negative | refuses / refuses | same |
| 1-D FFI: NaN | ACCEPTED | refuses |
| 1-D FFI: > INT_MAX | killed (exit 247) | refuses |
| pybind `compute_pmf_and_moments`: invalid row / negative | refuses / refuses | same |
| pybind: NaN | ACCEPTED | refuses |
| pybind: > INT_MAX | killed (exit -9 at 2.2 GB, 179 s) | refuses |

Every tip change is a listed D-6 change (an invalid input that crashed,
exhausted memory or was silently accepted now refuses); no valid cell
changed.

**(iii) New refusals.** Fresh `joint_prob_graph(discrete=True)` (n = 2, 3,
4; before and after `update_weights`), a `discretize(0.3)` result and a
valid native DPH, each with all-0 and all-1 rewards
(`results/refusals_iii.log`): **base and tip line-for-line identical, no
new refusal**. Note on §2.5's wording: fresh joint graphs with all-1
rewards ARE refused on base too (by the pre-existing check on rewarded
vertices, "Is '3'/'6'/'10'"; matches review 1's log); "today's transform
accepts them" holds for the zero-reward rows the new check would reach,
which the was_dph exemption keeps accepted. Suite-wide: PENDING (derisk
gate vs base; any discrete test that newly fails). `testcpp.cpp:194-225`
(CTest): PENDING.

**(iv) Cost at ~60k vertices.** End-to-end through Python
(`results/transform_cost.log`, 60,001 vertices, ~96k edges): base and tip
medians 191-236 ms with a ±10% run-to-run spread (interleaved runs order
both ways), so the difference is below resolution. Isolated in C++
(`probe_rowcheck_cost.cpp`, same shape): the row check takes **0.46 ms
against 59.0 ms for the transform, 0.79%**, under the 5% threshold.

## 0.4 JIT (D-3, D-4, D-5, D-7)

**(i) Local classification of the 36 tests.** PENDING (derisk gate
`/Users/kmt/phasic/.gate_p0c_derisk` running).

**(ii) Linux.** PENDING (native-tests run 47604587019, ref
`derisk/p0c-core-fixes`, mode suite).

**(iii) Golden cells and the installed tree.** The installed
`phasic/include/jit/` (15 files) is byte-identical to the checkout's copies
(`results/jit_tree_bytes.log`). The bitwise golden check is
`test_fd_domain_steps.py` (`tobytes` equality, `:77`), which on the tip
compiles from the installed tree (`_ensure_source_dir` removed): PENDING
with the derisk gate.

**(iv) Recompile after a changed tree** (`probe_jit_recompile.py`,
`results/jit_recompile.log`; `PHASIC_SOURCE_DIR` = a temp copy of the
installed tree, one process): first call builds one `user_model_*` and one
`moments_*` library; an unchanged tree builds nothing new (reused); a
comment appended to the copy's `src/c/phasic.c` builds a new library for
each caller; values bitwise equal throughout. **RECOMPILE_OK.**
Observation: the key includes the user model file's PATH (its relative
`#include`s resolve from its directory), so the same model text written to
a new temp path compiles again (`_fd_golden_cells.build("cpp")` does this
on every call). Correct, possibly worth a sentence in the `pmf_from_cpp`
docstring.

**(v) Editable install.** PENDING.

## 0.5 G5 (cppimport fingerprint)

(iii) The installed `phasiccpp.cpp` equals `src/cpp/phasiccpp.cpp` byte for
byte (91,550 bytes), then one added newline (the source has none), then the
112-byte line `// phasic-api-fingerprint: sha256=a82d75ac… validators=0`
(`validators=0` = the B3 de-risk validators are off, the default).
(i)/(ii) (`probe_g5_rebuild.py`): with no change, a second import reuses
all three modules (`cpp_state_spaces` copy and both test fixtures); after a
comment-only change to `api/cpp/phasiccpp.h` and `install-dev`, the
fingerprint became `05d9b591…` and the next import REBUILT all three; the
import after that reused them. Reverted and reinstalled (fingerprint back
to `a82d75ac…`).

## 0.6 Serialize producers (D-9)

`serialize()` on 13 graph kinds (constant; linear, log, formula, callback
continuous; native DPH; discretize; joint continuous and discrete; epoch;
reward-transformed continuous and DPH): base and tip identical; union **16
keys = §2.7's list exactly** (`weight_formula_tape` only in formula mode)
(`results/serialize_producers_*.log`). `~/.phasic_cache` (read-only
listing, `PHASIC_CACHE_DIR` unset): `graphs/` holds **no entries**;
`parameterized_reward_compute/` is the C tape cache, not serialize dicts
(`results/phasic_cache_listing.txt`). No key outside §2.7.

## 0.7 Factorial (D-1)

`moments(k)`, k = 1..25, on Exp(1) and Erlang(3) (`results/factorial_*`,
`check_factorial.py`): pybind bitwise unchanged for k <= 12, C++ API for
k <= 20; above those base is wrong (max relative error 1.0) and the tip
matches the closed form exactly (relative error 0 for every k <= 25).
**Criteria met.**

## 0.8 Batches 1-4 re-evaluated

PENDING (after the gates).

## 0.9 For the user before Batch 1

PENDING: the D-7 table, Plan A grid changes (none), new refusals (none so
far), producer keys outside §2.7 (none), contradictions of §2 (none so far;
the §2.5 wording note above).
