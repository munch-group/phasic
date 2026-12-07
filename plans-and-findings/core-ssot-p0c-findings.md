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

**Status (2026-12-07): Batches 0-3 done and gated; Batches 1-2 with the
review 7 fixes merged into local master (`f4341e93`, not pushed); Batch 4
(records, notebooks, implementation review 8 and its fixes, final gates)
done and gated on branch `refactor/p0c-core-fixes` (`354283d9`), awaiting
the user's merge decision. Implementation sections start at
"Batches 1-4" below.** (Batch 0 text unchanged: written on the de-risk
branch and brought over with its evidence directory in Batch 4.)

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
which the was_dph exemption keeps accepted. **Suite-wide: no new
refusal** — the local gate (0.4 (i)) and the Linux run (0.4 (ii)) change
no outcome other than the JIT's 36 (+ 11 on Linux); no discrete test
newly fails. **CTest** (`run_ctest.sh`, standalone Release build,
`results/ctest.log`): `test_cpp`, which contains the continuous-misuse
case `testcpp.cpp:194-225`, passes on base and tip. `test_c` fails on
BOTH at `tester.cpp:3045` (located with a Debug build and an `exit`
breakpoint): the 100 000-draw Monte Carlo pmf check with tolerance 0.001
under macOS `rand()`; pre-existing, already OI-141; Linux CI's CTest job
passes on the tip.

**(iv) Cost at ~60k vertices.** End-to-end through Python
(`results/transform_cost.log`, 60,001 vertices, ~96k edges): base and tip
medians 191-236 ms with a ±10% run-to-run spread (interleaved runs order
both ways), so the difference is below resolution. Isolated in C++
(`probe_rowcheck_cost.cpp`, same shape): the row check takes **0.46 ms
against 59.0 ms for the transform, 0.79%**, under the 5% threshold.

## 0.4 JIT (D-3, D-4, D-5, D-7)

**(i) Local** (`/Users/kmt/phasic/.gate_p0c_derisk` at `b3b78b3d`
(source as tested; later commits add evidence only) vs `.gate_p0c_base`,
both `PHASIC_SOURCE_DIR` unset; `results/gate_compare_local_*.txt`):
**GATE PASS**, 65.2 vs 65.1 min. Base 3399 passed / 85 skipped / 28
xfailed; tip 3426 / 9 failed / 49 / 28. **Exactly 36 outcome changes, all
the newly running tests: 27 skipped -> passed, 9 skipped -> failed**, no
other change. `compare.py --expect-change expect_change_local_observed.tsv`
passes. Note: `compare.py` takes the two directories FIRST (its option
parser consumes every following non-option argument).

**(ii) Linux** (native-tests run 47604587019 on `b3b78b3d`, mode suite,
vs master run 47556603186 on `d13ec650`; shard artifacts merged with
`merge_shards.py`; `results/gate_compare_linux_*.txt`): CTest, the
FFI-vs-pybind bit-identity gates and all five shards succeed; the
Aggregate job fails only on `test_jax_integration.py` (the 9 below).
compare.py: **47 changes = the same 36 tests with the same outcomes as
locally + the 11 OI-127 xfails -> passed** (the D-5 flags compile on
glibc); nothing else. GATE PASS with `expect_change_linux_observed.tsv`.

**The D-7 table (both platforms identical):**

| tests | before -> after | reason | proposed |
|---|---|---|---|
| 11 in `test_gate_trace_ffi_equivalence.py` (trace/pybind/FFI agreement, incl. log, cyclic, formula, discrete) | skipped -> passed | — | nothing |
| 5 in `inference/test_moments_from_graph_vmap.py` | skipped -> passed | — | nothing |
| 3 in `inference/test_svgd_exact_moment_grad_kwarg.py::TestLeaf5Forwarding` | skipped -> passed | — | nothing |
| 1 in `test_weight_mode_probe_and_guards.py` (`test_linear_is_correct_and_unchanged`) | skipped -> passed | — | nothing |
| 7 in `inference/test_jax_integration.py` (`TestJAXJIT`, `TestJAXVmap`, `TestMomentsFromGraphValues` ×2, `TestPMFFromGraph` ×3) | skipped -> passed | — | nothing |
| `test_jax_integration.py::TestMomentsFromGraph::test_moments_from_graph_basic`, `…_higher_order`; `TestPMFAndMomentsFromGraph::test_pmf_and_moments_basic`, `…_discrete` | skipped -> failed | stale test: builds a CONSTANT-rate graph for an API that requires parameterized edges ("needs a parameterized model", `__init__.py:859`) | OI-146 + strict xfail |
| `TestBatchOperations::test_pdf_batch`, `test_dph_pmf_batch`, `test_moments_batch` | skipped -> failed | stale test: calls `Graph.pdf_batch` / `dph_pmf_batch` / `moments_batch`, which no longer exist (AttributeError) | OI-146 + strict xfail |
| `TestMultivariateSampling::test_sample_multivariate`, `…_discrete` | skipped -> failed | stale test: passes rewards positionally; the binding's signature is `(n=1, rewards=[])` (pybind TypeError) | OI-146 + strict xfail |
| 11 OI-127 tests in `test_fd_domain_steps.py` (Linux only) | xfailed -> passed | fixed by D-5 (no `-std=c11`) | markers removed (planned) |

None of the 9 failures touches the JIT path; they were hidden by the skip
guard. Proposed single row **OI-146** "stale tests in
`inference/test_jax_integration.py` (constant graphs to parameterized-only
APIs ×4, removed `*_batch` methods ×3, `sample_multivariate` positional
rewards ×2)"; the strict xfail reasons name it. Batch-2 gate files:
`results/expect_change_local.tsv` (36 rows) and
`results/expect_change_linux.tsv` (47 rows), with the 9 as
`skipped -> xfailed`; checked to FAIL on today's outcomes ("9 listed
changes did not happen"), as they must until the xfails exist.

**(iii) Golden cells and the installed tree.** The installed
`phasic/include/jit/` (15 files) is byte-identical to the checkout's copies
(`results/jit_tree_bytes.log`). The bitwise golden check
`test_fd_domain_steps.py` (`tobytes` equality, `:77`) passes on the tip,
235/235, with the JIT cells (`cpp`, `mfg`; eager, jit, vmap) compiled from
the INSTALLED tree in the compiler's default C dialect: on macOS (clang)
the dialect change leaves these cells bit-identical (§2.4's guess
confirmed for clang).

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

**(v) Editable install** (`run_editable_check.sh`, `probe_editable.py`,
`results/editable_check.log`): a clone of the branch, `pip install -e .`
(no build isolation) into a venv layered on the tip's pixi interpreter.
`phasic.__file__` is the clone's `src/phasic/__init__.py`; the extension
and `include/jit` stay in the venv's site-packages; the extension-anchored
rule resolves to that tree (15 files) and `moments_from_graph` compiles and
returns [1.3333, 3.1111]. §2.4's guess (scikit-build-core "redirect" mode)
confirmed; a `phasic.__file__`-anchored rule would have missed the tree.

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

## Related pre-existing defect (OI-119 extended, not new)

The continuous reward transform has the same dropped-edge / stale-error
behaviour, on base AND tip identically (D-6 does not touch it):
`probe_dropped_edge_continuous.py`, `results/dropped_edge_continuous.log`.
At w = -0.5 `Graph.reward_transform` returns a graph without the a -> d
edge (expectation 1.111, silently wrong) and the next unrelated `add_edge`
raises "non-positive value '-0.300000'"; at w = 0.5 both trees agree
(expectation 2.1667). This is OI-119's class (recorded there for
`pmf_and_moments_from_graph` with rewards); proposal: add the direct
`Graph.reward_transform` reproduction to OI-119. OI-020's text ("a
negative weight on a zero-reward vertex gives the misleading error
'Failed to clone edge'") is not what the base does today (a silently wrong
pmf and a stale error, 0.3 (i)); D-6 closes it on the discrete path.

## 0.8 Batches 1-4 re-evaluated

- **Batch 1 (native fixes, gate tooling): proceed as planned.** Every
  prototype is verified (D-1 0.7, D-2 0.2, D-6 0.3, G5 0.5). Concrete
  inputs for its tests: the dedicated cells (0.3 (ii)) are the refusal
  tests' cases (add the negative-weight-on-zero-reward case of 0.3 (i),
  which must refuse, and `-inf`, which takes the negative-reward branch of
  `rewards_to_int_or_throw`); `p0c_asan_cases_fixture.cpp` becomes the D-2
  cppimport fixture; `probe_cpp_direct_cells.cpp` / the D-2 cases go into
  CTest. The "G5 rebuild test" cannot rerun `install-dev` inside pytest:
  the test checks that the installed `phasiccpp.cpp` is the source plus
  one fingerprint line whose hash matches the installed headers, with
  0.5's rebuild sequence as the recorded manual evidence. Local CTest will
  keep showing `test_c` failing (OI-141); Linux CTest is the authority.
  Batch 1's grid (tip, source variable set to the tip) is expected to
  equal base's (0.3 (ii): 0 changed).
- **Batch 2 (JIT): proceed, with the D-7 table above.** Add OI-146 and the
  9 strict xfails naming it; gate with `expect_change_{local,linux}.tsv`
  (ready). Add one sentence to `pmf_from_cpp`'s docstring: the key
  includes the model file's path, so the same text at a new path
  recompiles (0.4 (iv)). Plan A grid unset on the Batch 2 tip is expected
  to equal Batch 1's (the prototype's unset grid already equals base's).
- **Batch 3 (serialize reader): proceed unchanged.** The known key set is
  exactly §2.7's 16 keys; there are no stored graph-cache entries here to
  migrate.
- **Batch 4: unchanged**, plus the OI-119 addition and the OI-020 text
  correction above in the OPEN-ITEMS update.

## 0.9 For the user before Batch 1

1. **D-7 table** (above): 27 of 36 newly running tests pass; 9 fail for
   stale-test reasons unrelated to the JIT -> one OI row (OI-146) + 9
   strict xfails in Batch 2, as D-7 (a) prescribes. Linux identical, plus
   the 11 OI-127 xfails now passing.
2. **Plan A grid changes: none** (1816 cells).
3. **New refusals of 0.3 (iii): none** (probes, local suite, Linux suite).
   Every refusal change is in the dedicated cells and is a listed D-6
   change.
4. **Producer keys outside §2.7: none.**
5. **Contradictions of §2:** none that change the plan. Two corrections of
   detail: §2.5's "a NEGATIVE weight on a zero-reward vertex also returns
   a clean pmf" — the pmf is WRONG (an edge is silently dropped) and a
   stale error is left behind (0.3 (i)); §2.5's "today's transform accepts"
   fresh joint graphs holds for zero-reward rows only (all-1 rewards were
   already refused). The double free of §2.5 is unreachable from public
   input in everything tried (the tip removes it in code anyway).
6. **Not new, for the record:** the same dropped-edge / stale-error
   behaviour on the CONTINUOUS reward transform, base and tip alike
   (OI-119's class; proposed: extend OI-119, no change in 0c).


# Batches 1-4 (branch `refactor/p0c-core-fixes`)

Every gate below ran with `PHASIC_SOURCE_DIR` unset, against the master
baseline `/Users/kmt/phasic/.gate_p0c_base` (macOS, `d13ec650`) and master's
Linux run 47556603186, with `scripts/gate/compare.py` failing on any outcome
change not in the batch's expected-change file. Gate notes and logs are in
`experiments/core_ssot/p0c_batch{1,2,3,4}/`, `p0c_review7/` and
`p0c_review7_fixes/`.

## Batch 1: native fixes and gate tooling (`6c852cec` .. `a1b9d03a`)

D-1 (one double-product factorial for the pybind and C++ `moments`), D-2
(pointer members in `Vertex` / `Edge` / `ParameterizedEdge`; `_edge` copied;
the aliasing constructor gone), D-6 (finite non-negative integer rewards and
native discrete rows checked before the discrete reward transform; NULL
checks; the dead `vertices` array and its double free gone), G5 (the header
fingerprint in the installed `phasiccpp.cpp`), D-10 (CTest pins of the C++
`discretize` checks) and D-11 (explicit batch axis in six FFI wrappers; their handlers refuse a
result buffer smaller than what they write, and `compute_pmf_and_moments`
any size but the exact one: corrected after review 8 m1, which found the
earlier "exact" here overstated). Tests: 87 new (pytest, CTest, a
cppimport fixture), positive controls on the base. Local gate: no outcome
change, 3399 -> 3486 passed. Linux (run 47650602917): every job green, no
outcome change; CTest 10 of 10. Plan A grid: 1816 cells, 0 changed.
`p0c_batch1/suite_gate_notes.md`.

## Batch 2: the JIT (`b38a9ed2`, `fe601722`)

The JIT source set installed at `phasic/include/jit`; `_jit_source_root`
(the variable if set, else the installed tree); `_jit_key` over wrapper,
model file, source set, flags and compilers, in every library name; unique
link temporaries; sanitised, shortened library names; the 9 stale tests as
strict xfails (OI-146). Local gate: the 36 changes of the D-7 table and no
other, 3399 -> 3523 passed. Linux (run 47661898016): 47 of 47 expected
changes (with OI-127's 11), no other. Plan A grid unset vs Batch 1's: 0 of
1816 changed. `p0c_batch2/suite_gate_notes.md`.

## Implementation review 7 (Batches 1-2) and its fixes (`f89b6163`)

One Opus review (`p0c_review7/REPORT.md`): 0 blockers, 2 majors, 4 minors,
all pre-existing except m1. Fixed (user decision 2026-12-06): M1 (vmap over
rewards alone returned zero rows on the FFI route; review 8 found that the
default route and the exact gradient still read rewards row 0, see below:
the rewards batch joins the batch rule,
result buffers must match exactly; direct 2-D rewards now refused, approved
by the user at merge), M2 (the JIT wrapper written into the private 0700
artifact directory, so a planted `phasiccpp.h` in the temp directory is no
longer compiled), m1 (gradient with a 2-D times summed over rows; `(1,n)`
bit-identical to master), m2 (the key computed once per `pmf_from_cpp`
call). m3 and m4 moved to Batch 4. Re-gate: local 36 of 36 and Linux (run
47718724070) 47 of 47 expected changes, no other; grid 0 of 1816 changed.
Merged into local master with `--no-ff` (`f4341e93`, 2026-12-07).
`p0c_review7_fixes/suite_gate_notes.md`. Known limitation, not fixed: a
source file changed during a compile gives the library the name of the
bytes read before it.

## Batch 3: serialize reader (`340e9e0a`, `900ab207`)

`from_serialized` refuses top-level keys `serialize()` never writes (the 16
of §2.7, 0.6), after the missing-field check; the graph cache wraps the
`ValueError` in its `GraphCacheLoadError` (D-9 (a)). 25 tests; on master 8
fail (nothing raised; a planted cache entry loads silently), 17 pass.
Targeted gate (49 serialize / graph-cache files, `compare.py --subset`): no
outcome change. `p0c_batch3/gate_notes.md`.

## Batch 4: records, the override warning, notebooks, review, final gates

- **Review 7 m3 (`12adc127`):** with `PHASIC_SOURCE_DIR` set, `_jit_key`
  compares the override's source bytes with the installed tree and logs one
  WARNING per directory naming the files that differ. No value or refusal
  changes. 4 tests; on the previous tip's package the warning test fails,
  the three no-warning tests pass
  (`p0c_batch4/positive_control_prev_tip_900ab207.log`).
- **Records:** `OPEN-ITEMS.md`: OI-019, OI-020 (its stale text corrected
  in the closure), OI-033, OI-058, OI-088, OI-118 and OI-127 moved to
  Closed; OI-089 narrowed to `load_cpp_builder` (phases 0d and 12); OI-119
  extended (the direct continuous `reward_transform` reproduction, and the
  exempt was_dph discrete case, review 6 N5); new rows OI-147 (C++ `Graph`
  context-pointer leak), OI-148 (integer-only discrete reward binding; huge
  valid rewards exhaust memory, review 6 N6), OI-149 (remaining factorial
  copies, phase 4), OI-150 (raw FFI wrappers when jax is imported first),
  OI-151 (a source changed during a compile); closed entries for the D-11
  overflow (review 6 m6), review 7 M1/M2/m1 and the D-9 reader; phase 0b's
  closures marked merged (`d13ec650`). Master plan row 0c status. CLAUDE.md:
  the JIT source rule and the serialize key list. This file and
  `experiments/core_ssot/p0c_batch0/` brought over from the de-risk branch.
- **Notebook scan** on the final tree (`scripts/nbscan.py --src
  /Users/kmt/phasic --patterns scripts/nbscan_patterns/core_ssot_p0c.py`):
  identical to the plan-time scan (`p0c_plan/nbscan_p0c.log` vs
  `p0c_batch4/nbscan_p0c_final.log`), so plan §9's cell list stands.
- **Notebooks (D-8 (a)), tip `b0313d46` vs master `d13ec650`:** the 8
  runnable notebooks of plan §9 (C2 reward transforms minus the 4 R
  notebooks, which need an R kernel; C4 `tutorial/state-space`), from a copy
  of the main checkout's working copies (`/Users/kmt/phasic/.gate_p0c_nbsrc`,
  including your uncommitted edits to `state-lumping` and
  `time-inhomogeneous`) with the cppimport `*.so` and `.rendered.*` files
  removed, so each run compiled its modules against the library under test.
  Two `nbsmoke.py` runs: tip with `PHASIC_SOURCE_DIR` unset, base with it
  set to the base worktree (`/Users/kmt/phasic/.gate_p0c_nbsmoke_{tip,base}`).
  - **All 201 executed cells identical** in status, exception type and
    first message line (`p0c_batch4/nbsmoke_compare.py`,
    `nbsmoke_compare_tip_vs_base.txt`; reports `nbsmoke_report_{tip,base}.txt`).
  - Every error is pre-existing and the same on both: graphviz `dot`
    missing (28 cells); the removed `Graph(graph_cache=...)` argument (2,
    `state-space`); GaussPrior without `lower=0.0` under positive_params and
    the `NameError`s after it (`svgd-multi-feature`); `time-inhomogeneous`
    (context attributes, a constant graph passed to `joint_prob_graph`);
    `uranium_decay` (a native row check, a reward-length mismatch). Phase
    0b recorded the same classes.
  - cppimport: the two cells importing `cpp_callback_construction` (a fresh
    compile, then `%%timeit`) ran on both builds; the `cpp_state_spaces`
    cells carry the notebook's own `skip-execution` tag and ran on neither.
  - **No new failure under D-8.**

## Implementation review 8 (review 7 fixes, Batches 3-4) and its fixes

One Opus review of `fe601722..aad5a7f7` and the records
(`p0c_review8/REPORT.md`): 0 blockers, 2 majors, 2 minors, 5 notes; both
majors pre-existing (master identical), both verified by the main session
from source and probe logs. Fixed (user decision 2026-12-07, "fix both
majors"):

- **M1, operand batch sizes.** A batch of 0 next to one above 0 passed the
  handlers' rule (they compared only sizes above 1) and was neither refused
  nor broadcast, so the loop read an empty buffer; the conditioned sampler
  compared nothing. Now every batched operand must be 1 or the batch:
  `_explicit_batch` (`src/phasic/ffi_wrappers.py`) raises a `ValueError`
  naming the wrapper, and `ptd_ffi_check_batch_sizes`
  (`src/cpp/parameterized/graph_builder_ffi.cpp`) refuses in `compute_pmf`,
  `compute_pmf_and_moments` (replacing its loop; its message keeps
  "batch sizes must match: theta=.. times=.. rewards=.."), the multivariate,
  backward and conditioned-sampler handlers. An all-empty call still returns
  empty results (XLA does not run a handler whose results are all empty).
  Probe `p0c_review8_fixes/probe_zero_and_mismatch_batches.py`, one case per
  process: on the base build (`d13ec650`) 9 of 12 direct handler cases exit
  -11 and the sampler returns 3 rows from 2 theta rows; on the tip all 12
  refuse, broadcasts of 1 and the empty batch work
  (`..._base_d13ec650.log`, `..._tip_before.log`, `..._tip_after.log`).
  The pmf, multivariate and backward handlers' older "Batch sizes must
  match" checks now sit behind the new one and no longer fire (left in
  place). The daisy-chain handlers share the old rule: OI-152 (read from
  source, not probed).
- **M2, per-row operands in host callbacks.** Under `jax.vmap` with rewards
  mapped, the default (pybind) forward, the exact moment gradient (FFI and
  pybind routes) and the `cdf_zero` callback (zero inflation) read rewards
  row 0 for every row. While fixing it, the pybind forward was found to read
  **times** row 0 the same way (`probe_forward_vmap_all_axes_tip_before.log`:
  3 of 7 vmap axis combinations silently wrong on the pybind route, 3
  raise; the FFI route right in all 7). The fix covers both, through one
  helper (`_callback_batch` / `_callback_row`, `src/phasic/__init__.py`): a
  batched operand is used row by row, a leading 1 is broadcast, any other
  size is refused. The times half goes beyond the approved wording
  (rewards); it is the same mechanism and is flagged to the user. Callback
  weight mode uses `vmap_method='sequential'` and was already right. After:
  14 of 14 forward cases and 4 of 4 gradient routes equal the per-row
  results (`..._tip_after.log`).
- **m1, m2 (records)** corrected: D-11's handler checks refuse only a
  smaller buffer (exact only in `compute_pmf_and_moments`); OI-151's
  artifact directory is inherited by forked children. N1's stale comment
  in `graph_builder_ffi.cpp` rewritten. N4's `KeyError` nit: OI-153.
- **Tests:** 46 new in `test_ffi_explicit_batch.py` (102 in the file, all
  pass). Positive control on the pre-fix Python (HEAD `48a8a7e9`
  `__init__.py` and `ffi_wrappers.py` in a copy of the installed package):
  22 fail, and the 10 that pass are exactly the cases that were already
  right (FFI forward, theta-only pybind, FFI finite differences)
  (`p0c_review8_fixes/positive_control_prefix_python.log`). The handler
  tests' control is the base probe above (they segfault there).
- **Final gates** (`354283d9`, `p0c_review8_fixes/gate_notes.md`): local
  suite GATE PASS (36 of 36 expected changes, no other; 3399 -> 3612
  passed, 186 new tests); Linux CI run 47786844402 GATE PASS (47 of 47, no
  other; 3271 -> 3495 passed); Plan A grid 0 of 1816 cells changed against
  review 7's.
