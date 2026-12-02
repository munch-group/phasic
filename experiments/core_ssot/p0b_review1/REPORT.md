# Phase 0b plan, review 1 (Opus, adversarial) of v1 at `13725c8d`

Saved by the plan author from the reviewer's hand-back text (the reviewer's
own write was refused by the harness). Probes in this directory:
`probe_parallel_edges.py/.log`, `probe_callback_dups.py/.log` (runcap 6000 MB,
~320 MB peak each).

**Verdict: CHANGES REQUIRED.** 1 blocker, 5 majors, 10 minors.

**Verified, no finding:** the four sites and the sentinel/merge mechanics of
§2.1; tape LENGTH is order-independent (one command per live parent entry,
per self-loop entry, per surviving child; the sorted merge keeps maximum
multiplicity per key); sentinels never dereferenced; no other address-
dependent order (parameterized builders, SCC machinery, phasic_hash.c; grep of
src/c, src/cpp, api/cpp finds no other relational pointer compare or qsort);
FFI handlers live in the same extension as phasic.c (CMakeLists.txt:278-311)
and C symbols are exported (nm), so a ctypes call counter works; the JIT
compile of phasic.c is C11 (`__init__.py:1250`), so designated initializers
are valid (load_cpp_builder compiles as C++14, `phasic_pybind.cpp:5197`, but
that route is dead under D19); compare.py flags and workflow dispatch inputs
(mode, nodeids, reps) exist.

## BLOCKER

**B1. Non-adjacent parallel edges give silently wrong results today, and the
plan's new tie-break changes them by tens of percent.** A cyclic graph with
A->B listed twice, non-adjacent, passes `ptd_validate_graph` (only adjacent
duplicates caught, phasic.c:4789-4792): `expectation()` 1.673 vs exact 2.657
(-37%); 2.0-edge first gives 1.936; with dyn_ordering 2.563 / 2.367
(probe_parallel_edges.log). An ordinary `Graph(callback)` returning a target
twice keeps both edges and gives the same 1.673 (probe_callback_dups.log).
Mechanism (phasic.c:7449-7491, :7504-7508): P->A twice in A's parent list;
the first pass skips every P->A entry, so the second edge's mass is lost and
renormalised away; the second pass reads P's rebuilt list at a stale
arr_c_index. Result depends on which parallel edge is first, exactly what
§4.2 changes. `old_edges_buffer` (vertices_length + 2, :7444) can overflow.
Reward transform probably same (unverified). Why it matters: a large,
unlisted numeric change the plan does not foresee; census rule (ii) would
"attribute" it; the planned parallel-edge gate case would lock in wrong
numbers; D-5's framing hides wrong answers today. Fix: tell the user, add
D-9: (a) high-severity OI, keep tie-break, exclude parallel-edge graphs from
attribution ("wrong before and after"), gate asserts determinism only; (b)
reject non-adjacent duplicates in validate after checking tests/notebooks;
(c) sum parallel edges at fill time in the four functions (correct, numeric
change needing approval). Re-evaluate D-5; check the parameterized builders.

## MAJOR

- **M1. Census rule (ii) has no magnitude bound.** A fix bug (e.g. prob from
  edges[j] instead of edges[orig]) would be attributed. Add (iii): direct
  read-out |Δ| <= max(base spread over K, c·ulp, c stated e.g. 64); amplified
  outputs <= 2x the base's own spread under the harness; larger =
  unattributed. Define done-criterion 3's tolerance the same way.
- **M2. Accuracy criterion fails by chance** (~1/(K+1) per comparison, ~70%
  over ~20 comparisons) and no failure action. Use an absolute bound or a
  distribution comparison; failure goes to the user. 50-digit mpmath at ~400
  vertices is slow: cap ~150 or use python-flint/arb.
- **M3. Self-test vacuous; no Linux positive control.** Free-list reuse gives
  new permutations with a no-op perturb. Compare against a no-op perturb on a
  fixed allocation sequence without frees; add a Linux positive control
  dispatch (harness+gate-only commit on the derisk branch before the
  prototype, or an expect-failure env mode).
- **M4. JIT routes outside the census, source mixing.** pmf_from_cpp and
  moments_from_graph compile phasic.c from PHASIC_SOURCE_DIR
  (`__init__.py:606-617`, `:1194-1265`; `_fd_golden_cells.py:44` sets it to
  the test file's worktree); the call counter is blind there and a
  base-vs-prototype run from one worktree compiles the same source on both
  sides. Add both routes; set PHASIC_SOURCE_DIR per side; attribute by rule
  (i) only.
- **M5. Performance plan below master plan §4.** Add coalescent ~200k and
  two-locus as large as the cap allows; FFI rewarded forward at >= 20k (or
  justify); record peak RSS and tape length; expected RSS and --mb per run;
  if the cached-key fallback is still >5%, stop and add a user decision.

## MINOR

- m1. Discrete reward transform output is not index-ordered (aux vertices,
  back-edge; phasic.c:6903-6948): restrict the index-order check to the
  continuous transform.
- m2. Tape length not checkable in the committed gate (no accessor;
  `Graph.pointer()` is the C++ object, phasic_pybind.cpp:882): census only;
  name the parameterized save route (ptd_save_parameterized_reward_compute_graph,
  phasic_pybind.cpp:1130-1140).
- m3. SIZE_MAX sentinel index is not loud (wraps to element [-1]); drop the
  claim or use an unmapped offset.
- m4. "Exact commit" CI rule vs Batch 3 doc commits: add a final dispatch or
  an approved docs-only exemption.
- m5. Harness must use its own random.Random; gate sample sites go into
  scripts/gate/reward_sample_sites.txt.
- m6. D-5 option (d): delete the dead memcpy+qsort in validate (no behaviour
  change; removes an inconsistent comparator; O(E log E) per FFI transform).
- m7. Settle OI-128/OI-132 attribution with the call counter; note OI-132 was
  classified "phase 0b class" in core-ssot-p0a-findings.md:285.
- m8. Citations: :7431/:7801/:8197 -> :7432/:7802/:8198; :6630 -> :6631;
  discrete entry api/cpp/phasiccpp.h:1472-1485; FD golden route
  experiments/fd_domain_steps/batch1/capture_golden.py and its "captured on
  ff049679" provenance; OI-128 also covers test_gate_discretize_cpp.py.
- m9. Notebook lists: B1 misses later cells using the transformed graph;
  method_of_moments / probability_matching not scanned; nbsmoke --src vs scan
  copy must match.
- m10. Derisk worktree path/env unspecified; command for running the gate
  file against the base env missing; census needs an explicit waiver list.
