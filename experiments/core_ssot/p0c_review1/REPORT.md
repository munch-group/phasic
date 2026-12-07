# Review 1 of the phase-0c sub-plan (cheap core fixes), v1 draft at `b513683a`

Reviewer: Opus, adversarial. Saved verbatim by the main session (the reviewer
could not write files). Every probe ran under `runcap --mb 3000`.

**Verdict: CHANGES REQUIRED (1 blocker, 6 majors, 15 minors).**

## Probes (in this directory)

- `probe_vertex_assign.cpp`, `build_vertex_assign.sh` and logs `*_orig.log`,
  `*_A.log`, `*_B.log`: a standalone ASan build (not the extension). It
  compiled a copy of `api/`, `src/c` and `src/cpp/phasiccpp.{cpp,h}`; the copy
  has since been deleted. For the A and B logs, `phasiccpp.h:2010` was
  patched to `graph = o.graph;`; the `_orig` log uses the unpatched header.
- `probe_wholegraph_rows.py` with `_joint.log`, `_discretize.log` and
  `_negreward.log`: discrete row-rule failures on joint and discretize graphs,
  today's transform behaviour, and a negative reward.
- `probe_dlopen_same_path.py` and `.log`: what happens when a library is
  rebuilt at the same path inside one process.
- `probe_factorial_exact.py` and `.log`: which factorials are exact as a
  sequential double product.

## B1 (blocker). OI-118 (`Vertex` copy-assignment segfault): root cause mis-stated; the recommended fix silently overwrites a user's graph

- **What the plan says.** §2.3, §4.2 and D-2 say `Graph::operator=` "copies
  from [the temporary] correctly", that the temporary's destructor then
  leaves `o` dangling, and that `graph = o.graph;` "matches
  Edge/ParameterizedEdge", "the correct public copy assignment".
- **The member is a reference.** `Vertex::graph` is `Graph &graph;`
  (`phasiccpp.h:2053`); Edge's is a reference too (`:2069`), inherited by
  ParameterizedEdge. Assigning through it calls `Graph::operator=` on the
  user's Graph object; it never rebinds the member.
- **The real crash (measured, ASan, `_orig.log`).** The temporary shares g's
  `rf_graph` struct. `operator=` frees it at `:1862` and reads it at `:1868`:
  heap-use-after-free. The temporary's destructor would free it again. It is
  g's own struct that is freed, not o's.
- **Plan's fix, same graph (`_A.log`).** `prev = v` becomes `g = g`, a no-op.
  The idiom works; ASan clean.
- **Plan's fix, two graphs (`_B.log`).** `a = b` (a from g1, b from g2) turns
  g1 into a handle on g2's graph (before: g1 has 2 vertices at c_graph
  ...180; after: 3 vertices at ...2c0). If g1 held the only reference to its
  old graph, that graph is destroyed (`:1849-1860`), and every Vertex or Edge
  the user still holds from it points into freed memory, with no error.
- **Edge already does this** (`:2125-2131`, `:2195-2202`) for edges of
  different graphs.
- **Reachable without writing it:** standard containers use copy assignment
  (erase, insert, swap, sort) (the standard library's contract, not
  measured).
- **The gates would not catch it:** the plan tests only `prev = v` within
  one graph.
- **Change.** Rewrite §2.3. Recast D-2: (a) make the Vertex and Edge members
  `Graph *` so assignment rebinds and never assigns a Graph (recommended;
  fixes Edge too); (b) keep `graph = o.graph` with the cross-graph
  consequence listed; (c) assign only the vertex and raise when the graphs
  differ. Delete the private aliasing constructor under every option. Tests
  for cross-graph assignment of Vertex, Edge, ParameterizedEdge and a
  `vector<Vertex>::erase` case, in the cppimport fixture and the CTest.
  Remove the "correct copy assignment" wording or open a row for Edge.

## M1. Validating every row (D-6 (a)) refuses graphs that work today; the was_dph exemption is not mentioned

- Every other whole-graph discrete row check skips was_dph graphs
  (discretize(), joint_prob_graph): `_validate_native_dph`
  (`phasic_pybind.cpp:336-346`), `graph_builder.cpp:941-944`,
  `graph_builder_ffi.cpp:736`, `:812`. Rationale: bug4-discrete-rowsum-plan.md
  §2.3 ("may hold un-normalised rows the elimination does not depend on").
- Measured on fresh `joint_prob_graph(discrete=True)` (`_joint.log`): failing
  non-absorbing rows n=2: 3 of 9 (max sum 3); n=3: 12 of 24 (6); n=4: 48 of
  78 (10). Today `reward_transform_discrete` with all-zero rewards succeeds on
  all three, so D-6 (a) makes them new refusals. After `update_weights` every
  row is valid; a `discretize()` result has no invalid rows
  (`_discretize.log`).
- The starting vertex: `ptd_dph_validate_row_sums` (`phasic.c:6898`) already
  checks it; valid in every probe. Include it now.
- On the FFI per-theta routes native graphs are already validated whole
  before the transform, so D-6 adds refusals only for direct pybind / C++ API
  calls on native graphs, and for was_dph graphs.
- **Change.** State the exemption in §2.5; add option (d): every row on
  native graphs only; if (a) stays, list fresh discrete joint graphs among
  the new refusals; name a fresh-joint case in Batch 0.3 (iii) and Batch 1.

## M2. A negative integer reward segfaults `reward_transform_discrete`

- Measured (`_negreward.log`): rewards [0, -1, 0] through public
  `Graph.reward_transform_discrete` exit -11.
- Read from source: the first loop skips rewards <= REWARD_EPSILON (`:6913`);
  `calloc` gets a huge count at `:7021`, returns NULL, `:7026` dereferences
  it. Only the FFI path guards (`rewards_to_int_or_throw`,
  `graph_builder.cpp:786-800`). Also: the inner transform's result is used
  without a NULL check (`:6957` → `:6969`); no `calloc` result is checked.
- **Change.** §4.2: reject negative rewards at the top with an error naming
  the vertex; NULL checks; a test; list the refusal next to D-6.

## M3. The cache-key design leaves `moments_from_graph`'s JIT route stale

- It does not use `_lib_cache`; it compiles on every call to
  `lib_name = "moments_" + sha256(wrapper)` (`__init__.py:8259`); the wrapper
  text does not change with the sources, so a changed tree reuses the path.
- Measured (macOS, `probe_dlopen_same_path.log`): loading a library rebuilt at
  the same path in one process returns the old code (glibc documented to
  behave the same; not measured).
- **Change.** Every caller's library file name embeds the full key
  (`_compile_wrapper_library` computes it); a changed-tree test for
  `moments_from_graph` too.

## M4. The "unexplained" local-vs-CI difference (§2.4) is the 0b gate rule; the skip-to-run flip will not happen as designed

- The 0b plan required `PHASIC_SOURCE_DIR` set to the matching worktree for
  every gate run (core-ssot-p0b-determinism-plan.md:658; 0b findings :31).
  Nothing else sets it; `provenance.py` records no environment.
- The four skip guards call `_get_package_dir()` and check the repo layout
  (test_jax_integration.py:30-45, test_gate_trace_ffi_equivalence.py:58-62,
  test_moments_from_graph_vmap.py:24-31,
  test_weight_mode_probe_and_guards.py:43-52). If the function keeps its
  default nothing flips; if removed or renamed, all four fail at collection.
- `_fd_golden_cells._ensure_source_dir` setdefaults the variable, so the
  golden cells and OI-127 tests always compile from the checkout.
- **Change.** Replace the paragraph; rewrite the four guards in Batch 2; run
  0c gates without the variable (or with and without), same setting as the
  base; `provenance.py` records it; decide `_ensure_source_dir`; the "unset"
  test deletes the variable explicitly.

## M5. The master plan's check against Plan A's Batch 0 refusal grid is dropped

- Master §4: 0c "checks against Plan A's Batch 0 grid" (scripts g1/g2/g3,
  fd-domain-steps-findings.md §3).
- `model_refuses()` cannot change: `build_info` returns refuses=True for
  every discrete model (`_fd_steps.py:119-131`); `model_refuses` is
  `refuses or has_rewards` (`:134-138`). The MESSAGE can change on discrete
  rewarded cells.
- **Change.** "No change; rerun Plan A's grid on base and tip; list every
  changed cell under D-6". Callers: `graph_builder.cpp:955`, `:993`;
  `graph_builder_ffi.cpp:746`, `:819`, `:1020`, `:1071`; pybind
  `phasic_pybind.cpp:2741`; `phasic::Graph::dph_reward_transform` and `_p`
  (`phasiccpp.h:1472-1492`).

## M6. The source rule anchored on `phasic.__file__` is likely wrong for editable installs

- Not measured: `pyproject.toml` sets no editable options, so
  scikit-build-core's default redirect mode loads Python from `src/phasic`
  while CMake-installed files stay in `site-packages/phasic`.
- CMake installs the extension into the same `phasic/` as the include trees
  (`CMakeLists.txt:359`, `:365-386`), in every mode (wheel, conda
  `meta.yaml:64`, editable).
- The missing-files error (`__init__.py:1207-1219`) still says `pip install -e .`.
- **Change.** Anchor on `Path(phasic.phasic_pybind.__file__).parent /
  "include" / "jit"`; keep Batch 0.4 (v); rewrite the message; note the
  cppimport modules share the editable limitation (phase 3).

## Minors

- **m1.** Every n! up to 22 is exact as a sequential double product, and
  `(double)` of the exact `long` equals it to 20 (probe): C++ API
  bit-identical through k = 20, not 18. On Windows `long` is 32-bit
  (`phasic::Graph::moments` wrong from k = 13 there). Remaining copies:
  `__init__.py:8210`, `ptd_dph_factorial` (`phasic.c:11685`), `d_factorial`
  and `GraphBuilder::factorial` (`graph_builder.cpp:636`, `:804`),
  `math.factorial`. Name them for phase 4.
- **m2.** The `event_rate_coefficient` pin exists
  (`test_event_rate_coefficient.py:77-91`); the CTest discretize pins are
  missing.
- **m3.** The second JIT caller (`:4538`) is in `pmf_from_graph_parameterized`,
  which raises at `:4422`: dead code.
- **m4.** 33 tests flip skip→run (10 in test_jax_integration keep their own
  skip); the OI-127 strict xfail covers 11 Linux tests, not 7; the 9 local
  failures are 4 ValueErrors, 3 AttributeErrors (`pdf_batch`,
  `dph_pmf_batch`, `moments_batch`), 2 pybind TypeErrors; several do not
  touch the JIT.
- **m5.** `phasic.h` is LF, `phasiccpp.cpp` mixed; `#line 1 "phasiccpp.cpp"`
  changes `__FILE__`, printed by DIE_ERROR (`phasic.h:1558`, `:1575`). Put the
  fingerprint on the last line; concatenate byte-exactly (`cmake -E cat`; 962
  semicolons would be mangled by CMake list handling).
- **m6.** No build-dir in pyproject, so each pip install configures fresh;
  regeneration is not a risk for install-dev. Keep the 0.5 check.
- **m7.** Include the starting vertex; absorbing vertices pass (empty row).
- **m8.** D-5: (b) `_POSIX_C_SOURCE 199309L` probably hides `strdup`, maybe
  fsync/fileno/mmap (guess). GCC: ISO dialects default `-ffp-contract=off`,
  GNU dialects `fast` (docs, not measured; no Linux baseline so R6 is not at
  stake; record). CMake builds gnu++17. Offer (c) `-D_GNU_SOURCE` on the JIT
  C command only.
- **m9.** R7 wants the compiler PATH in the key; hash the defined source list,
  not a directory walk; `discrete` need not be in the key; user-included
  files remain uncovered, say so.
- **m10.** `serialize_scc_synth` dicts are read by `deserialize_scc_synth`
  (`distributed_scc.py:140-175`), not `from_serialized`; `_apply_weight_callback`
  feeds GraphBuilder's JSON parser; compute_repository uses neither. Scope the
  SLURM reader explicitly; say whether nested `weight_formula_tape` keys are
  checked.
- **m11.** The second check (`:7007`) reports a transformed-graph vertex
  index; map back or say so.
- **m12.** Graph copies hold private copies of the context pointers
  (`phasiccpp.h:255-266`, `:1867-1878`): a context created lazily on one copy
  leaks unless that copy is the last reference. A leak; add a row.
- **m13.** `provenance.py` should record `PHASIC_SOURCE_DIR` and the compiler
  path.
- **m14.** `PHASIC_B3_VALIDATORS` is also set on libphasic and libphasiccpp
  (`CMakeLists.txt:45-46`, `:71-72`).
- **m15.** The JIT source set is ~0.95 MB uncompressed; the wheel-size risk is
  negligible.

## Confirmed as stated

- OI-020: the success-path leak entry is stale (`phasic.c:6988` frees
  `vertices` since 2020); 800bd220 added a second free at `:7010` on a later
  error path: a double free.
- OI-019 reproduces.
- G5: cppimport's checksum covers dependencies + extra sources + the module
  file; `PHASIC_B3_VALIDATORS` is the only layout option in the installed
  headers.
- JIT sources need the repo layout; the §4.3 list is complete.
- Serialize: 16 keys (15 outside formula mode); `from_serialized` requires 8
  and ignores the rest; no key was ever removed from `serialize()`.
- Secure directory and in-process cache as described.
