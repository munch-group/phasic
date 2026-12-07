# Review 2 of the phase-0c sub-plan (cheap core fixes), v2 at `e10b11c6`

Reviewer: Opus, adversarial, second round. Saved by the main session (the
reviewer returns its report as text). Every probe ran under
`runcap --mb 3000`. Probes in this directory:
`probe_mv_ffi_invalid_row.py` + `.log` (does the multivariate FFI route accept
an invalid native discrete row?), `probe_ref_vs_ptr_layout.cpp` + `.log`
(reference vs pointer member layout; binary deleted),
`probe_cppimport_trailer.log` (checksum trailers of the cached docs modules,
read only), `probe_cppimport_copy_stale.py` + `.log` (how cppimport validates
a module copied elsewhere, as nbsmoke does). Nothing was written to the main
checkout; no library code, notebook or plan was edited.

**Verdict: CHANGES REQUIRED (0 blockers, 3 majors, 10 minors).** The pointer
member design (the copy-assignment fix) holds up: layout unchanged, nothing
depends on reference semantics. The problems are in what v2 claims about
refusals, which tests change, and what the gate can check.

## Round-1 findings

| Round-1 finding | Status | Reason |
|---|---|---|
| B1 Vertex assignment mis-diagnosed / cross-graph overwrite | RESOLVED | Pointer member sound; side issues m1, m2 |
| M1 whole-graph validation refuses fresh joint graphs | RESOLVED, new gap | "FFI routes already validate" is false for the multivariate FFI route (new M1) |
| M2 negative reward segfault | RESOLVED | int-overflow cousin remains (m4) |
| M3 stale same-path JIT library | RESOLVED | wording contradiction (m5) |
| M4 local/CI difference; guards would not flip | PARTLY | fifth guard missed, "flip only if rewritten" wrong (M3); exact-match gate uncheckable (M2) |
| M5 Plan A grid check dropped | PARTLY | rerun not runnable as stated (m6); grid never reaches the changed routes (M1) |
| M6 editable installs | RESOLVED | anchored on `phasic_pybind`, imported package-relatively (`__init__.py:333-340`); mode still a guess, tested in 0.4 (v) |
| m1-m3 | RESOLVED | |
| m4 test counts | PARTLY | 36 tests, not 33 (M3) |
| m5 fingerprint placement | RESOLVED, one detail | no final newline (m7) |
| m6-m8 | RESOLVED | C++ standard change is new m3 |
| m9 cache key | RESOLVED, one detail | compiler hashed by path but run by name (m5) |
| m10-m15 | RESOLVED | |

## Checked and found sound

- **Pointer member.** Layout unchanged (measured, macOS arm64 clang,
  `probe_ref_vs_ptr_layout.log`): Vertex 16 bytes, graph member at offset 8;
  Edge 32; ParameterizedEdge 40; the reference slot holds the address, so a
  docs module compiled before G5 rebuilds is layout-compatible. Member uses
  confined to `phasiccpp.h` (Vertex constructors `:1948-1961`,
  `Vertex::operator=` `:2008-2013`, `Edge::init_factory` `e.graph = graph;`
  `:2079`, `to()`/`to_p()` `:2085-2091`, `:2160-2166`) and `phasiccpp.cpp`'s
  Vertex methods (~`:1900`, `:1935`, `:1972`). Members private; friends Graph,
  Vertex, ParameterizedEdge. Construction sites `phasiccpp.cpp:83, 101, 189,
  193, 271, 281, 288, 292`, `phasiccpp.h:2215`, pybind `init_factory`
  (`phasic_pybind.cpp:4163, 4622, 4704`). Lifetime identical; no
  `std::vector<Vertex>` assignment in the library. Aliasing constructor used
  only at `:2010`.
- **G5.** cppimport recomputes the md5 over the trailer's dependency list on
  every import unless `release_mode` (set nowhere); `phasiccpp.cpp` is an extra
  source of both docs modules and both fixtures. Same environment only (m8). No
  other layout conditional.
- **Serialize.** Every `from_serialized` caller in `src/` passes `serialize()`
  output or the graph cache's decoded copy; test dicts are `serialize()` output
  or JSON round trips (`test_graph_cache.py:95-155`,
  `test_serialize_is_aux.py:60-70`). The loud `GraphCacheLoadError` satisfies
  "cannot silently accept a newer entry".
- **Transform callers.** `rewards` is `std::vector<int>` on pybind and C++ API;
  FFI rounds through `rewards_to_int_or_throw` (`graph_builder.cpp:786-800`).
  `REWARD_EPSILON` 1e-6 (`phasic.c:6189`) against an int means "<= 0".

## Majors

### M1. The new discrete check adds an unlisted refusal on an FFI route; Plan A's grid cannot see it

- v2 §2.5 / D-6 (a): "On the FFI per-theta routes native graphs are already
  validated whole before the transform".
- Read from source: `ComputePmfMultivariateFfiImpl` calls
  `g.reward_transform_discrete(...)` at `graph_builder_ffi.cpp:1020` (batched)
  and `:1071` without `ptd_dph_validate_row_sums`; the 1-D handlers have it at
  `:736`, `:812`. Public: `phasic.ffi_wrappers.compute_pmf_multivariate_ffi`
  (`ffi_wrappers.py:781`, exported `:1536`).
- Measured (`probe_mv_ffi_invalid_row.log`): native DPH, vertex B row sum 1.5,
  reward 0: the multivariate FFI route returns a pmf `[0.3, 0.21, 0.147]`; the
  1-D `pmf_and_moments_from_graph(use_ffi=True)` refuses ("outgoing rate <= 1.
  Is '1.5'").
- Under D-6 (a) the multivariate route would start refusing, unlisted, and
  nothing detects it: Plan A's grid builds 2-D cells through the Python
  multivariate wrapper (validated 1-D calls) and never calls the direct
  transform on an invalid row; 0.3 (iii) counts only suite models.
- The check also newly refuses a CONTINUOUS graph passed to
  `reward_transform_discrete` / `dph_reward_transform` whose rows exceed 1
  (fires on any was_dph-false graph); unlisted.
- **Change.** Correct §2.5; list the new refusal on
  `compute_pmf_multivariate_ffi` (and the continuous misuse) or add the
  validation there explicitly; 0.3 probe and Batch 1 test for both; state the
  grid does not reach these routes (add cells or limit the claim).

### M2. The gate tool cannot check §8's exact-match rule

- `scripts/gate/compare.py:52-53`, `:88-104`: outcomes passed / failed / error
  / skipped, xfail counted as skipped; fails only on passed→not passed,
  disappeared, new ids not passing. Skip→fail prints under "other outcome
  changes" and PASSES; skip→strict-xfail is invisible. Same for the CI compare.
- **Change.** Extend the tool on the derisk branch first: (i) compare skip and
  xfail reasons, or (ii) an `--expect-change NODEID:from->to` list from the
  table, any unlisted change (incl. skip→fail, skip→xfail) fails. Make "exactly
  equal" a PASS condition.

### M3. A fifth source guard is missed; the alias flips all five without a rewrite

- `tests/pytest/inference/test_svgd_exact_moment_grad_kwarg.py:40-45` uses
  `phasic._get_package_dir()` and checks `src/cpp/phasiccpp.cpp`, gating
  `TestLeaf5Forwarding` (`:217`). Linux CI 47546173613: 3 skipped ("model JIT
  compilation requires the C/C++ sources on disk"); local 0b gate (variable
  set): 10 passed. So 36 tests change (Linux skips 16 + 11 + 5 + 1 + 3).
- The alias of `_get_package_dir()` to the new rule plus the mirrored layout
  (`include/jit/src/cpp/phasiccpp.cpp` etc.) makes every guard's existing check
  pass without a rewrite.
- **Change.** §2.4: five modules, 36 tests; the alias alone flips them; add the
  fifth module to 0.4 (i) and Batch 2.

## Minors

- **m1.** `Edge::operator=` / `ParameterizedEdge::operator=` never copy `_edge`
  (`phasiccpp.h:2125-2131`, `:2195-2202`): after `e1 = e2`, `e1.weight()`
  reports e2's weight but `e1.update_weight()` writes e1's OLD C edge. State
  `_edge` is now copied, list as a behaviour fix, test `update_weight` after
  assignment.
- **m2.** "Constructors take the address" is ambiguous; constructors are public
  and bound (`phasic_pybind.cpp:4163`, `:4622`, `:4704`). Parameters stay
  `Graph &`, the member stores `&graph`.
- **m3.** C++14 → gnu++17 for the JIT is not needed for OI-127 and can refuse
  user code compiled in the same translation unit (`register`, `auto_ptr`,
  `random_shuffle`, `bind1st`, dynamic exception specs), against R7's "no new
  refusal" (a guess about real user code). Keep gnu++14 or list it.
- **m4.** `rewards_to_int_or_throw` (`graph_builder.cpp:796`) `static_cast<int>`
  of a value above INT_MAX is UB (x86 typically INT_MIN, arm64 saturates; a
  guess about platforms). Reject above INT_MAX; add to the listed refusals and
  the test.
- **m5.** `pmf_from_cpp` looks up `_lib_cache` BEFORE `_compile_wrapper_library`
  (`__init__.py:4684-4693`), whose signature (`:1168`) has no user-file
  argument. One `_jit_key(wrapper_code, user_file, sources, flags)` helper used
  by both; invoke the compiler by the hashed absolute path.
- **m6.** Plan A's grid: `pmf_from_cpp` / `moments_from_graph` cells need
  `PHASIC_SOURCE_DIR` (fd-domain-steps-findings.md §9), so base-unset vs tip
  shows them all changed for an unrelated reason. `run_g1.sh` / `run_g2.sh` call
  `/Users/kmt/phasic/.git/claude-scratch/runcap.py` and overwrite committed
  `.jsonl` / `.log` in place. Run the base with the variable set to the base
  worktree (a recorded exception), tip unset, outputs to
  `/Users/kmt/phasic/.gate_p0c_grid_{base,tip}` via `scripts/gate/runcap.py`.
- **m7.** `src/cpp/phasiccpp.cpp` has no final newline (measured with `od`); a
  byte-exact append gives `#endif// phasic-api-fingerprint...`. Emit a newline
  first when missing; include it in 0.5 (iii).
- **m8.** cppimport validity is over the ABSOLUTE dependency paths in the `.so`
  trailer (`checksum.py:13-31`, `:65-81`). The cached
  `docs/pages/tutorial/cpp_state_spaces*.so` lists the MAIN environment's
  `phasiccpp.cpp` (`probe_cppimport_trailer.log`); nbsmoke copies siblings incl.
  the `.so` (`scripts/nbsmoke.py:87-89`), so a tip smoke run checks the MAIN
  environment's files and may load a base-built module
  (`probe_cppimport_copy_stale.log`). Delete `*.so` / `.rendered.*` from the
  copy or set `cppimport.settings["force_rebuild"]`; record in §2.1 that G5
  holds per environment.
- **m9.** "ASan clean" has no mechanism (no sanitizer option in CMakeLists or
  `native-tests.yml`); without ASan a use-after-free often does not crash.
  Name it (a committed standalone ASan build script like review 1's), run in
  0.2 and Batch 1, with a base-must-fail check.
- **m10.** The factorial helper's "shared header" is unnamed; a new file must
  be added to the install, the JIT list, the key list and the G5 hash list.
  Name it; `phasiccpp.h` or `phasic.h` avoids three list edits.

## Other notes

- The OI-127 count of 11 strict xfails is right (the 12th xfailed test in
  `test_fd_domain_steps.py` is OI-132, `LINUX_LASTBIT_XFAIL`).
- `test_fd_domain_steps.py` calls `C._ensure_source_dir()` inside tests
  (`:203`, `:251`, `:444`); removing the function must remove these calls.
- The JIT include closure is complete for the listed tree.
- Compile time of newly running tests is not a concern (locally
  `test_moments_from_graph_vmap.py` 7.3 s, `test_fd_domain_steps.py` 122 s).
