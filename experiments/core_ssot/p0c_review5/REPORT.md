# Review 5 of the phase-0c sub-plan (cheap core fixes), v5 at `c685233f`

Reviewer: Opus, adversarial, fifth round, narrow (the round-4 changes
only). Saved verbatim by the main session (the reviewer returns its report
as text).


Verdict: PASS (0 blockers, 0 majors, 2 minors)

The v5 edits resolve round 4's major and its four minors. Each new citation matches source at d13ec650; src/ and api/ are unchanged from there to c685233f (git diff --stat is empty). Three new claims are now measured rather than inferred, with probes below:
- the NaN behaviour on the pybind and 1-D FFI routes;
- the per-process failure modes of the base's ASan cases;
- an ASan+UBSan build that runs clean on ordinary operations.

What remains is two wording and recording gaps. Neither stops a gate from running or passing correctly.

## Round-4 findings

| Round-4 finding | Status | Reason |
|---|---|---|
| M1: the grid's prototype run and the Batch 1 tip, with PHASIC_SOURCE_DIR (the developer override for where the JIT finds its sources) unset, have no JIT sources, so the JIT cells refuse | RESOLVED | The fix appears in five places: the 0.3 (ii) source rule, the worktrees section, the §0 prompt, the §8 Batch 1 and Batch 2 rows, and the Batch 2 rerun with the variable unset. Setting the variable to the worktree does make the JIT compile that worktree's sources. Nothing else reads the variable. Equality in the Batch 2 rerun is achievable. All checked below. |
| m1: route list for the NaN / > INT_MAX refusal | PARTLY | §3 item 5, the listed-changes part of D-6 (the discrete reward-transform refusals) (a), the 0.3 (ii) cells and the Batch 1 tests are all corrected, and the six callers are verified. The opening clause of D-6 (a) still says "FFI rewards", and the listed changes omit +inf and > INT_MAX (new m1). |
| m2: grid driver not carried into Batch 1 | RESOLVED | It is named `scripts/gate/plan_a_grid.py`, with its arguments, and is in Batch 1's carried list. |
| m3: per-case ASan needs one process per case; a behaviour case may trip ASan on the base | RESOLVED | §3 item 3 and 0.2 now run each case in its own process (selected by argv) and count any failure type. A probe confirms each base case fails, each in a different way (see below). |
| m4: tolerance citation | RESOLVED | phasic.c:6816 is `#define PTD_DPH_ROW_SUM_TOL 1e-9`; :6880 is `if (!(sum <= 1.0 + PTD_DPH_ROW_SUM_TOL))`. |

## Checked and found sound

**PHASIC_SOURCE_DIR set to the worktree does make the JIT compile that worktree's sources.**
- `_get_package_dir()` returns the variable when set (src/phasic/__init__.py:614-616).
- Its only caller in src/phasic is `_compile_wrapper_library` (:1174), which builds every source and include path from it (:1197-1205, :1225-1232).
- So pmf_from_cpp's user model compiles against that worktree's headers: m_cpp.cpp includes "user_model.h" through `-I{root}/api/cpp`.

**This does not exercise D-6 on the JIT cells, and the plan does not claim it does.**
- pmf_from_cpp's discrete wrapper calls `g.dph_pmf(jumps[i])` with no rewards (__init__.py, the `compute_dph_pmf` wrapper around :4660-4675).
- m_cpp.cpp has no rewards.
- The JIT-built moments_from_graph cell is continuous only.
- What the JIT cells do compile on the Batch 1 tip is the D-2 header change (the `phasic::Vertex` / `Edge` copy-assignment fix in phasiccpp.h). That is useful coverage.
- The variable's role is only to keep these cells comparable. The plan's wording ("refuse for want of sources and show as spurious changes") is accurate.

**Nothing else reads PHASIC_SOURCE_DIR in a way that affects the grid's other cells.**
- In src/phasic, `__init__.py:614` is the only reader (the grep also finds the docstring at :609 and the error text at :1218).
- In tests/, the only readers are the skip-guard reason strings and `_fd_golden_cells.py:44` (setdefault). The grid imports neither.
- In scripts/, the only hit is an nbscan pattern string.
- g1, g2 and common.py read no environment variable except `SITES` (g1_refusal_grid.py:186), and g2 has no JIT site.
- So base-versus-tip comparisons pick up no artefact from the variable on the non-JIT cells.

**The Batch 2 rerun ("unset, equal to Batch 1's run with the variable set") can pass; it is not spuriously failing.**
- The grid records outcome tags only: `outcome()` returns ok, ok(nan), ok(inf) or `RAISE:<tag>`. `tag()` maps messages to fixed tags, or else to the last 90 characters (common.py:35-54).
- The committed jsonl files contain no path-bearing messages. The only untagged messages are the callback weight_mode error, two ValueErrors and a granularity hint.
- Batch 2's changes do not reach any recorded field:
  - the C dialect;
  - the compiler resolved by absolute path, plus its `--version` in the key;
  - the key in the file name;
  - `discrete` dropping out of `_lib_cache`;
  - the dropped `-I{root}/include`.
- The new missing-files RuntimeError wording appears only when sources are missing. On the Batch 1 run, with the variable set, they are present; on Batch 2 the installed tree supplies them.
- The JIT cells are `build: ok` on both sides, and the D-5 decision (the Linux JIT compile flags) cannot flip an ok/raise tag except through a compile failure, which 0.4 (ii) already checks.

**Route list for rewards_to_int_or_throw is right, and those are its only callers.**
- grep finds exactly six call sites: graph_builder_ffi.cpp:746, :819, :1020, :1071 and graph_builder.cpp:955, :993.
- Both graph_builder.cpp sites are inside `GraphBuilder::compute_pmf_and_moments` (starts at :850; no other definition up to :1000).
- The pybind route is reachable from Python with float rewards: `pmf_and_moments_from_graph(use_ffi=False)` → `_compute_pmf_and_moments_cached` → `builder.compute_pmf_and_moments` (__init__.py:9147/:9171; also the callback path at :8914).
- There is no upstream NaN check: `_check_rewards_len` (:8864-8889) checks shape only.
- Measured (probe_nan_pybind_route.log, p0b-determinism environment): a NaN reward on a native DPH returns exactly the reward-0 pmf and moments on both use_ffi=False and use_ffi=True ([0.2857, 0.2041, 0.1458], moments [3.5, 21.0]).
- So the D-6 (a) statement "today it returns the reward-0 pmf on macOS arm64, measured" now holds for every listed route, not just the multivariate FFI one.
- The :955 branch (2-D rewards) is reachable only by calling the GraphBuilder directly: `_check_rewards_len` rejects 2-D rewards on the Python 1-D model. That is fine for a test.

**"The direct transform takes integers only" is correct.**
- `Graph::dph_reward_transform(std::vector<int>)` and `reward_transform_discrete` (phasiccpp.h:911, :1472, :1483) take ints, as does the pybind binding (phasic_pybind.cpp:2741).
- NaN and > INT_MAX cannot be expressed in a `std::vector<int>`.
- The Python wrappers (__init__.py:3647, :3684) pass straight through to the binding; `Graph.reward_transform` also rejects NaN first (:3631).

**Per-process ASan cases and the "ASan report OR assertion OR abnormal exit" rule: achievable on both sides.**

Measured (build_ubsan_clean.log, sources at d13ec650, `-fsanitize=address,undefined`):

| Case | Result | Exit |
|---|---|---|
| clean: moments, pdf, cdf, continuous reward_transform, edges | no ASan or UBSan report | 0 |
| `prev = v` | heap-use-after-free at phasiccpp.h:1868 | 134 |
| same-graph `e1 = e2; e1.update_weight(7)` | e2's weight stays 3; assertion fails, ASan silent | 3 |

- So the tip's "ASan-clean" is not defeated by background UBSan noise in the core.
- Each class of base failure is observable per process.
- The positive control does have a design dependency: `std::sort` on an already-sorted small vector, or `erase` of the last element, performs no copy-assignment and would pass on the base. That would fail the gate visibly; the gate stays satisfiable once the case uses unsorted input or erases a middle element. The implementer should know this, but it is not a plan defect.

**The §0 prompt exception and the worktrees-section exception agree.** They also agree with 0.3 (ii) and the §8 rows. 0.4 (iv)'s use of the variable is a probe, not a gate, and `_ensure_source_dir`'s in-process setdefault predates this plan and is described in §2.4. Neither contradicts "the one exception".

## Blockers

None.

## Majors

None.

## Minors

**m1. D-6 (a)'s scope clause and its listed changes still lag the m1 fix.**
- Claim (§5 D-6 (a)): "Reject negative rewards (and FFI rewards that are non-finite or above INT_MAX) everywhere". The listed changes then name only NaN as a new refusal on "the GraphBuilder routes (FFI and pybind)".
- Evidence:
  - The refusal applies on pybind `compute_pmf_and_moments` too (graph_builder.cpp:955, :993), as §3 item 5 now says.
  - +inf today runs to memory exhaustion (review 3: 124 s, 1.55 GB, killed).
  - > INT_MAX today is an undefined `static_cast<int>` (graph_builder.cpp:796).
  - Both become raises, and the Batch 1 tests assert them. Under the §0 rule ("any refusal change outside the approved listed changes stops the batch"), an implementer could read them as unlisted.
  - The 0.3 (ii) dedicated cells list "negative / NaN / > INT_MAX" but not +inf. Leaving +inf out is sensible given its cost on the base, but it is not said.
- Change:
  - In D-6 (a), say "GraphBuilder rewards (FFI and pybind)".
  - Add to the listed changes: "+inf and > INT_MAX rewards on those routes raise instead of exhausting memory or casting with undefined behaviour".
  - In 0.3 (ii), note that +inf has no base cell because it exhausts memory there; it is tested on the tip only.

**m2. Where the recorded PHASIC_SOURCE_DIR value comes from is not pinned.**
- Claim (0.3 (ii)): the comparison is refused unless the output directories name "the PHASIC_SOURCE_DIR value each run used". Separately, 0.0 makes `provenance.py` record the variable.
- Evidence:
  - provenance.py runs in the driver's process and only shells out to `pixi run python` for the installed hash (scripts/gate/provenance.py:73-80).
  - If the driver sets the variable only in the child environment of each cell (the natural way to implement "PHASIC_SOURCE_DIR value or none" as an argument), provenance.py records the driver's own (unset) value. The check then compares the wrong field.
  - With the variable set, the JIT compiles the worktree's working copy while Python and the extension come from the install. A source edit made without `install-dev` would split the two. provenance's tree-diff exposes uncommitted edits but not "committed but not reinstalled".
  - §10's "grid rerun tests the wrong install" mitigation was not updated for either point.
- Change:
  - State that the driver writes the exact value it put in the cells' environment into the output directory, and runs provenance.py with that same environment.
  - Add a line to the §10 mitigation: the recorded value is checked, and install-dev is run on the tested tree immediately before the grid.

## Probe files written

All files are in /Users/kmt/phasic/.claude/worktrees/p0c-plan/experiments/core_ssot/p0c_review5/, untracked and not committed:
- `probe_nan_pybind_route.py` and `probe_nan_pybind_route.log`: NaN reward on the pybind and 1-D FFI routes, native DPH. Run with the p0b-determinism interpreter under runcap --mb 3000: 320 MB peak, 4 s.
- `probe_ubsan_clean.cpp`, `build_ubsan_clean.sh` and `build_ubsan_clean.log`: ASan+UBSan build of the worktree's (d13ec650) C/C++ sources, three cases each in its own process. Run under runcap --mb 3000: 306 MB peak, 6 s. The script deletes its objects and binary afterwards.

No library code, plan or notebook was edited, and nothing was written outside the worktree.
