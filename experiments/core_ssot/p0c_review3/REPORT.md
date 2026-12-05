# Review 3 of the phase-0c sub-plan (cheap core fixes), v3 at `76668d0e`

Reviewer: Opus, adversarial, third round. Saved verbatim by the main
session (the reviewer returns its report as text); headings shifted one
level up.


**Verdict: CHANGES REQUIRED. 0 blockers, 1 major, 8 minors.** Every round-2 finding was taken up, and most are fully fixed. v3's main additions hold up against the source:
- The multivariate FFI check is placed correctly.
- The JIT's C++ sources and headers compile as C++14 today.
- The ASan script can be built on macOS without OpenMP or MPFR.
- Sharing one library between the two `discrete` variants is safe.

The one major is the Plan A grid rerun, the per-cell record of which models refuse and with what message: it cannot run as described, and the obvious workaround silently tests the wrong environment.

Probes are in `/Users/kmt/phasic/.claude/worktrees/p0c-plan/experiments/core_ssot/p0c_review3/` (untracked, not committed):
- `probe_nan_reward_ffi.py` with its `.log`, run under `runcap --mb 3000`.
- `tu_user_model.cpp`, a syntax-only compile.

Nothing was written outside the worktree; no library code, notebook or plan was edited.

## Round-2 findings

| Round-2 finding | Status | Reason |
|---|---|---|
| M1: multivariate FFI handler skips the native row check; unlisted refusal | RESOLVED | Check added in §4.2; refusals listed in D-6 (a); dedicated cells in 0.3 (ii) and Batch 1. Placement checked below. |
| M2: `compare.py` cannot enforce the exact-match rule | RESOLVED in design, details open | The xfail class can be read from the junit; the gaps are minors m3 and m4. |
| M3: fifth source guard; 36 tests | RESOLVED | One leftover inconsistency (m2). |
| m1: `Edge::_edge` not copied on assignment | RESOLVED | §2.3, §4.2, D-2, tests. |
| m2: constructor parameters stay `Graph &` | RESOLVED | §4.2. |
| m3: JIT C++ dialect | RESOLVED | Stays `-std=c++14`, and today's sources compile that way (checked below). |
| m4: rewards above INT_MAX | PARTLY | A NaN reward is not covered and is silently treated as 0 today, measured (m1). |
| m5: one key helper, absolute compiler paths | RESOLVED | Small open points under m6. |
| m6: grid rerun runnability | NOT RESOLVED | Escalated to M1 with new evidence. |
| m7: `phasiccpp.cpp` has no final newline | RESOLVED | §4.1, 0.5 (iii). |
| m8: cppimport validity is per environment | RESOLVED | §2.1, 0.2, Batch 4. |
| m9: no ASan mechanism | PARTLY | Script named and feasible, but "fails on the base" is only defined for the memory-error cases (m5). |
| m10: factorial helper's header unnamed | RESOLVED | `phasiccpp.h`, already included by the pybind file (checked below). |

## Checked and found sound

**Multivariate FFI check placement (item 1).** Read from `src/cpp/parameterized/graph_builder_ffi.cpp`:
- The graph is built at :1000 (batched) and :1059 (unbatched), before the feature loops at ~:1009 and ~:1062.
- Batched: the check sits inside the per-element try, so it is caught, recorded by `BatchError` and returned as `InvalidArgument` (:1046-1053). The 1-D batched handler does the same (:780-790).
- Unbatched: the check sits inside the outer try, which returns `ffi::Error::Internal(e.what())` (:1093-1096). The 1-D unbatched handler also returns `Internal(e.what())` (:853-855).
- So the user sees the same error class and message. The only extra on the multivariate path is a `PTD_LOG_ERROR` line (:1094).
- `is_disc = discrete || builder->is_discrete()` (:896) has the same meaning as in the 1-D handlers (:619), with the `!was_dph` exemption mirrored.
- Under D-6 (a) the C transform's own check would already fire on this route. The handler-level check therefore only fixes the point and message, which is the stated aim.

**Every caller of the discrete transform (item 1).**
- In C, `ptd_graph_dph_reward_transform` has no caller except the C++ wrappers `phasiccpp.h:1472`, `:1483` and `:911`.
- Those wrappers are called from:
  - `graph_builder.cpp:955` and `:993`, validated first at `:941-944`;
  - `graph_builder_ffi.cpp:746`, `:819`, `:1020` and `:1071`;
  - the pybind binding at `phasic_pybind.cpp:2741`;
  - Python `Graph.reward_transform` and `reward_transform_discrete` (`__init__.py:3647`, `:3684`).
- No other Python module calls `.reward_transform(` (grep of `src/phasic`: svgd, mcmc, bffg, probability_matching and method_of_moments have none).
- `GraphBuilder::compute_pmf_multivariate` and the pybind 2-D path use the CONTINUOUS transform even for discrete graphs (`graph_builder.cpp:1159`, `:1355`). That is an existing inconsistency, outside 0c's scope; it does mean those routes are not reached by D-6.
- D-6 (a)'s list of routes is complete, apart from m1.

**INT_MAX check (item 1).** `rewards_to_int_or_throw` is called only at the six sites above.
- A value above INT_MAX cannot pass today. On arm64 it saturates to INT_MAX, which means building ~2^31 auxiliary vertices; on x86 it becomes negative, which hits the existing negative-reward segfault (x86 behaviour is a guess).
- Measured stand-in: an infinite reward on a valid native DPH did not complete; the process was killed (-9) after 124 s at 1.55 GB RSS (`probe_nan_reward_ffi.log`).
- So rejecting values above INT_MAX changes no case that passes today.

**C++14 (item 3).**
- `clang++ -std=c++14 -fsyntax-only -Wc++17-extensions` on `src/cpp/phasiccpp.cpp`, `api/cpp/scc_graph.cpp`, and a translation unit including `phasiccpp.h` plus `user_model.h` compiles with no errors.
- The only C++17 use is `[[maybe_unused]]` on two members (`phasiccpp.h:2346`, `:2402`), which is a warning only.
- A grep finds no `if constexpr`, `std::optional`/`variant`/`string_view`, structured bindings, inline variables or nested namespaces.
- `static inline double phasic_factorial(int)` is valid C++11.
- GCC on Linux is not measured: the JIT has never got past the C step there. 0.4 (ii) covers it.
- Dropping `-std=c11`: CMake sets no `C_STANDARD` (only `CMAKE_CXX_STANDARD 17`, `CMakeLists.txt:4`); the pixi environment has no compilers of its own, so `cc` is `/usr/bin/cc`. Clang's contraction default does not depend on the dialect (a guess); the macOS golden cells check it bitwise.

**ASan script (item 4).** Feasible on macOS with clang ASan.
- `scc_compose.c` guards all OpenMP behind `PHASIC_HAVE_OPENMP` (:59, :511, :538), and MPFR code is off without `HAVE_MPFR`.
- Review 1's `build_vertex_assign.sh` built this way ("BUILD OK").

**One library for both `discrete` variants (item 5).**
- Today both variants already share one `lib_name` and so one path. The cache key differs only by a suffix (`__init__.py:4681-4693`).
- The wrapper defines both `compute_pmf` and `compute_dph_pmf`, and the variant is chosen after loading (:4696).
- So one cache entry for one library is safe.
- No test monkeypatches `cc`, `g++`, `_run_cc`, `_compile_wrapper_library`, `_lib_cache` or `shutil.which` for the JIT (grep of `tests/`, `src/phasic`, `scripts/`).

**Factorial helper header (item 7).**
- `phasic_pybind.cpp:15` includes `phasiccpp.h`.
- No existing `phasic_factorial` symbol anywhere in `src`, `api`, `tests` or `docs`.
- A `static inline` function in a header is fine in cppimport modules and the JIT.

**Base-only `PHASIC_SOURCE_DIR` (item 6).** Comparable in principle: the base compiles its own sources with today's flags, the tip compiles its installed tree with the new flags, and that difference is exactly what is being measured. Runnability is another matter (M1).

**junit evidence (item 2).** Read from `_pytest/junitxml.py` and `skipping.py` (pytest 9.1.1), and from `.gate_p0b_*`:
- xfail is written as `<skipped type="pytest.xfail" message=reason>` (108 such in the gate directories); a skip is `type="pytest.skip"` (210).
- A strict XPASS is written as a plain `<failure message="[XPASS(strict)] reason">`, so it is already counted as failed.
- A non-strict XPASS is written as passed, the same as a pass. With the xfail class it shows up as xfail→passed, which the expected-change list catches.
- All five source guards are per-test `skipif` marks, so the 36 tests appear in the junit as skipped on the base. They count as outcome changes, not as new or disappeared tests.
- The Linux comparison runs locally on downloaded, merged shard directories, which carry `DONE` and `status.tsv` (`.gate_p0b_linux_b3/merged`). So `--expect-change` is usable there.

## Major

**M1. The Plan A grid rerun cannot run as 0.3 (ii) describes; the obvious workaround silently uses the main environment.**
- Claim (0.3 (ii), §3 item 5): run g1/g2/g3 through `scripts/gate/runcap.py` with outputs in `/Users/kmt/phasic/.gate_p0c_grid_{base,tip}`, never over the committed files.
- Evidence, read from source: the scripts hard-code their own directory for data.
  - `g1_refusal_grid.py:157` appends to `os.path.join(HERE, "g1_refusal_grid.jsonl")` in mode `"a"`.
  - `g2_refusal_joint.py:143` does the same for its jsonl.
  - `g3_summarise.py:5-10` reads both from `HERE`.
  - `run_g1.sh` truncates only the `.log`, never the jsonl, so an in-place rerun APPENDS to the committed 77-row file and g3 then summarises old and new rows together. `run_g2.sh` does `rm -f` its jsonl first.
  - Redirecting runcap's output therefore moves only the logs.
- The workaround fails silently. Copying `batch0/` into `/Users/kmt/phasic/.gate_p0c_grid_*` and running `run_g*.sh` there calls `pixi run python`.
  - pixi looks for a manifest in the current directory and its parents. That is a guess from pixi's documented behaviour, not measured.
  - The nearest manifest is `/Users/kmt/phasic/pyproject.toml` (`[tool.pixi.workspace]` at :119), i.e. the MAIN checkout's environment, not `p0c-base`'s or the derisk worktree's.
  - Base and tip would then measure the same library and show "no change".
- Change: in 0.3 (ii), copy `experiments/fd_domain_steps/batch0/` into each output directory and run the copied `g1`/`g2`/`g3` there.
  - Call each worktree's interpreter by absolute path (`<worktree>/.pixi/envs/default/bin/python`), or use `pixi run --manifest-path <worktree>/pyproject.toml`, under `scripts/gate/runcap.py`.
  - Record `phasic.__file__` and the provenance hash in each output directory, so the comparison shows which install was tested.

## Minors

**m1. Non-finite rewards: NaN is silently treated as 0 today, and the INT_MAX check as worded may or may not catch it.**
- `rewards_to_int_or_throw` (`graph_builder.cpp:786-800`) lets NaN through: `v < 0.0` is false and `abs(NaN - NaN) > 1e-9` is false, then `static_cast<int>(NaN)` is undefined behaviour.
- Measured on macOS arm64 (`probe_nan_reward_ffi.log`): `compute_pmf_multivariate_ffi` with a NaN reward on a valid native DPH returns exactly the pmf of reward 0 (`[0.2857…, 0.2041…, 0.1458…]`).
- If the new check is written `v > INT_MAX`, NaN keeps slipping through. If it is written `!(v <= INT_MAX)`, NaN becomes an UNLISTED refusal and stops the batch.
- Change: reject any non-finite value explicitly, list "NaN reward now raises (returns the reward-0 pmf today on arm64, undefined behaviour elsewhere)" under D-6 (a), and add it to the 0.3 (ii) cells and the Batch 1 tests.

**m2. §4.3 still contradicts the rest of the plan about the guards.**
- §4.3 Rule says the alias keeps "the four test guards" working, and that the guards "are also rewritten to check the JIT tree's files".
- §2.4, D-7, §4.3 Tests and Batch 2 say five guards, passing through the alias, with only the reason strings updated.
- Change: make §4.3 Rule say five guards and reason strings only, or else list the rewrite in Batch 2.

**m3. `--expect-change` semantics are underspecified.**
- The list catches skip→xfail only if the xfail class is on, and the class is opt-in. Change: say `--expect-change` turns the xfail class on, or refuses to run without it.
- Precedence with the existing `--allow-change` (`compare.py:37`, `:85-91`) is undefined. Change: define it, or make the two mutually exclusive.
- The "listed change that does not happen fails" rule needs per-platform lists. The 11 OI-127 xfail→passed changes happen only on Linux, and the local base already runs some of the 36 tests differently. Change: use separate local and Linux files, or a platform column.

**m4. The `--expect-change` line format breaks on real test ids.**
- `compare.py` identifies tests as junit `classname::name` (e.g. `tests.pytest.test_fd_domain_steps::test_…[…]`), not pytest node ids.
- 66 ids in the Linux merged junit contain spaces (e.g. `test_ci_methods[kde-MAP and 95% KDE HPD]`), so whitespace-separated `NODEID FROM TO` lines cannot be parsed naively.
- Change: use tab-separated lines (or split from the right), state that the id is compare.py's `classname::name` form, and add an id with a space to the self-test.

**m5. "Fails on the base" is undefined for the behaviour cases of the ASan script.**
- ASan catches same-graph `prev = v` and `std::vector<Vertex>` `erase`/`sort` on the base: a user-declared `Vertex::operator=` suppresses the implicit move, so the containers use the faulty copy (read from source).
- Cross-graph `Vertex`/`Edge` assignment and `update_weight` after `e1 = e2` are wrong behaviour, not memory errors; ASan stays silent on the base.
- Change: §3 item 3 and 0.2 should require each case to carry its own assertion and the script to report per case, with "base must fail" checked PER CASE.

**m6. Smaller JIT details.**
- `_ensure_source_dir` is also called inside `_fd_golden_cells.build` itself (`tests/pytest/_fd_golden_cells.py:143` and `:147`), not only from `test_fd_domain_steps.py` `:203`, `:251`, `:444`. Change: list all five calls in §4.3 and Batch 2.
- `_jit_source_root()` must return a `pathlib.Path` in both branches, because `test_gate_trace_ffi_equivalence.py:59-60` does `_pkg / "src"`. Change: state it.
- `shutil.which()` returning None, or a failing `--version`, needs a clear error rather than a `TypeError`. Change: state it.
- The JIT's `-I{root}/include` (`__init__.py:1230`) points nowhere under the new root; it is harmless but should be dropped or noted.

**m7. 0.3 (iii) misses the one existing suite case in the "continuous misuse" class.**
- `tests/cpp/testcpp.cpp:194-225` normalises a CONTINUOUS graph and then calls `dph_reward_transform`, ignoring the result. Under D-6 (a) the whole-graph check now runs on it.
- It should pass: normalised rows sum to 1 within `PTD_DPH_ROW_SUM_TOL` (`phasic.c:6879`). A rounding excess would turn the CTest case into a throw.
- Change: name this case in 0.3 (iii) (CTest, the D-6 class "continuous graph passed to the discrete transform").

**m8. One overclaim in §4.3 Tests.**
- The plan says the golden cells' bitwise check "proves the installed set equals the checkout's". Bit-equal outputs on a few cells show the compiled behaviour is unchanged on those cells; they do not prove the files are equal.
- Change: weaken the wording, or add a byte comparison of the installed JIT tree with the checkout to 0.4 (iii).

## Other notes (no change needed)
- Under D-6 (a) the whole-graph check may name a DIFFERENT vertex than today when an invalid zero-reward vertex has a lower index than an invalid rewarded one. 0.3 (ii) already promises to list message changes.
- `test_discrete_row_sum.py`'s `reward_transform_discrete` readout keeps "index 1" (read from source).
- The OI-127-marked Linux tests are tolerance or emulation checks, not cross-platform bitwise ones. The golden bitwise test skips off its capture platform (`test_fd_domain_steps.py:65-66`), so contraction under GCC's GNU dialect cannot break them through a golden comparison.
