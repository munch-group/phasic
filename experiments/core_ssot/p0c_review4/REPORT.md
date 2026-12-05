# Review 4 of the phase-0c sub-plan (cheap core fixes), v4 at `fd8ac4d3`

Reviewer: Opus, adversarial, fourth round, narrow (the round-3 changes
only). Saved verbatim by the main session (the reviewer returns its report
as text).


Verdict: CHANGES REQUIRED (0 blockers, 1 major, 4 minors)

The v4 edits fix what round 3 reported. The new grid-rerun procedure now writes to the right place and uses the right interpreter. But it tells the prototype run to leave PHASIC_SOURCE_DIR (the developer override that points the JIT compiler at a source checkout) unset, at a point where the prototype has no installed JIT source tree yet. Its JIT cells would therefore all refuse, and the grid would report spurious "changed cells" that have nothing to do with D-6 (the discrete reward-transform refusals). That is the one major.

## Round-3 findings

| Round-3 finding | Status | Reason |
|---|---|---|
| M1: grid rerun cannot run; a pixi-run copy silently tests the main environment | RESOLVED, but a new major follows | 0.3 (ii) now copies the scripts, deletes the copied jsonl files, uses each worktree's interpreter by absolute path, and records phasic.__file__ plus the provenance hash. All of these are feasible and checked below. The same procedure is undermined by the PHASIC_SOURCE_DIR rule (new M1). |
| m1: a NaN reward is silently treated as reward 0 | RESOLVED, wording gap | std::isfinite rejection is in §4.2, D-6 (a), 0.3 (ii) and the Batch 1 tests. NaN is the only case newly refused that passes today. The route list is slightly off (new m1). |
| m2: §4.3 said "four guards, rewritten" | RESOLVED | §4.3 Rule now says five guards, reason strings only. All five guards check `src/cpp/phasiccpp.cpp`, which the mirrored tree contains. |
| m3: `--expect-change` semantics underspecified | RESOLVED | The option turns the xfail class on, cannot be combined with `--allow-change`, and has one file per platform. |
| m4: test ids contain spaces | RESOLVED | Lines are tab-separated, ids use compare.py's classname::name form, and the self-test includes an id with a space. |
| m5: "fails on the base" undefined for the behaviour cases | PARTLY | Each case now has its own assertion and a per-case check. The plan does not say each case runs in its own process (new m3). |
| m6: five calls, Path in both branches, missing compiler, `-I{root}/include` | RESOLVED | Citations verified (see below). |
| m7: testcpp.cpp:194-225 is a continuous-misuse case | RESOLVED | Named in 0.3 (iii). Its tolerance citation is one line off (new m4). |
| m8: golden cells do not prove the files are equal | RESOLVED | Wording weakened; a byte comparison is added in 0.4 (iii). |

## Checked and found sound

- **The scripts' locations are correct.** g1_refusal_grid.py:157 and g2_refusal_joint.py:143 append to HERE. run_g1.sh truncates only its log; run_g2.sh does `rm -f` on its jsonl. g3_summarise.py:5-10 reads both from HERE. m_cpp.cpp is opened from HERE (g1:178) and includes "user_model.h", which resolves through `-I{root}/api/cpp`. Copying the whole directory and deleting the jsonl files makes the copies self-contained. The scripts do `sys.path.insert(0, HERE)` and run as scripts, so the working directory never shadows the phasic package.
- **No state is shared between the base and tip runs:**
  - JIT libraries go to a per-process mkdtemp directory (`__init__.py:623` `_secure_artifact_dir`; used at `:1175`).
  - reward_compute_cache is off by default (`config.py:466`).
  - The graph cache is used only with `cache_key=` (`config.py:282-285`); the grid never passes one.
  - `pmf_from_graph`'s `use_cache` is not read after its signature (grep of `:4000` onward).
  - So nothing under `~/.phasic_cache` couples the two runs (read from source; I did not run anything to confirm it).
- **The absolute interpreter is enough.**
  - Each worktree has its own `.pixi/envs/default/bin/python` (p0a, p0b-determinism and p0c-plan checked).
  - The pyproject has no `[tool.pixi.activation]` section, so bypassing `pixi run` loses no environment variables.
  - Measured: the p0b-determinism interpreter imports its own install with no pixi activation (`probe_jit_root_unset.log`).
  - `cc` and `g++` come from PATH either way.
- **provenance.py runs `pixi run python` with `cwd=--tree`** (provenance.py:73-80). From inside a worktree that resolves to the worktree's own manifest, so its "installed" hash names the right environment.
- **The `--expect-change` citations are correct.** compare.py:37 parses `--allow-change`, and `:85-91` applies it. Test ids are built as classname::name (`:49`). Making the two options mutually exclusive is coherent, provided `--expect-change` also exempts the listed passed→X changes from the "regression" rule, which "listed changes pass" implies.
- **std::isfinite rejection.**
  - graph_builder.cpp:786-800: NaN passes both of today's tests.
  - −inf is already refused, because `v < 0` is true.
  - +inf runs out of memory today (measured in round 3).
  - So NaN is the only input that passes today and is refused after the change.
  - Grep finds no Python path that pads rewards with NaN. `Graph.reward_transform` and moments/expectation already reject NaN in Python (`__init__.py:2686`, `:2747`, `:3631`).
- **Five `_ensure_source_dir` calls confirmed:** `_fd_golden_cells.py:143`, `:147`; `test_fd_domain_steps.py:203`, `:251`, `:444`. There are no others in tests/, src/, scripts/ or experiments/ apart from report text.
- **Path in both branches.** `test_gate_trace_ffi_equivalence.py:59-61` does `_pkg / "src" / ...`. The other four guards do the same (`test_weight_mode_probe_and_guards.py:43-44`; the inference/ trio at `:24`, `:30`, `:40`).
- **Dropping `-I{root}/include` (`__init__.py:1229`) is safe.**
  - The checkout has no top-level `include/` (`ls include`: no such file; `git ls-files include` is empty). The new tree has no `include/jit/include` either. So that path already resolves nowhere for every PHASIC_SOURCE_DIR user.
  - `extra_includes` has no caller in src/phasic.
  - user_model.h lives in api/cpp. Nothing compiled by the JIT or by pmf_from_cpp user models depends on the dropped path.
- **testcpp.cpp:194-225 is a real CTest case:** `CMakeLists.txt:464-467`, test_cpp. It normalises a continuous graph and calls `dph_reward_transform(rewardsi)`. The new whole-graph check (`ptd_dph_validate_row_sums`, phasic.c:6898) should pass on normalised rows.

## Blockers

None.

## Majors

**M1. The grid rerun's tip run, with PHASIC_SOURCE_DIR unset, refuses every JIT cell because the JIT change is not in that tree yet. The same happens to "Plan A grid on tip" in Batch 1.**

- **Claim (0.3 (ii)):** "the prototype run has it unset; list every changed cell." §8's Batch 1 row also requires "Plan A grid on tip".
- **Evidence, read from source:**
  - Batch 0 prototypes D-6 in 0.3 but the JIT source tree (§4.3) only in 0.4, on the same derisk worktree.
  - Batch 1's tip (refactor/p0c-core-fixes) gets the JIT tree only in Batch 2.
  - Until then the JIT resolves its sources through today's `_get_package_dir()` (`__init__.py:606-617`), which is `site-packages/../..` for a copy install.
- **Evidence, measured** (`experiments/core_ssot/p0c_review4/probe_jit_root_unset.log`, p0b-determinism environment, runcap --mb 3000):
  - `_get_package_dir()` = `.../.pixi/envs/default/lib/python3.13`
  - `src/cpp/phasiccpp.cpp exists: False`
  - `_compile_wrapper_library` raises "RuntimeError JIT compilation requires the phasic C/C++ source tree on disk".
- **Which cells:** the committed g1 jsonl has `build: ok` on master for (cont, cpp, pmf_from_cpp), (dph, cpp, pmf_from_cpp) and (cont, linear, moments_from_graph). These three cells would turn into build refusals on the tip.
- **Why it matters:** the D-6 change is in phasic.c, which the JIT compiles from source. A tip run that cannot reach the sources does not test D-6 on these cells at all. The diff would then contain environment artefacts that 0.9 would report to the user as "Plan A grid changes".
- **Change:** in 0.3 (ii) and in the Batch 1 grid row, set PHASIC_SOURCE_DIR to the tested worktree (the derisk worktree, then the p0c-core-fixes worktree) for any tip whose JIT tree (§4.3) is not yet in. Record this as the same kind of exception as the base run. Leave it unset only for a tip that contains Batch 2 / 0.4. Alternatively, order 0.4 before 0.3 (ii) and move the Batch 1 grid row to Batch 2. In both cases, check the PHASIC_SOURCE_DIR value as part of the provenance check.

## Minors

**m1. The route list for the NaN and INT_MAX refusal is wrong in two directions.**
- §3 item 5 and D-6 (a) say "on the FFI routes". But `rewards_to_int_or_throw` is also called on the pybind GraphBuilder route (`graph_builder.cpp:955` multivariate and `:993` 1-D, inside `compute_pmf_and_moments`, `:850`). So a NaN reward on `pmf_and_moments_from_graph(use_ffi=False, rewards=...)` for a discrete graph also becomes a refusal.
  - Whether a Python-level NaN check sits in front of that leaf is a guess: grep found none in ffi_wrappers.py.
- Conversely, 0.3 (ii) lists "negative / NaN / > INT_MAX reward through the direct transform (pybind and C++ API)". The direct transform takes `std::vector<int>`, and pybind refuses floats with a TypeError (§2.5). NaN and > INT_MAX cannot be expressed on that route.
- **Change:** say "the GraphBuilder routes (1-D and multivariate FFI handlers, graph_builder_ffi.cpp:746/:819/:1020/:1071, and pybind compute_pmf_and_moments, graph_builder.cpp:955/:993)". Put the NaN and > INT_MAX cells on those routes only; keep only negative rewards and invalid rows on the direct transform.

**m2. The committed grid driver is not carried into Batch 1.**
- 0.3 (ii) says "a committed driver", but on the derisk branch, which is never merged.
- Batch 1 carries "the 0.0 gate-tool changes ... and scripts/asan/build_cpp_api_asan.sh", not the driver. Yet §8 requires "Plan A grid on tip" in Batch 1.
- **Change:** name the driver's path (for example scripts/gate/plan_a_grid.sh) and add it to Batch 1's carried list.

**m3. The per-case ASan check needs one process per case.**
- ASan aborts at the first report by default. If the memory cases (`prev = v`, `erase`, `sort`) and the behaviour cases share one binary or one run, the base's first ASan abort stops the later cases. "Every case FAILS on the base, checked per case" then cannot be observed for them.
- Also, on the base, `Vertex::operator=` does `graph = Graph(o.graph.rf_graph)` (phasiccpp.h:2008-2012). That runs `Graph::operator=` (`:1837`) on the left graph's handle, which decrements and may release its C graph. So a cross-graph "behaviour" case could just as well end in an ASan report. That is a guess, not measured.
- **Change:** state that each case runs as its own process (case selected by argv). Count a base failure as "ASan report OR assertion failure OR abnormal exit", not by the class fixed in advance.

**m4. Citation.**
- 0.3 (iii) cites `PTD_DPH_ROW_SUM_TOL` at phasic.c:6879. The define is at `:6816`, and the row-sum test is at `:6880` (`if (!(sum <= 1.0 + PTD_DPH_ROW_SUM_TOL))`).
- **Change:** cite `:6816` / `:6880`.

## Probe files written

- `/Users/kmt/phasic/.claude/worktrees/p0c-plan/experiments/core_ssot/p0c_review4/probe_jit_root_unset.py`
- `/Users/kmt/phasic/.claude/worktrees/p0c-plan/experiments/core_ssot/p0c_review4/probe_jit_root_unset.log`
  - The first attempt with the p0c-plan environment failed: phasic is not installed in that environment. The log holds the rerun with the p0b-determinism environment, run under runcap --mb 3000: 281 MB peak, 7 s.

Both files are untracked and not committed. Nothing was written outside the worktree, and no library code, plan or notebook was edited.
