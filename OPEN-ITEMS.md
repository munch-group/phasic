# phasic — open items register

**The one place that tracks what is still open.** Plans, findings and
review files remain the records of design and evidence, but their status
lines are not maintained; this file is. Built 2026-11-25 by reading every
markdown file in the repository root, CLAUDE.md, the xfail markers in
[tests/pytest/](tests/pytest/), and the assistant's memory notes, then re-checking a
sample of items against current master (`a857b112`).

## How to use and maintain it

- One row per item. IDs never change and are never reused.
- **Check** column: **V** = reproduced or confirmed against current
  master on 2026-11-25; **S** = taken from the source record, not
  re-checked (may have been fixed since without the record saying so).
- New defects, follow-ups and notebook edits go here first. A plan may
  describe them in detail but links here for status.
- When an item closes, move its row to "Closed" with the commit hash.
- The August atlas (14 files, `plans-and-findings/exact-fd-atlas-*.md` and `plans-and-findings/plan-feasibility-*.md`, moved from `atlas/` 2026-11-26) was reviewed 2026-11-26. Its seven
  atlas files fed the exact-gradient master plan, and its six feasibility
  studies became Batches A-H and Deferred 1-4. They are history; their
  still-open findings are rows OI-079, OI-085, OI-086, OI-087 (and OI-029,
  OI-031, OI-034, OI-065, already listed).
- [PROJECT-OVERVIEW.md](PROJECT-OVERVIEW.md) stays the narrative and the label decoder; its
  "open items" list (section 1c) is superseded by this file.


---

## Priorities toward goal 1: a stable refactored core engine with the full API in C++ and Python

Set 2026-11-26 at your request. **Plan A Batch 0 (census, step sizes, master baseline) DONE 2026-11-27** on branch `fix/fd-domain-steps`: [plans-and-findings/fd-domain-steps-findings.md](plans-and-findings/fd-domain-steps-findings.md); step size decided 2026-11-27: s = 3e-5 for every family (findings §4.3); all Batch 0 amendments approved and folded into the plan (v2.10). **Batch 1 (helper, builders, crash fallback) DONE 2026-11-27** (findings §10: Opus review signed off, gate passed); **Batch 2 (Graph.svgd and epoch_model declare domains, containment checks, D-NZ docs) DONE 2026-11-27** (findings §11: gate passed after one justified test edit, Opus review signed off); OI-124 fixed by amendment A-124 (plan §12, approved 2026-11-27). **Plan A MERGED into master 2026-11-27 (`fb4ba8b4`, pushed): OI-043 and OI-124 closed. Next: refactor phase 0, starting with the Tier 1 sub-plan.** **Plans written and SIGNED OFF 2026-11-26** (Plan A v2.9 after thirteen
adversarial reviews, the refactor master plan v2.16 after twenty; each phase
still gets its own reviewed sub-plan; decision D19 made: `load_cpp_builder` disabled from phase 0d until phase 12): [plans-and-findings/fd-domain-steps-plan.md](plans-and-findings/fd-domain-steps-plan.md) (Plan A,
done first) and [plans-and-findings/core-engine-ssot-plan.md](plans-and-findings/core-engine-ssot-plan.md) (the
refactor master plan; its phase 0 is Tiers 1-3 below). Scope decided
(OI-009): C/C++ single source for all core computations including the
joint-probability family and a C++ index codec; inference layer stays
Python. Goal 1 is the July refactor plan
([plans-and-findings/stage3-refactor-plan.md](plans-and-findings/stage3-refactor-plan.md)): C++ is a product, each
capability gets one source of truth in the C++ facade, Python delegates
("complete-then-promote": reach parity, bind and gate, delegate and delete).
Done so far: safety-net gates, dead-code removal, part of splitting the
`Graph` class, `discretize()` moved to C++, C++ method-name parity ports
(July), and three of the plan's behaviour fixes (Q5, Q6, Q7.1).

Three rules decided the sorting:

1. **The refactor is checked by bit-identity gates** (old path == new path,
   bit for bit). Anything that makes results non-reproducible must be fixed
   first, or the gates cannot tell refactor drift from existing noise. For
   the same reason, work that deliberately changes numbers (a new forward
   kernel, exact PDF gradients) comes after the refactor, not before.
2. **A port copies behaviour.** Where the right behaviour of a core function
   is still undecided, decide it before that function becomes the C++
   source of truth; otherwise the refactor freezes the wrong contract in two
   languages.
3. **The inference layer (SVGD, MCMC, priors, plots) sits above the core
   engine** and is not part of the C++ API. Its defects can wait, unless you
   need a result from it now.

### Tier 0: decide before anything else

- **OI-009 (new): scope of "full API in C++", and a refresh of the July plan.**
  The plan is four months old: line numbers are stale, and it predates the
  exact-gradient C code, the C++ `discretize`, bug 4's capped discrete step
  and the new graph cache. It also contradicts your goal in places: it keeps
  `StateIndexer` / `IndexCodec` Python-only, deletes the C++ `profile` port,
  and has two opposite answers on which weight-formula compiler wins (its §3a
  and §3b disagree). Decide which parts must exist in C++:
  - graph building with a state indexer;
  - `joint_prob_graph` and the epoch builders;
  - `serialize`;
  - weight formulas;
  - `profile`;
  - the parameterized JAX path.

  Then re-baseline the plan's inventory and sequence against current master.
  OI-077 (C++ StateIndexer, C++ `joint_prob_graph`, theta layout) belongs
  here.
- OI-007 becomes "continue", under the scope set in OI-009.
- OI-001 (approving the found-defects fixes) is answered by this sorting
  if you accept it: the defects in Tiers 2-3 now, the rest later.

### Tier 1: safety net (before the refactor; mostly small)

| ID | Why first |
|---|---|
| OI-060, OI-061, OI-062, OI-067, OI-113 | **DONE** (phase 0a, merged `c5065991` 2026-12-01): CI runs the broad suite, gate tooling versioned, plot tests fixed, test seeding on, links fixed. See Closed. |
| OI-111 | Stale local branches archived and deleted (D-3); the five kept worktrees and the stale GitHub branches are yours to decide (row OI-111). |

### Tier 2: reproducibility (before the refactor)

| ID | Why first |
|---|---|
| OI-023 | **DONE** (phase 0b, fix `badaab3b`, branch `refactor/p0b-determinism`; merged `d13ec650` 2026-12-05): constant-rate elimination and the reward transform order by vertex index, not address; one bit pattern under heap perturbation (gate `tests/pytest/test_gate_r14_determinism.py`). See Closed. |
| OI-022, OI-015 | **DONE** (phase 0b, same fix): the reward transform and the 1-D-reward fit are bit-reproducible (OI-015: 4 runs, 4 fits on base; 1 on the fix). See Closed. |

First check whether the existing gates already see this noise; the fix is
then likely a fixed summation order, as in `8e79ac68`.

### Tier 3: core contracts to settle, and cheap core fixes (before promoting the code they touch)

| ID | What to decide or fix |
|---|---|
| OI-021 | One rule for discrete graphs across all read-outs. Includes `Graph.moments(power)` on a discrete graph silently returning the continuous moment. |
| OI-031 | What `defect()` means for mass that starts on an absorbing vertex. The plan lists this as its own decision. |
| OI-026 | Whether derived graphs (`laplace_transform`, `reward_transform`) stay parameterized; one rule. |
| OI-033 | **DONE** (phase 0c Batch 1, `64acf6a8`; merged into master `f4341e93` 2026-12-07): the C++ checks were already in place (`fcd70289`); CTest now pins them through the C++ API. See Closed. |
| OI-019, OI-020 | **DONE** (phase 0c Batch 1, `6c852cec`; merged into master `f4341e93` 2026-12-07): the discrete reward transform validates every native row and refuses invalid rewards before it runs. See Closed. |
| OI-046 | `_expected_scc_filenames` one-line fix (optional here; otherwise at the SCC step). |
| OI-088 | **DONE** (phase 0c Batch 1, `6c852cec`; merged into master `f4341e93` 2026-12-07): one double-product factorial; matches the closed form to k = 25 on the test models. See Closed. |
| OI-089 | `load_cpp_builder` only (narrowed by phase 0c): predictable `/tmp` library path (planting risk), cache key ignores the phasic version (stale-library memory corruption), fails to compile and link. Disabled with a clear `NotImplementedError` in phase 0d (user decision D19); rebuilt with the compile fix, its source rule, key and secure directory and the plain-bytes hand-off in phase 12; tests for it then. The `pmf_from_cpp` parts are DONE (phase 0c Batch 2, `b38a9ed2`; merged into master `f4341e93` 2026-12-07): the complete JIT source set installed at `phasic/include/jit`, one source rule with `PHASIC_SOURCE_DIR` as override, a key over every input in each library name, the private artifact directory (also for the wrapper source since the review 7 fixes); tested in `tests/pytest/test_jit_source_rule.py`. |
| OI-116 | `load_cpp_builder` normalizes every returned graph (wrong distribution; DPH collapse). Remove the call (or make it explicit) before the phase-1 baseline freezes it. Scheduled: refactor plan phase 12 (the route is disabled from phase 0d until then, D19). |
| OI-117 | The exact moments gradient (`exact_moment_grad=True`, the default) disagrees with closed forms near a rate pole, with nothing logged at the default level: on a cycle a<->b with absorption rate t1 = 5e-8 it gives -1.333e16 against the closed form -8e14; on a single-exit chain at t1 = 1e-13 it gives -1e16 against -1e26. Mechanism not investigated (a conditioning gate, MPFR switch or tape precision are candidates). Matters for fits whose rates approach zero. | S (measured by Plan A review 10, `experiments/fd_domain_steps/review10/p4_cycle_pole.log`, `p2_edge_rule.log`; not re-run) | Plan A review 10 |
| OI-118 | **DONE** (phase 0c Batch 1, `6c852cec`; merged into master `f4341e93` 2026-12-07): `Vertex` / `Edge` assignment no longer frees or rebinds the user's graph. See Closed. |
| OI-116 | `load_cpp_builder` normalizes every graph it returns: the generated wrapper calls `g->normalize()` after the user's `build_model` ([src/cpp/phasic_pybind.cpp](src/cpp/phasic_pybind.cpp#L5182)), which divides each vertex's out-edges by its total rate. So the returned continuous graph has unit exit rates and its documented `pdf` / `moments` describe a different distribution; on a discrete graph it collapses the chain (the same class as F-001, fixed earlier in `pmf_from_cpp`). Scheduled: refactor plan phase 12 (route disabled until then, D19). | V (read from source 2026-11-26) | refactor plan review 4 |
| OI-089 | `load_cpp_builder` (the pybind route for user C++ models) writes and loads its compiled library at a predictable `/tmp/ptd_builder_<hash>.so`, keyed only on the user's source text ([src/cpp/phasic_pybind.cpp](src/cpp/phasic_pybind.cpp#L5164)). Two consequences: (1) a peer on a shared machine can plant a `.so` there; the Python JIT route was hardened against exactly this in July (`_secure_artifact_dir`), this one was not; (2) after any phasic change to the graph's memory layout, a stale library is loaded and memory is silently corrupted; even a fresh compile can mismatch, because it compiles the live source tree without the extension's layout defines (e.g. `PHASIC_B3_VALIDATORS`). Fix: hand the graph over as plain bytes so no struct crosses compiled copies (refactor plan phase 12; the route is disabled from phase 0d, D19); the complete JIT source set is installed since phase 0c (Batch 2), which this route does not use yet. It also compiles only `phasiccpp.cpp` + `phasic.c`, without the SCC sources the Python route says are needed to link, so it is broken today: measured by refactor review 12, it does not even compile (`phasic_log.h` not found, then missing symbols; it builds only when the C files are compiled as C), `experiments/core_ssot/review12/p_today_compile.log`. No tests exist for it (`pmf_from_cpp` is tested since phase 0c). | S (read from source) | refactor plan review 2 |

### Tier 4: do inside the refactor, at the step that touches the code

Fold these into the refreshed plan (OI-009) as part of the matching step:

- **add_epoch promotion:** OI-025.
- **elimination-cache layer:** OI-079 (delete or harden the old-format
  loader), OI-087 (cache invariants as code, not caller discipline).
- **refactor inventory (OI-009):** OI-086 (bffg duplication).
- **serialize reconciliation:**
  - OI-053: the synthetic marker is lost on serialize;
  - OI-054: `from_serialized` does not restore the current theta;
  - OI-083: the hierarchical cache rebuilds a constant graph as parameterized;
  - OI-079: legacy cache-format hardening.
- **weight-formula compiler:** OI-048, OI-051.
- **pybind thinning:** OI-030 (the dangling `scc_decomposition`) and OI-034 (the abort when an OpenMP thread spawn fails).
- **FFI core consolidation:** OI-028 (failures swallowed as NaN).
- **trace engine unification:** OI-044.
- **SCC ordering:**
  - OI-045: the topological-order divergence;
  - OI-046: if not done in Tier 3;
  - OI-035: the spurious out-of-memory;
  - OI-049: stitching small graphs.
- **sampler unification:** OI-047.
- **dead-code removal:** OI-050 (delete the per-SCC external-pointer scheme).
- **each port's gate:** the coverage gaps of OI-065, one gate per promoted capability.
- **generated-C++ channel, kept for now by the plan's decision:** OI-029 (OI-058 closed by phase 0c).

### Tier 5: after the refactor, or independent of it

- **Work that changes numbers by design** (rule 1):
  - OI-002: scale-free forward and gradients;
  - OI-005: exact PDF gradient;
  - OI-040: the limit it would close (OI-043 was closed by Plan A, `fb4ba8b4`);
  - OI-004: earlier-epoch gradient.

  The scale-free plan's FD-step half (Plan A) is Python-side and could run
  in parallel if the mixed-scale crash blocks your analyses.
- **Gradient programme:** OI-003, OI-008, OI-027, OI-052, OI-070 to OI-074,
  OI-085.
- **Inference layer:**
  - inference defects: OI-041, OI-042, OI-071;
  - MCMC and SVGD bugs: OI-010 to OI-014, OI-016 to OI-018, OI-032;
  - priors and fit conveniences: OI-057, OI-066, OI-084, OI-081, OI-082;
  - overflow observations: OI-006;
  - missing test fixtures: OI-064.
- **Exception to consider now:** OI-010 and OI-018 (MCMC chains that freeze
  silently). A loud error is a few lines of code, if you use MCMC for real
  analyses during the refactor.
- **Other:**
  - OI-024: tests wiping the real caches;
  - OI-017: memory growth per fit;
  - OI-055: bug 5 cache limits;
  - OI-056: constant edges in discrete graphs;
  - OI-063: the two oversized test files;
  - OI-075, OI-076: optional revival and fusion work;
  - OI-078: discretized expectation counts all steps;
  - OI-080: the per-SCC file cache keyed on path.
- **Docs and notebooks:** your notebook edits (OI-091 to OI-099) are
  independent and can happen any time. Regenerate the API docs (OI-090) after
  the refactor, since the API pages will change again.
- **Housekeeping:** OI-112 (trim superseded status text) and OI-114 (delete
  the old compiled-gradient cache files). OI-115 needs nothing.

---

## 1. Decisions waiting for you

| ID | Decision | Source |
|---|---|---|
| OI-001 | Approve (or not) fixing the defects found during the five bug fixes. They are listed one per row in section 2 (OI-010 to OI-026). | [plans-and-findings/found-defects-2026-11-23.md](plans-and-findings/found-defects-2026-11-23.md) |
| OI-002 | **Scale-free likelihood and gradients.** Plan A DONE and merged 2026-11-27 (`fb4ba8b4`); Plan B (forward replacement) remains, after the refactor. Split 2026-11-26: **Plan A** (domain-aware FD steps, no forward change) is written as [plans-and-findings/fd-domain-steps-plan.md](plans-and-findings/fd-domain-steps-plan.md) and goes before the refactor; **Plan B** (true-uniformization forward, cost ceiling, `advance(dt)`) stays in v5 and goes after the refactor. v5 also absorbs Batches 1 and 4 of [plans-and-findings/epoch-fit-prior-and-fd-floor-plan.md](plans-and-findings/epoch-fit-prior-and-fd-floor-plan.md). | [plans-and-findings/fd-step-and-slow-band-guard-plan.md](plans-and-findings/fd-step-and-slow-band-guard-plan.md) |
| OI-003 | **Exact gradients for big models by splitting them into strongly connected components** (Deferred 1). Implementation plan drafted and reviewed, awaiting your sign-off. It is the only designed route to exact gradients above ~10k vertices. | [plans-and-findings/b3-d1-implementation-plan.md](plans-and-findings/b3-d1-implementation-plan.md), [plans-and-findings/b3-stocktake-2026-08-16.md](plans-and-findings/b3-stocktake-2026-08-16.md) §4 |
| OI-004 | **Exact gradient for the earlier epochs of multi-epoch models** (Deferred 2): build or park. Exploration done; no implementation plan. The main reason to build it: the current backward pass crashes for parameters below ~1e-7 (also covered by OI-002). | [plans-and-findings/deferred-2-daisy-intermediate-epoch-plan.md](plans-and-findings/deferred-2-daisy-intermediate-epoch-plan.md), [plans-and-findings/b3-d2-derisk-findings.md](plans-and-findings/b3-d2-derisk-findings.md) |
| OI-005 | **Exact gradient of the PDF at observed times** (Deferred 3): build or park. Route chosen (Poisson mixture), derivation verified; no implementation plan. It is the only item that makes the default SVGD fit exact, and would also close the 2.5e-3 likelihood bias (OI-040). Overlaps with OI-002's forward replacement. | [plans-and-findings/deferred-3-pdf-gradient-revival-plan.md](plans-and-findings/deferred-3-pdf-gradient-revival-plan.md), [b3-d3-derisk-findings.md](plans-and-findings/b3-d3-derisk-findings.md), [b3-d3-e5-derivation-dossier.md](plans-and-findings/b3-d3-e5-derivation-dossier.md) |
| OI-006 | **Overflow observations** (keep over-cap joint-probability observations as an explicit category, about twice as informative). Deferred by you; design v3 has open decisions D1-D5. | [plans-and-findings/overflow-observations-plan.md](plans-and-findings/overflow-observations-plan.md) |
| OI-007 | **Stage-3 refactor, remaining workstreams**: thinning the pybind layer (WS-D), C++ single-source promotions (WS-E, only discretize done), splitting the C core (WS-F), doctrine document and CI guards (WS-G). Not started; whether to continue is yours. Several pinned divergences in section 3 are owned by it. | [plans-and-findings/stage3-refactor-plan.md](plans-and-findings/stage3-refactor-plan.md), [plans-and-findings/stage3-execution-handoff.md](plans-and-findings/stage3-execution-handoff.md) |
| OI-009 | DECIDED 2026-11-26: C/C++ single source for every core computation (incl. joint-probability family, C++ index codec), inference layer Python; plan [plans-and-findings/core-engine-ssot-plan.md](plans-and-findings/core-engine-ssot-plan.md) (v2.17, SIGNED OFF after twenty adversarial reviews, 2026-11-26; D19: `load_cpp_builder` disabled until phase 12). | [plans-and-findings/stage3-refactor-plan.md](plans-and-findings/stage3-refactor-plan.md) |
| OI-008 | High-precision (MPFR) gradients (Deferred 4). Parked by you 2026-08-15; listed so it is not lost. | [plans-and-findings/deferred-4-mpfr-conditioning-floor-plan.md](plans-and-findings/deferred-4-mpfr-conditioning-floor-plan.md) |

## 2. Defects: wrong results, crashes, freezes

| ID | Defect | Check | Source |
|---|---|---|---|
| OI-010 | MCMC silently freezes a chain whose initial log-probability is non-finite (no warning). 17 of 32 chains frozen in one reviewer's runs. | S | found-defects A |
| OI-011 | Built-in priors hard-code one transform's Jacobian and inverse, so any built-in prior with a custom `param_transform` has a wrong log-prior and wrong initial points. | S | found-defects B; [plans-and-findings/epoch-default-prior-and-truncated-gauss-plan.md](plans-and-findings/epoch-default-prior-and-truncated-gauss-plan.md) §6 |
| OI-012 | `Graph.mcmc` is not reproducible for a fixed seed. | S | found-defects C |
| OI-013 | `MCMC(parallel='processes')` fails for graph-built models (cannot pickle GraphBuilder); its only test is commented out. | S | found-defects D |
| OI-014 | `SVGD.map_estimate_with_optimization` raises TypeError. | S | found-defects E |
| OI-016 | The preconditioner's moment-matching grid is in inverse-softplus units; on a (0, 1) slot it cannot reach theta below 0.119 (affects scaling only). | S | found-defects G |
| OI-017 | Memory grows ~8-10 MB per fit when refitting the same model in a loop. | S | found-defects H |
| OI-018 | MCMC with positive_params=False, a single BetaPrior and a fixed value outside (0, 1) freezes (OI-010's mechanism). | S | found-defects J |
| OI-021 | Read-outs that do not validate a native discrete graph (row sums above 1): expected_waiting_time, expected_sojourn_time, joint_prob_table, probability_matching, sample_path, normalize(), the sojourn and moments-only FFI paths, trace paths. Also `Graph.moments(power)` without `discrete=True` on a discrete graph returns the continuous-type moment. | S | found-defects N; [plans-and-findings/bug4-discrete-rowsum-plan.md](plans-and-findings/bug4-discrete-rowsum-plan.md) §2.3 |
| OI-024 | Tests that call `phasic.clear_caches()` wipe your real `~/.phasic_cache` and `~/.jax_cache` (SLURM-only tests); `clear_caches()` itself ignores `PHASIC_CACHE_DIR`. | S | found-defects P |
| OI-025 | `add_epoch` on a graph built with `Graph(cb, theta_dim=1)` raises TypeError (theta_dim is passed to the callback). | V | [plans-and-findings/constant-parameterized-consistency-plan.md](plans-and-findings/constant-parameterized-consistency-plan.md) §11 |
| OI-026 | `laplace_transform` of a parameterized graph stays parameterized while `reward_transform` of one does not (inconsistent). | V | [plans-and-findings/graph-cache-constant-roundtrip-plan.md](plans-and-findings/graph-cache-constant-roundtrip-plan.md) §6 |
| OI-027 | Rate-blowup forward/backward mismatch: when the forward returns its rate-blowup penalty, the exact moments gradient still returns the gradient of the real (never computed) moments. Untested. | S | master plan §16b item 4; CLAUDE.md |
| OI-028 | Multi-epoch FFI handlers turn a failed context creation into a NaN row with no log line; the batched sojourn FFI also NaN-fills out-of-range indices silently. | S | master plan §16b item 8 |
| OI-029 | `pmf_from_cpp`'s callback probably has the same vmap bug fixed elsewhere (no ndim handling); unconfirmed (needs a generated C++ model fixture). | S | master plan §16b item 7 |
| OI-030 | Python `scc_decomposition()` on a temporary graph keeps a dangling reference; composing afterwards returns plausible garbage silently. | S | master plan §16b item 12 |
| OI-031 | `defect()` returns 0 while `cdf()` counts mass that starts on an absorbing vertex (inconsistent); two native asserts are disabled for it. | V (asserts still disabled) | [plans-and-findings/stage2-coverage-safety-net-handoff.md](plans-and-findings/stage2-coverage-safety-net-handoff.md) §7 |
| OI-032 | `method_of_moments` falls back to std = 0.5·abs(theta) when the delta method fails, with a warning only if verbose. | V | [plans-and-findings/epoch-default-prior-and-truncated-gauss-plan.md](plans-and-findings/epoch-default-prior-and-truncated-gauss-plan.md) §6 |
| OI-034 | When an OpenMP thread spawn fails (distributed notebook, pmap cells), the process aborts in pybind (GIL not held) instead of raising. | S (July) | [plans-and-findings/deferred-notebook-triage.md](plans-and-findings/deferred-notebook-triage.md) §4.2 |
| OI-035 | `cache_file_path()` → `ptd_scc_build_synthetic_graph` reports a spurious out-of-memory under the pytest configuration; not root-caused. | S (July) | [plans-and-findings/audit-situation-map.md](plans-and-findings/audit-situation-map.md) §6 |
| OI-119 | Deferred refusal with rewards: on `pmf_and_moments_from_graph` with 1-D rewards (pybind and FFI paths), a call at a theta that makes an edge weight negative is NOT refused; it silently returns a wrong answer (an Exp(1) density, moments [1, 2] on the test chain), and the NEXT call, at a valid theta, raises the old "non-positive value" error. Valid-theta calls are bitwise consistent, and today's FD backward never probes below zero there (1e-9 clamp), so today's gradients are unaffected; the hazard is direct calls at invalid theta and any rule that probes below zero with rewards. Same class as the fixed add-edge `ptd_err` leak (`test_ptd_err_no_leak.py`), on the reward-transform path. *Extended 2026-12-07 (phase 0c Batch 0, not fixed there):* the same dropped-edge and stale-error behaviour on the direct `Graph.reward_transform` (continuous): with a negative weight on a zero-reward vertex whose share lands on another vertex (a -> b 0.6, b -> d -0.5) it returns a graph without the a -> d edge (expectation 1.111, silently wrong), and the next unrelated `add_edge` raises "non-positive value '-0.300000'" (`experiments/core_ssot/p0c_batch0/probe_dropped_edge_continuous.py`, `results/dropped_edge_continuous.log`, base and phase 0c alike). The discrete transform has it too for was_dph graphs with negative weights, which phase 0c's row check exempts (phase 0c review 6 N5); native discrete graphs are refused since phase 0c (D-6). | V (`experiments/fd_domain_steps/batch0/a2_state_leak.log`); phase 0c, [plans-and-findings/core-ssot-p0c-findings.md](plans-and-findings/core-ssot-p0c-findings.md) 0.3 (i) and "Related pre-existing defect" | Plan A Batch 0, [plans-and-findings/fd-domain-steps-findings.md](plans-and-findings/fd-domain-steps-findings.md) §3 |
| OI-120 | `Graph.reward_visit_probability` fails on every callback-mode graph ("Error parsing graph structure: Unknown weight_mode: callback" from the GraphBuilder parser). Zero inflation avoids it in callback mode (uses `_cdf_zero_fn`), so only the public method is affected. | V (`experiments/fd_domain_steps/batch0/g1_refusal_grid.jsonl`) | Plan A Batch 0, [plans-and-findings/fd-domain-steps-findings.md](plans-and-findings/fd-domain-steps-findings.md) §3 |
| OI-123 | `pmf_from_cpp` models cannot be vmapped: the `pure_callback` (`vmap_method='expand_dims'`) returns one row for a batch of particles ("Incorrect output shape ... Expected: (2, 3), Actual: (1, 3)"), so `jax.vmap` of the forward, and `jax.vmap(jax.grad(loss))` over SVGD particles, fail. Eager and `jit` work. | V (`experiments/fd_domain_steps/batch1/p_cpp_vmap.py` / `.log`; also on master `ff049679` during the golden capture) | Plan A Batch 1, [plans-and-findings/fd-domain-steps-findings.md](plans-and-findings/fd-domain-steps-findings.md) §10.3 |
| OI-134 | **The default SVGD prior can start particles deep in the unguarded slow band.** `Graph.svgd(prior=None)` builds `DataPrior(sd=5.0)`; on the 3-state chain of `inference/test_exact_grad_callback_mode.py::test_callback_svgd_frontdoor_default_runs_exact` (4 observations, rates near 1.5) its 6 particles started at 5e4-5e6, where each continuous-PDF forward costs 1-1.5 s on macOS (cost grows with the rate; nothing guards below the ~2.5e8 blow-up threshold, CLAUDE.md 'slow band'), so a 2-iteration fit took 70-340 s. In CI probe cycle 6 (run 46443968392) the same seeded test ran past pytest-timeout's 600 s; the SIGALRM landed inside a `jax.pure_callback` and did not stop the work, and runcap killed the file at 2400 s. That stall is UNEXPLAINED: the particles are fixed by the seed, the same code took 216 s in the green run an hour earlier, and the shard's other files ran at normal speed. The formula-mode twin `test_exact_grad_formula_mode.py::test_formula_svgd_frontdoor_default_runs_exact` stalled the same way in BOTH rerun probe cycles 3 and 6 (runs 46503266335, 46503324273, run concurrently), though it passed in 152 s in the green run 46486769112 an hour earlier with the SAME preceding file in its shard, so the stall is not caused by the previous test file (shared-cache hypothesis refuted); it correlates with the run, i.e. probably the runner machine. Both tests sample the default initialisation ON PURPOSE (batch E lesson, `b3-batchE-plan.md` 2026-08-14 amendment), so an explicit narrow prior (briefly committed, `bde9a648`) was reverted; user decision 2026-11-30: both are marked `slow` (unchanged otherwise), so they leave the CI suite and the local gate (both `-m "not slow"`) and run only by hand (`pytest -m slow`) until a slow CI tier exists (OI-136). The default prior's width and the slow band itself are not fixed. Also: pytest-timeout cannot interrupt a hung native call inside a callback. | V (macOS probe; Linux CI log) | phase 0a findings, Batch 4 |
| OI-140 | `_ptd_graph_reward_transform` calls `memcpy(graph->starting_vertex->state, new_graph->starting_vertex->state, ...)` ([src/c/phasic.c:6598](src/c/phasic.c#L6598)), copying the NEW graph's starting state over the input clone's; the arguments look reversed. Impact unverified (starting states are usually all zero). Found by the phase 0b plan (§2.1), deliberately not changed there. | S (read from source) | phase 0b plan §2.1 |
| OI-145 | The at-most-one-edge-per-vertex-pair rule is enforced on some paths only: `ptd_validate_graph` (hence the "Multiple edges to the same vertex!" error) runs for the constant-rate read-outs (expectation, variance, moments, sojourn) and `reward_transform`, not for `pdf`, `sample` or parameterized read-outs. Those treat parallel edges as summed and give correct results (probe 2026-12-05, non-adjacent duplicate: parameterized expectation 1.2586206896551726 = summed-edge reference exactly; pdf within 1 ulp). Decide in the refactor: validate at construction (one place), or define parallel edges as summed everywhere. | V (probe) | phase 0b implementation review, [plans-and-findings/core-ssot-p0b-findings.md](plans-and-findings/core-ssot-p0b-findings.md) |

## 3. Known limits and pinned divergences (tests mark them xfail)

| ID | Item | Check | Source |
|---|---|---|---|
| OI-040 | The default continuous PDF is only ~2.5e-3 accurate and biases the estimate by the same amount, regardless of sample size. Two strict xfails in [test_likelihood_correctness.py](tests/pytest/test_likelihood_correctness.py). Fix routes: OI-002 or OI-005. | V | CLAUDE.md; [plans-and-findings/b3-mixed-scale-defect-settled.md](plans-and-findings/b3-mixed-scale-defect-settled.md) |
| OI-041 | Three settled inference defects, mechanism unknown: under-dispersed posterior (coalescent), joint-probability 168-vertex model stuck ~54% low, mixed-scale two-locus recombination not recovered. Strict xfails in [test_notebook_model_recovery.py](tests/pytest/test_notebook_model_recovery.py). Candidates: kernel bandwidth, preconditioner, step schedule. | V (xfails active) | [plans-and-findings/b3-budget-vs-defect-findings.md](plans-and-findings/b3-budget-vs-defect-findings.md) |
| OI-042 | Two-island 186-vertex recovery is budget-limited (not a defect); slow-tier xfail. | S | same |
| OI-044 | Python trace refuses cyclic graphs and `weight_mode='formula'`; the C engine handles both (Stage-3 Q1). xfails in [test_gate_elimination_bit_identity.py](tests/pytest/test_gate_elimination_bit_identity.py) and [test_trace_vs_direct.py](tests/pytest/inference/test_trace_vs_direct.py). To be closed by deleting the Python trace pipeline (user decision 2026-11-26, refactor plan R12', phase 2). | V | [plans-and-findings/stage3-refactor-plan.md](plans-and-findings/stage3-refactor-plan.md) §9 |
| OI-045 | `SCCGraph::sccs_in_topo_order` trusts a stored order that is not topological (Stage-3 Q10). xfail in [test_gate_scc_ordering.py](tests/pytest/test_gate_scc_ordering.py). | V | same |
| OI-046 | `compute_repository._expected_scc_filenames` always returns [] (passes a tuple where a Graph is expected); "a one-line fix". xfail in [test_gate_scc_ordering.py](tests/pytest/test_gate_scc_ordering.py). | V | [plans-and-findings/audit-situation-map.md](plans-and-findings/audit-situation-map.md) §6 |
| OI-047 | The two conditioned samplers use different RNGs (one unseeded), so per-draw seeded identity is impossible (Stage-3 Q11a). xfail. | V | [test_gate_conditioned_samplers.py](tests/pytest/test_gate_conditioned_samplers.py) |
| OI-048 | Weight-formula oracle and C runtime disagree on dead `select()` arms and on pow of a negative base with a fractional exponent (Q-G4-1, Q-G4-2). xfails. | V | [test_gate_weight_formula_conformance.py](tests/pytest/test_gate_weight_formula_conformance.py) |
| OI-049 | `stitch_scc_traces` gives all-zero rates for graphs below min_size (not reached in production). xfail. To be closed by deleting the Python trace pipeline (R12', phase 2). | V | [inference/test_trace_stitching.py](tests/pytest/inference/test_trace_stitching.py) |
| OI-050 | The external-pointer per-SCC replay scheme (WP-3) does not work and is unused; xfail. Candidate for deletion. | V | [test_scc_prc_external.py](tests/pytest/test_scc_prc_external.py); memory "Distributed SCC architecture" |
| OI-051 | The C++ weight-formula compiler (`wf_tokenize` / `WFParser`) is unreachable and untested; the C++-only moment functions are bound to nothing (Stage-3 Q3, G2). | V (code present) | [plans-and-findings/stage2-coverage-safety-net-handoff.md](plans-and-findings/stage2-coverage-safety-net-handoff.md) §7 |
| OI-052 | Exact-gradient boundaries kept by design, listed so they are not re-investigated: discrete + rewards; non-JAX-native callbacks; joint-index exact gradient for `was_dph` graphs and for formula/callback modes; decoupled formula theta dimensions. | S | CLAUDE.md B3 sections |
| OI-053 | A synthetic SCC graph wrapped and serialized loses its "synthetic" marker (no shipped caller does this). | S | master plan §16b item 14 |
| OI-054 | `from_serialized()` restores structure, not the current theta (weights at theta = 1 until `update_weights`); apparently deliberate. | S | [plans-and-findings/graph-cache-constant-roundtrip-plan.md](plans-and-findings/graph-cache-constant-roundtrip-plan.md) §6 |
| OI-055 | Bug 5 limits: callbacks that take or capture user objects (incl. phasic's own `HexCell` / `HexGrid` dataclasses and a bare `PropertySet`) cannot be cached; recursive nested helpers are refused. Candidate follow-up: accept phasic's own dataclasses. | S | [plans-and-findings/bug5-graph-cache-plan.md](plans-and-findings/bug5-graph-cache-plan.md) §6 |
| OI-056 | Constant (coefficient-less) edges are refused in discretized and joint-probability graphs rather than supported (needs an idempotent per-theta renormalisation in C). | S | [plans-and-findings/discretize-cpp-ssot-plan.md](plans-and-findings/discretize-cpp-ssot-plan.md) §8 |
| OI-057 | `_inverse_softplus` floors at 1e-6, so truncated GaussPrior draws below 1e-6 are still floored; `_transform` is never reset between fits; default priors ignore exposure on non-joint graphs. | S | [plans-and-findings/epoch-default-prior-and-truncated-gauss-plan.md](plans-and-findings/epoch-default-prior-and-truncated-gauss-plan.md) §6 |

## 4. Tests and CI

| ID | Item | Check | Source |
|---|---|---|---|
| OI-125 | `inference/test_svgd_correctness.py::test_basic_convergence` exposes an SVGD convergence defect: on 2 of 20 seeded data sets (phase 0a Batch 0 sweep) the exact conjugate posterior is near the truth (means 4.74 and 5.17 for θ = 5, sd ~0.35), but the SVGD posterior sd is 4.31 and 2.27 (7-13× too wide) and its mean is off by 1.65 and 0.86, i.e. some particles fail to converge. Passing seeds match the exact posterior. Not a tolerance problem; reported, not fixed (phase 0a plan §2.4). Possibly related to OI-041. **branch `refactor/p0a-prerequisites`, phase 0a Batch 4 (user decision 3(b)): pinned as the strict xfail `test_basic_convergence_oi125_pinned_seed`, which asserts SVGD against the EXACT posterior (mean within 3 exact sd, sd within 2x) at macOS offset 13 / Linux offset 17 (the C sampler differs by platform); reproduces 6.646 vs 4.736 on macOS 3 of 3. Correction to the numbers above: the quoted mean errors are vs the TRUE theta, the test's own metric. Of the four failing sweep seeds, Linux offset 2 is NOT an SVGD failure (SVGD 4.21 vs exact 4.18; the test's truth-based 15% tolerance fails because the data are unlucky); Linux offset 17 is the worst (SVGD mean 85.2, sd 100.6 vs exact 4.49 / 0.32). The defect itself stays open.** | V (`/Users/kmt/phasic/.sweep_p0a_b0/`, offsets 13 and 19) | phase 0a findings, Batch 0 |
| OI-128 | The bit-exact discretize pins (`test_gate_discretize_cpp.py`, `test_gate_discretize_pins.py`, 42 tests) were recorded on macOS. On Linux the pdf differs by 1 ulp, and by ~1e-17 rounding noise on structurally zero entries. The results are correct; the pins are platform-specific. Needs per-platform records or an approved tolerance (refactor plan §4: tolerance exceptions need user approval). **Strict Linux-only xfail markers (per case) added on branch `refactor/p0a-prerequisites`, phase 0a Batch 3.** **Until this is resolved, Linux CI gives NO regression coverage for these pins: they are strict xfails there, and a real regression fails them the same way as the 1-ulp difference (both AssertionError, so `raises=` cannot separate them; phase 0a review m2). Only the macOS local gate guards them.** *Update 2026-12-04 (phase 0b, D-3 a): not an address-order effect (the de-risk call counter shows none of the four R14 functions runs in these pins); unchanged by the fix: on Linux CI still 21 strict xfails, no XPASS (runs 47177091829, 47410111289).* | V | phase 0a findings, Batch 2 |
| OI-130 | `test_svgd_divergence_robustness.py` (`test_grad_at_diverged_theta_is_finite_not_nan`, `test_huge_theta_returns_finite_penalty_not_crash`) needs **more than 12 GB of real memory on Linux**: without the rlimit, runcap's RSS watchdog kills both at 12.2-12.6 GB in all 6 repetitions (run 46369113708). With the rlimit they fail with `std::bad_alloc`. The whole file uses ~6 GB on macOS. Too large for 16 GB CI runners; the platform difference is not investigated (cf. OI-063, OI-122). **Skipped on Linux only (user option (a), OI-130 reason) on branch `refactor/p0a-prerequisites`, phase 0a Batch 3.** | V (Linux, 6/6) | phase 0a findings, Batch 2 follow-up |
| OI-131 | The strict xfail `test_notebook_model_recovery.py::test_posterior_interval_covers_truth_from_off_truth_prior` (the under-dispersion pin of OI-041) XPASSes on Linux, so the settled defect is platform-dependent at this budget. **xfail now strict off Linux only, non-strict on Linux, on branch `refactor/p0a-prerequisites`, phase 0a Batch 3.** | V (Linux, 2 of 2) | phase 0a findings, Batch 2 |
| OI-132 | On Linux `test_fd_domain_steps.py::test_undeclared_gradients_equal_an_emulated_master[dc_exp-1.0,0.5,1.5,0.3-jitvmap]` differs in the last bit between the real and the emulated-master gradient in one process (exposure epoch model under jit(vmap)). Deterministic on Linux (9 of 9 reruns), so a consistent platform-specific difference between the two code paths, not run-to-run noise; investigate with phase 0b (determinism), cf. OI-022/023. **Strict Linux-only xfail on the dc_exp jit(vmap) case added on branch `refactor/p0a-prerequisites`, phase 0a Batch 3.** *Update 2026-12-04 (phase 0b, D-3 a): not an address-order effect (counter: none of the four R14 functions runs); still a strict Linux xfail after the fix, no XPASS (runs 47177091829, 47410111289).* | V (9 of 9) | phase 0a findings, Batch 2 |
| OI-063 | [test_svgd_divergence_robustness.py](tests/pytest/test_svgd_divergence_robustness.py) exceeds 6 GB run alone; [test_notebook_model_recovery.py](tests/pytest/test_notebook_model_recovery.py) takes ~26 min. Both run outside the normal cap. | S | found-defects O; discretize plan §13 |
| OI-064 | No pytest fixture with a trap / deficit-sink vertex, so the infinite-sojourn tangent guard is untested end to end; no exposure + tied combination test for the exact final-epoch gradient. | S | CLAUDE.md (joint-index, Batch H) |
| OI-066 | [tests/pytest/test_mcmc.py](tests/pytest/test_mcmc.py): all 35 tests are commented out (MCMC_TODO.md still claims 27 passing); MCMC is covered only by [inference/test_mcmc_accuracy.py](tests/pytest/inference/test_mcmc_accuracy.py) and the bug 2/3 test files. | V | [plans-and-findings/MCMC_TODO.md](plans-and-findings/MCMC_TODO.md) |
| OI-065 | Cross-path test coverage gaps from the July audit: ctypes-JIT paths, multivariate PMF, discrete and cyclic cross-path checks, CDF/sojourn/Laplace with no cross-path gate, SCC numeric equivalence, graph sizes above 7 vertices, gradient equivalence across paths. Trace-vs-FFI was added since (F-004); the rest is unverified. | S (July) | [plans-and-findings/audit-situation-map.md](plans-and-findings/audit-situation-map.md) §4 |
| OI-141 | Native CTest `test_c` fails on macOS (passes in Linux CI) at `test_pmf` ([tests/cpp/tester.cpp](tests/cpp/tester.cpp)): it compares the exact DPH pmf with 100 000 draws seeded by `srand(1234)` at tolerance 0.001, while the sampling standard error is ~0.0015, so the result depends on the platform's `rand()`. Same failure on master and on the phase 0b fix. Fix: a tolerance from the standard error, or a fixed generator. | V (macOS, base and fix) | [plans-and-findings/core-ssot-p0b-findings.md](plans-and-findings/core-ssot-p0b-findings.md) §0.1 |
| OI-142 | `test_svgd_exposure.py::test_exposure_shifts_posterior_inverse_to_alpha` took 545 s on a slow Linux runner (master 300 s; macOS 350 s), close to the 600 s timeout; runner variance, not code (macOS base and fix identical). A timeout risk for CI; consider marking it slow or shrinking it. | V | [plans-and-findings/core-ssot-p0b-findings.md](plans-and-findings/core-ssot-p0b-findings.md) §0.8 |
| OI-146 | Nine stale tests in [tests/pytest/inference/test_jax_integration.py](tests/pytest/inference/test_jax_integration.py), hidden by its source skip guard until refactor phase 0c installed the JIT tree: four pass a CONSTANT-rate graph to `moments_from_graph` / `pmf_and_moments_from_graph`, which need a parameterized model (`ValueError`, "needs a parameterized model"); three call `Graph.pdf_batch` / `dph_pmf_batch` / `moments_batch`, which no longer exist (`AttributeError`); two pass rewards to `sample_multivariate` / `sample_multivariate_discrete` positionally, while the binding's signature is `(n=1, rewards=[])` (`TypeError`). None reaches the JIT. Each carries a strict xfail pinned to that exception. Fix: rewrite them against today's API (parameterized graphs, `rewards=` by keyword, whatever replaced the `*_batch` methods), or delete them. | V (phase 0c Batch 0.4, macOS and Linux) | phase 0c D-7 table, [plans-and-findings/core-ssot-p0c-findings.md](plans-and-findings/core-ssot-p0c-findings.md); [plans-and-findings/core-ssot-p0c-core-fixes-plan.md](plans-and-findings/core-ssot-p0c-core-fixes-plan.md) §5 D-7 |

## 5. Smaller follow-ups and improvements

| ID | Item | Check | Source |
|---|---|---|---|
| OI-070 | Two cheap gradient fixes: let the moments gradient skip its conditioning gate (the sojourn family already can), and cache the moments tape between calls (measured 3,062x cost difference). | S | CLAUDE.md resume section; stocktake §2 |
| OI-071 | Recombination recovery from richer observations (multivariate rewards, joint probabilities); not yet made to converge. | S | CLAUDE.md resume section |
| OI-072 | `moments_from_graph` and `method_of_moments` are FD-only (scipy computes its own Jacobian); `pmf_and_moments_from_graph_multivariate` has no `exact_moment_grad` passthrough. | S | master plan §16b item 5; CLAUDE.md |
| OI-073 | Synthetic-graph gradient decline has no latch: re-evaluated and logged on every backward, and the moments family pays a full tape build each time. | S | master plan §16b item 13 |
| OI-074 | Opt-in user-supplied derivative for non-JAX-native weight callbacks (declined as default; available if wanted). | S | master plan §16b item 11 |
| OI-075 | Revive the disabled builder-based `pmf_from_graph_parameterized` (revival checklist in CLAUDE.md). Only if the builder style is wanted; nothing uses it. | S | CLAUDE.md |
| OI-076 | Fuse particles × features into one FFI call for the multivariate path (custom_vmap); do only if measurements show it matters. | S | memory "custom_vmap follow-up" |
| OI-077 | Discretize follow-ups: theta layout for SVGD epoch routes derived from the graph layout; C++ StateIndexer and C++ `joint_prob_graph`; `is_aux` in the C++ serialized graph and the SLURM deserialize path; persisting the theta layout. | S | [plans-and-findings/discretize-cpp-ssot-plan.md](plans-and-findings/discretize-cpp-ssot-plan.md) §8, §13 |
| OI-078 | `expectation()` on a discretized graph counts all steps; the mutation count needs `graph.rewards` passed explicitly. | S | PROJECT-OVERVIEW §1d |
| OI-079 | Old (rev-1/2, `PTDPRMC1`) elimination-cache loader is unhardened, unlike rev-3. Problems: an unchecked memory offset read from the file gives an out-of-bounds WRITE (`ptd_pcg_decode_ptr_impl`, [phasic.c:3254](src/c/phasic.c#L3254)); an unvalidated command type aborts the whole process ([phasic.c:4470](src/c/phasic.c#L4470)); size arithmetic is not overflow-checked. Reachable today only through the private bindings `_load_param_compute_graph` / `_load_synthetic_param_compute_graph_ex` (no production caller). Related: `Graph.pull_cache()` downloads a rev-1 parent artifact that the automatic loader (rev-3 only) silently ignores, contrary to its docstring. Recommended: delete or harden the rev-1/2 path at the refactor's cache/serialize step. | V (decoder unchanged) | [plans-and-findings/exact-fd-atlas-caching.md](plans-and-findings/exact-fd-atlas-caching.md) §2c, §5 (L2-L4); [plans-and-findings/b3-execution-tracker.md](plans-and-findings/b3-execution-tracker.md) |
| OI-080 | `_pmap_file_cache` is keyed on file path only (stale if a work-unit file is rewritten in one process; SLURM path; untested). | S | [plans-and-findings/bug1-compiled-cache-plan.md](plans-and-findings/bug1-compiled-cache-plan.md) §6 |
| OI-081 | Other SVGD warnings not routed through the short-notice mechanism (`logger.warning` in svgd.py, DataPrior messages). | S | [plans-and-findings/svgd-notices-plan.md](plans-and-findings/svgd-notices-plan.md) §6 |
| OI-082 | Cosmetic: `MCMC.plot_posterior(ci_method='percentile')` deprecation warning points at mcmc.py instead of the caller. | S | [plans-and-findings/hpd-hdr-naming-plan.md](plans-and-findings/hpd-hdr-naming-plan.md) §8 |
| OI-084 | MCMC warm restart (continue sampling from where a run stopped); the last open feature of the April MCMC to-do list (plots, vmap chains and thinning are done). | V | [plans-and-findings/MCMC_TODO.md](plans-and-findings/MCMC_TODO.md) |
| OI-085 | `reward_visit_probability` has a finite-difference-only gradient (`custom_vjp` at [ffi_wrappers.py:1278](src/phasic/ffi_wrappers.py#L1278)), a third FD site besides `moments_from_graph` / `method_of_moments`, not in CLAUDE.md's gap lists. | V | [plans-and-findings/exact-fd-atlas-loose-ends-docs.md](plans-and-findings/exact-fd-atlas-loose-ends-docs.md) item 4 |
| OI-086 | [bffg.py](src/phasic/bffg.py) (~600 lines) may duplicate the C sampler's sojourn and reward accounting (unconfirmed); its model calls a raw FFI primitive with no differentiation rule (harmless while only MCMC uses it). A "one implementation per capability" question for the refactor inventory (OI-009). | S | [plans-and-findings/exact-fd-atlas-python-wiring.md](plans-and-findings/exact-fd-atlas-python-wiring.md) §12; [plans-and-findings/audit-situation-map.md](plans-and-findings/audit-situation-map.md) §6 |
| OI-087 | Undocumented invariants in the elimination-tape caches that new code can silently break: (1) `input_specs` is NULL after an mmap load, guarded at one call site only, unguarded at the per-SCC layer (matters for OI-003); (2) the graph-level tape can be stale between `set_was_dph(True)` and the next precompute; (3) buffer ownership (heap vs mmap) differs by construction path; (4) `use_dyn_ordering` is not part of the content hash (probably benign, untested). Fix: shared accessors or asserts at the refactor's cache step. | S | [plans-and-findings/exact-fd-atlas-caching.md](plans-and-findings/exact-fd-atlas-caching.md) §5 (L1, L5-L8) |
| OI-083 | [hierarchical_trace_cache.py](src/phasic/hierarchical_trace_cache.py) serializes with `theta_dim=param_length()`, so a constant graph's work unit is rebuilt parameterized; probably unreachable. | S | [plans-and-findings/graph-cache-constant-roundtrip-plan.md](plans-and-findings/graph-cache-constant-roundtrip-plan.md) §6 |
| OI-122 | The Euler (uniformization) forward's memory appears to grow with its step count: 5.3 GB peak for the multivariate model on a 4-vertex division-formula chain at a rate of ~2e7 (~1e8 steps), and above 6 GB (killed) for a reward-transformed 5-sample coalescent at theta 1e-5 with times up to ~9e5 (~9e8 steps). Cause not investigated. Matters for the unguarded "slow band" (CLAUDE.md) and for population-genetics time scales. | S (measured peaks, cause unverified) | Plan A Batch 0, [plans-and-findings/fd-domain-steps-findings.md](plans-and-findings/fd-domain-steps-findings.md) §3, §4 |
| OI-135 | **Faster local gates by running shards in parallel** (user decision 2026-11-30, option (a)). *Update 2026-12-01: the design is now `plans-and-findings/gate-hardening-plan.md` §5 Batch 2 (v2: one outer runcap, admission by predicted peak, exclusive slots for cache-wiping files); it needs its own design review before it is built. Not built in Batch 1.* Original note: a full local gate takes 70-80 min serially, while CI's 5 parallel shards take about 24 min. Plan: run `scripts/gate/run_suite.sh --shard i/N` concurrently (process per file and per-file runcap kept, about 3 OpenMP threads per shard), add a merge step so `compare.py` reads the shard directories as one run, and a global memory guard (16 GB machine; one file peaks at 6.9 GB, 11 above 1.5 GB). Measure, then the user decides; it changes the 'one heavy run at a time' rule. pytest-xdist was rejected for gates (breaks process-per-file isolation, per-file results and memory capping). | — | phase 0a findings, Batch 4 |
| OI-136 | **A slow CI tier.** CI and the local gate run only `-m "not slow"`, so `slow`-marked tests run in no gate; since phase 0a this includes the two default-initialisation SVGD front-door tests (OI-134, batch E lesson). Plan: a dispatch-only CI mode (e.g. `mode=slow`) running `run_suite.sh --marker slow`, recorded by the aggregate, run periodically and before merges that touch SVGD. User decision 2026-12-01: register, do not build in phase 0a. | — | phase 0a review m3 |
| OI-137 | **Phase 0a review follow-ups (minor, not fixed in 0a).** *Update 2026-12-01: items (2), (3), (8), (9) and (11) are FIXED by gate-hardening Batch 1 (branch `worktree-gate-hardening`; record `plans-and-findings/gate-hardening-findings.md`; its gate is met locally and in CI on `a18a0d12`: suite and derisk green, cycle-6 probe as expected; closes on merge): nothing is created before the worktree refusal; rerun.sh matches the path as a fixed string; every run_suite/rerun output has `source.txt` (commit, branch, tree-diff hash, installed-package hash; `sweep.py` outputs do not); a blind watchdog warns and, after 5 s and at least 2 scans, kills by process group and session id and exits 137; runcap's clock is monotonic. Items (1), (4)-(7) and (10) stay open.* (1) Class-A Linux xfails (`test_fd_domain_steps.py`, OI-127) accept any exception; add `raises=` with the JIT compile error's type. (2) `run_suite.sh` creates the output's parent directory before its linked-worktree refusal. (3) `rerun.sh` matches the file path as a regex (`grep -v`). (4) `compare.py` accepts rc 1 with no failing testcase as usable while `aggregate.py` calls it unusable. (5) CTest and the equivalence gates are also skipped on `rerun` dispatches (plan names derisk and sweep). (6) The rerun job word-splits node ids (a parametrize id with a space would break). (7) `slug()` is duplicated in `ci_matrix.py` and `sweep.py`. (8) Gate outputs record no commit hash; write `git rev-parse HEAD` and a worktree-status hash into each output. (9) runcap's watchdog sees 0 RSS if `ps` fails, silently disabling the only macOS cap; log after N empty scans. (10) The OI-125 pin calls its Gamma(2,1) reference 'exact' although SVGD uses N(0, 10^2) on phi (~1% of the mean at n=200; verdict unaffected); say 'conjugate reference'. (11) runcap's timeout uses the wall clock, so a laptop sleep (lid closed) counts toward it and could kill a healthy file (seen 2026-12-01: 946 s of wall time for a file whose tests ran 0.02 s); consider a monotonic clock that pauses in sleep. Full report: phase 0a findings, review section. | — | phase 0a implementation review |
| OI-139 | The two PARAMETERIZED elimination builders still use pointer-arithmetic order sentinels (highest vertex `+ 1`; the `vertex - 1` branch for the minimum is dead because the minimum starts at 0, so the low sentinel stays NULL; undefined behaviour, identity only, no effect on order or numbers): [src/c/phasic.c:8613](src/c/phasic.c#L8613) and [:9123](src/c/phasic.c#L9123). Left by decision D-4 (a) for phase 13 (one elimination driver); the constant builders and the reward transform use static sentinel objects since phase 0b. | V (read from source) | phase 0b plan D-4 |
| OI-144 | `method_of_moments` can return a near-flat prior: on one random dataset of `tutorial/_maybe_trash_method-of-moments.ipynb` (fixed theta[0]) it gave theta[1] ~0.035 with prior sigma 2.2e6; an SVGD fit started from it ran past the 1800 s notebook cell timeout (the unguarded slow band, CLAUDE.md). Cause not investigated; not related to phase 0b (the R14 functions do not run there). | S (one dataset) | [plans-and-findings/core-ssot-p0b-findings.md](plans-and-findings/core-ssot-p0b-findings.md) §0.10b |
| OI-147 | C++ API: each copy of a `phasic::Graph` holds its own `rf_graph` struct with copies of the four lazily created context pointers (copy constructor, `api/cpp/phasiccpp.h:266-274`; likewise `Graph::operator=`), so a context created on one copy leaks unless that copy is the last reference. A leak, not a crash. Found by phase 0c review 1 (m12); out of 0c's scope. | S (read from source) | [plans-and-findings/core-ssot-p0c-core-fixes-plan.md](plans-and-findings/core-ssot-p0c-core-fixes-plan.md) §2.3 |
| OI-148 | The discrete reward transform takes INTEGER rewards only: `Graph.reward_transform` on a discrete graph dispatches to the binding `reward_transform_discrete`, which raises a pybind `TypeError` on a float array (even one holding whole numbers), and every integer reward unit becomes one auxiliary vertex, so valid rewards near the int limit exhaust memory instead of refusing (phase 0c review 6 N6; the FFI and pybind GraphBuilder routes refuse above INT_MAX since phase 0c). Decide: accept whole-valued floats, and cap or refuse rewards whose expansion cannot fit. | V (measured, phase 0c plan §2.5) | [plans-and-findings/core-ssot-p0c-core-fixes-plan.md](plans-and-findings/core-ssot-p0c-core-fixes-plan.md) §2.5 |
| OI-149 | Factorial copies phase 0c did not touch (it fixed the pybind and C++ `moments` ones, OI-088): the `moments_from_graph` generated wrapper in `src/phasic/__init__.py`, `ptd_dph_factorial` (`src/c/phasic.c`), `d_factorial` (`src/cpp/parameterized/graph_builder.cpp`) and `math.factorial` in Python. Not known to be wrong (doubles or small k), but four sources of one function. Scheduled: refactor phase 4 (one helper). | S (read from source) | [plans-and-findings/core-ssot-p0c-core-fixes-plan.md](plans-and-findings/core-ssot-p0c-core-fixes-plan.md) §2.2 |
| OI-150 | The raw `phasic.ffi_wrappers` functions fail with `XlaRuntimeError INVALID_ARGUMENT: Failed to decode all FFI handler operands` when jax is imported BEFORE phasic and no model has been built yet (operands arrive as 32-bit: jax's x64 flag is still off); importing phasic first works, and the public model route works in every order (it enables x64 with a RuntimeWarning). Found during the phase 0c review 6 investigation. Fix: enable x64 (or refuse clearly) inside the raw wrappers. | V (master `d13ec650`, `experiments/core_ssot/p0c_ffi_batch/import_order_raw_base.log`, `import_order_base.log`) | `experiments/core_ssot/p0c_ffi_batch/FINDINGS.md` (side finding) |
| OI-151 | The JIT library key is computed from the sources' bytes read before the compile, so a model file or source file changed DURING a compile gives the new library the name of the old bytes (phase 0c review 7, remaining limitation). The artifact directory is per process, so only that process can reuse it. Low impact; fix if ever needed by hashing the bytes actually handed to the compiler (copy first, compile the copy). | S (read from source) | `experiments/core_ssot/p0c_review7_fixes/suite_gate_notes.md` |

## 6. Docs and notebooks (yours to edit; nothing here is changed by the assistant)

| ID | Item | Source |
|---|---|---|
| OI-090 | Regenerate the API docs with `pixi run api`: docs/api still shows `graph_cache` (Graph, configure, get_config, PhasicConfig) and the pre-rename HPD/HDR method names. It runs a full quarto render that touches your uncommitted [_quarto-default.yml](docs/_quarto-default.yml), so it was left to you. | bug 5; [plans-and-findings/hpd-hdr-naming-plan.md](plans-and-findings/hpd-hdr-naming-plan.md) §8 |
| OI-091 | **Bug 5 (graph cache), cells that now raise:** moran-coalescent-derived 1 and matrix-solve 2 (remove `configure(graph_cache=True)`); old-moran-coalescent-derived 4 (remove `graph_cache=False`); both trace-and-jax-caching notebooks 8, 10, 12 and state-space 36, 38 (`graph_cache=True` → `cache_key="..."`); state-space 45 (pass `model.to_dict()` or drop caching). Text to revise and output-only cells: full list in the plan. | [plans-and-findings/bug5-graph-cache-plan.md](plans-and-findings/bug5-graph-cache-plan.md) §5 |
| OI-092 | **GaussPrior needs `lower=0.0` under positive_params** (raises otherwise). Line scan 2026-11-25 of GaussPrior calls without `lower`: model-selection 7, 13, 26, 30; svgd-basics 42, 49; svgd-joint-prob 54, 56, 61, 62, 66, 71, 84; svgd-learning-rate 22; svgd-multi-feature 5, 15, 30; svgd-multi-param 5; svgd-priors 4, 6, 7, 16, 20 (a call that sets `lower` on a later line would be listed wrongly; cells using positive_params=False are fine). | CLAUDE.md; epoch-default-prior plan |
| OI-093 | model-selection cell 13 also fixes migration at 0, which is now a true zero (was 0.693): its likelihood-ratio results change or the cell raises. | found-defects I; bug 2 plan §4 |
| OI-094 | Joint graphs from an indexer with several properties must pass `reward_only` (two-locus `['loc1','loc2']`, label properties `['descendants']`); earlier numbers there were probably wrong: svgd-joint-prob, model-selection, smc, method-of-moments, coalescent-derived, old-moran-coalescent-derived, possibly time-inhomogeneous. | PROJECT-OVERVIEW §1g (T9) |
| OI-095 | October model-building changes: parametrization 23 (drop the reserved `[rate, 0]` slot); joint-probability 3 and time-inhomogeneous 32 (rates as lists); coalescent-derived 8→26 and old-moran-coalescent-derived 19→37 (`joint_prob_graph` on a discretized graph, already broken). As of 2026-10-15 parametrization and joint-probability looked edited. | PROJECT-OVERVIEW §1d |
| OI-096 | Notebooks whose numbers change on re-run (no edit needed): every fit with a non-round-tripping fixed value (bug 2: svgd-joint-prob, model-selection, method-of-moments, ghost, coalescent-derived, moran-coalescent-derived); epoch fits and continuous `tot_reward_limit` (November normalisation fixes). | bug 2 plan §4; PROJECT-OVERVIEW §1g |
| OI-097 | Environment / docs-pipeline: graphviz in the pixi env needs `dot -c` (inline SVG plots fail); the docs pipeline keeps a notebook's last good output when it fails, so failures are silent. | [plans-and-findings/deferred-notebook-triage.md](plans-and-findings/deferred-notebook-triage.md) |
| OI-098 | Uncommitted notebook fixes lost in the July `git checkout -- docs/` incident were never re-applied (details lost). | [plans-and-findings/stage3-execution-handoff.md](plans-and-findings/stage3-execution-handoff.md) |
| OI-099 | Doc corrections: distributed.ipynb and [profile.py](src/phasic/profile.py) overstate `parallel_elimination`'s benefit for gradient workflows; F-005 note on the 512 auto-granularity floor. | master plan §16b item 1; tracker |
| OI-143 | `tutorial/_maybe_trash_method-of-moments.ipynb` samples `observed_data` without a seed, so every run fits different data and its outputs change on each run (one run hit OI-144). Seed the sampling cell (`random.seed` and `np.random.seed`: `Graph.sample` reads stdlib `random`). | [plans-and-findings/core-ssot-p0b-findings.md](plans-and-findings/core-ssot-p0b-findings.md) §0.10b |

## 7. Housekeeping

| ID | Item |
|---|---|
| OI-111 | Worktrees: 14 of 19 removed 2026-11-27. Five kept by your decision because they hold work: `/Users/kmt/phasic-epochprior` (uncommitted FD half-step prototype, superseded by Plan A) and `-bug2..5` (~150 MB untracked review scratch). **Stale branches: done 2026-12-01 (D-3, phase 0a close-out): 47 local branches (32 merged by ancestry, 15 squash-merged with a patch-id match) archived as LOCAL tags `archive/<branch>` (tag == tip verified) and deleted; `derisk/batchH-final-epoch` kept (no patch-id match); list and evidence in the phase 0a findings.** Still open: the five kept worktrees (your call), and about 26 stale `origin/*` branches on GitHub (a remote write, yours). |
| OI-112 | Superseded status text to trim into pointers here: CLAUDE.md "RESUMING THE INFERENCE-CORRECTNESS SESSION (2026-08-17)" and the B3 known-gaps sections; PROJECT-OVERVIEW §1c; the ticket table in [plans-and-findings/joint-prob-followups-plan.md](plans-and-findings/joint-prob-followups-plan.md) (shows merged tickets as "committed"); [plans-and-findings/b3-execution-tracker.md](plans-and-findings/b3-execution-tracker.md). |
| OI-114 | Old `compiled_svgd_*.pkl` files in `~/.phasic_cache` are no longer read (bug 1); you may delete them. |
| OI-115 | Five plans referenced by old memory notes were never committed and are lost (`performance-UX-plan.md`, `profiler-plan.md`, `hierarchical-benchmark-plan.md`, `zero-copy-cache-plan.md`, `daisy-chain-fusion-recovery-plan.md`); memory now marks them lost (2026-11-26). Nothing to do unless you have copies. |

---

## Closed (recently confirmed, kept so they are not re-opened)

| Item | Closed by |
|---|---|
| OI-019: the discrete reward transform validates every native row (finite, non-negative weights, row sum <= 1), zero-reward vertices included, before it runs; was_dph graphs stay exempt as on every other row check | phase 0c Batch 1 `6c852cec` (branch `refactor/p0c-core-fixes`, merged into master `f4341e93` 2026-12-07); evidence [plans-and-findings/core-ssot-p0c-findings.md](plans-and-findings/core-ssot-p0c-findings.md) |
| OI-020: the dead `vertices` array and its double free are gone and every allocation is checked; a negative reward is refused instead of crashing (`calloc` of a negative count), and NaN, infinite or above-INT_MAX rewards are refused on the GraphBuilder routes instead of being cast (undefined behaviour) or exhausting memory. The row's text was stale: "Failed to clone edge" was not reproducible; the real defect was a silently wrong pmf (a dropped edge) plus a stale error on the next call, now refused up front (Batch 0.3 (i)); the continuous transform keeps it (OI-119) | phase 0c Batch 1 `6c852cec` (branch `refactor/p0c-core-fixes`, merged into master `f4341e93` 2026-12-07); evidence [plans-and-findings/core-ssot-p0c-findings.md](plans-and-findings/core-ssot-p0c-findings.md) |
| OI-033: the C++ `discretize` checks (NaN, non-positive, empty callback) were already fixed by `fcd70289`; CTest pins them through the C++ API (`test_cpp_p0c_pins`) | phase 0c Batch 1 `64acf6a8` (merged into master `f4341e93` 2026-12-07) |
| OI-088: `moments(k)` matches the closed form for k = 1..25 on Exp(1) and Erlang(3) (pybind and C++ API share one double-product factorial; bitwise unchanged for k <= 12 and k <= 20); remaining copies OI-149 | phase 0c Batch 1 `6c852cec` (branch `refactor/p0c-core-fixes`, merged into master `f4341e93` 2026-12-07); evidence [plans-and-findings/core-ssot-p0c-findings.md](plans-and-findings/core-ssot-p0c-findings.md) |
| OI-118: `Vertex` / `Edge` / `ParameterizedEdge` hold a pointer to their graph, so assignment rebinds the handle instead of assigning the user's graph (no use-after-free, no silent graph swap); `_edge` is copied; seven CTest and cppimport cases; context-pointer leak split off as OI-147 | phase 0c Batch 1 `6c852cec` (branch `refactor/p0c-core-fixes`, merged into master `f4341e93` 2026-12-07); evidence [plans-and-findings/core-ssot-p0c-findings.md](plans-and-findings/core-ssot-p0c-findings.md) |
| OI-058, OI-127: the JIT (`moments_from_graph`, `pmf_from_cpp`) compiles from the source set installed with the package (`phasic/include/jit`; `PHASIC_SOURCE_DIR` only as an override, with a WARNING when its files differ since Batch 4 `12adc127`), in the compiler's default C dialect, so it works on a plain install and on Linux (the 11 Linux xfails pass); the `pmf_from_cpp` parts of OI-089 too | phase 0c Batch 2 `b38a9ed2` (branch `refactor/p0c-core-fixes`, merged into master `f4341e93` 2026-12-07); evidence [plans-and-findings/core-ssot-p0c-findings.md](plans-and-findings/core-ssot-p0c-findings.md) |
| Explicit 2-D theta into six FFI wrappers wrote past the output buffer or returned one row (found by phase 0c review 6 m6; reachable through the public parameterized `pmf_from_graph` model called on a 2-D theta without `jax.vmap`): the wrappers declare the batch axis, the handlers refuse a result buffer of the wrong size, the FD backward refuses a 2-D theta (D-11) | phase 0c Batch 1 `6c852cec` (merged into master `f4341e93` 2026-12-07); evidence `experiments/core_ssot/p0c_ffi_batch/FINDINGS.md` |
| `jax.vmap` over rewards alone on `pmf_and_moments_from_graph(use_ffi=True)` returned rows of zeros (review 7 M1; a direct 2-D rewards call is now refused); a `phasiccpp.h` planted in the shared temp directory was compiled into JIT libraries (review 7 M2); the gradient with a 2-D times (review 7 m1) | phase 0c review 7 fixes `f89b6163` (merged into master `f4341e93` 2026-12-07); evidence `experiments/core_ssot/p0c_review7/REPORT.md`, `p0c_review7_fixes/` |
| Today's serialize reader refuses top-level keys `serialize()` never writes (e.g. a `version` key from a newer phasic) with a `ValueError`; the graph cache turns it into its loud `GraphCacheLoadError` (master plan row 0c, decision D-9 (a)) | phase 0c Batch 3 `340e9e0a` (branch `refactor/p0c-core-fixes`, merge pending) |
| OI-015: 1-D-reward SVGD fits are bit-reproducible (fresh processes and heap-perturbed in-process runs give one result; base gave 4 in 4); the address-order part closes per D-7, no residual measured | phase 0b fix `badaab3b` (branch `refactor/p0b-determinism`, merged `d13ec650` 2026-12-05); evidence [plans-and-findings/core-ssot-p0b-findings.md](plans-and-findings/core-ssot-p0b-findings.md) |
| OI-022: the continuous reward transform is bit-reproducible (children by target index); its edge ORDER changed by design, weights bit-identical | phase 0b fix `badaab3b` (branch `refactor/p0b-determinism`, merged `d13ec650` 2026-12-05); evidence [plans-and-findings/core-ssot-p0b-findings.md](plans-and-findings/core-ssot-p0b-findings.md) |
| OI-023: constant expectation()/variance()/moments/sojourn are one bit pattern under heap perturbation (plain, dyn, MPFR); change vs base <= 10 ulp | phase 0b fix `badaab3b` (branch `refactor/p0b-determinism`, merged `d13ec650` 2026-12-05); evidence [plans-and-findings/core-ssot-p0b-findings.md](plans-and-findings/core-ssot-p0b-findings.md) |
| OI-138: `ptd_validate_graph` finds every duplicate edge (index sort, D-9 b); in the constant-rate read-outs and `reward_transform`, non-adjacent duplicates now raise "Multiple edges to the same vertex!" instead of a wrong result (other paths: OI-145); no test, census model or D-8 notebook built one | phase 0b fix `badaab3b` (branch `refactor/p0b-determinism`, merged `d13ec650` 2026-12-05); evidence [plans-and-findings/core-ssot-p0b-findings.md](plans-and-findings/core-ssot-p0b-findings.md) |
| OI-060: the four plot-title tests assert the title (pass) | phase 0a merge `c5065991` (2026-12-01) |
| OI-061: test seeding on by default (deterministic per test); remaining failing seeds tracked as OI-125/OI-126 (126 fixed) | phase 0a merge `c5065991` (2026-12-01) |
| OI-062: the broad suite runs in CI (5 seeded shards + aggregate) on pushes to master/stage*, every PR and dispatch; green on the merge commit (run 46648128784) | phase 0a merge `c5065991` (2026-12-01) |
| OI-067: gate tooling versioned in scripts/gate/ (run_suite.sh, compare.py, runcap.py, rerun.sh, ...) | phase 0a merge `c5065991` (2026-12-01) |
| OI-113: 0 broken relative links (37 before); atlas links render (24) | phase 0a merge `c5065991` (2026-12-01) |
| OI-121: bit-identity tests share one model forward between both sides (native non-reproducibility stays OI-022) | phase 0a merge `c5065991` (2026-12-01) |
| OI-126: Erlang-2 recovery asserts R-hat on the sorted rate pair (20/20 seeds, macOS and Linux) | phase 0a merge `c5065991` (2026-12-01) |
| OI-133: the tie-warning test reads the phasic._fd_steps logger directly | phase 0a merge `c5065991` (2026-12-01) |
| OI-129: MPFR multiplier formatting overflow (`snprintf` bound) in the legacy MPFR path, aborting on glibc with `_FORTIFY_SOURCE` (verified on Linux CI, run 46370201495) | merge `9a5b8ca7` (2026-11-30) |
| Plan A, domain-aware finite-difference steps: OI-043 (multi-epoch FD crash at mixed scale; its strict xfail removed) and OI-124 ('unit' slot at exactly 0, amendment A-124) | merge `fb4ba8b4` (2026-11-27) |
| OI-110: unpushed commits on master | master pushed to `origin` at `fb4ba8b4` (2026-11-27) |
| Bugs 1-5 of the November series (compiled-gradient cache, fixed values, BetaPrior transform, discrete row sums, stale graph cache) | merges `974d6422`, `39154082`, `b1203728`, `195ab396`, `96b141fc` |
| Joint-probability tickets T1-T12; T13 not a defect | `31e799b3`, `928bfb6c`, `36edaaa8`, `7b0b7a7c` |
| Epoch likelihood normalisation; total-cap trash edge; thread-exit segfault | `e7282362`, `9cedb4f3`, `038dcc63` |
| Default epoch prior, GaussPrior truncation, theta_mean on parameter scale | `357329ef`, `070728cd`, `cc92bb6e` |
| Parallel elimination treating every weight mode as linear (§16b item 6) | `ccc54e33` |
| Constant models passed to svgd / probability_matching now refused (V) | `e7b7679a` |
| `import phasic` enables JAX 64-bit (V); `moments_from_graph` pow recurrence (V) | — ; `d69919f2` |
| FFI reward-PMF divergence (Q7.1), serialize round-trip divergences (Q6), discrete moments binding (Q5): no longer xfail (V) | `da6e7a6b` and later |
| Likelihood-ratio tests on epoch models; SVGD divergence crash | [plans-and-findings/svgd-lrt-fix-a-plan.md](plans-and-findings/svgd-lrt-fix-a-plan.md); [plans-and-findings/svgd-divergence-robustness-plan.md](plans-and-findings/svgd-divergence-robustness-plan.md) |
| §16b items 2, 3, 9, 10 | Batch H, G.1, G.2 merges |
| August atlas findings since fixed: `moments_from_graph` broke under vmap (Batch D.1, `164e2758`); multivariate path never reached the exact gradient because of rewards (Batches A and G.2); unguarded debug gradient function (Batch D.2); three duplicated gradient skeletons (Batch 0); unwired `ptd_graph_pdf_with_gradient` (deleted, `9ae753c4`); unquantified conditioning floor (characterised by the CC-2 sweep, pinned in [inference/test_d4_conditioning_pin.py](tests/pytest/inference/test_d4_conditioning_pin.py)); only 1 of 5 `Graph.svgd()` leaves reaching an exact path (Batches D.4, G.1, G.2, H) | see each |
