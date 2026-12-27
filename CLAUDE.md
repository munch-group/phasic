# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

`phasic` is a library for **phase-type distribution algorithms represented as graphs**. A phase-type distribution is the time to absorption of a continuous- or discrete-time Markov chain; here the chain's state space is a directed graph of vertices (states) and weighted edges (transition rates), and the library computes PMFs/PDFs/CDFs, moments, sojourn times, and does Bayesian parameter inference over these models. The main application domain is population genetics (coalescent / two-locus / recombination models), so states typically encode lineage properties (see `state_indexing.py` and `plans-and-findings/tree_toplogy_encoding.md`).

## Where things are (read first)

- `OPEN-ITEMS.md` (repo root): the ONE tracker of open defects, follow-ups,
  decisions, notebook edits, and the priority order toward the current goal.
  Add new items there first; status lines in plans are not maintained.
- `PROJECT-OVERVIEW.md` (repo root): narrative history and label decoder.
- `plans-and-findings/`: every plan, findings, review and handoff file
  (new ones go here too), including the August exact/FD gradient atlas
  (`exact-fd-atlas-*.md`, `plan-feasibility-*.md`, formerly `atlas/`).
- The sections below that describe old sessions and "known gaps" are kept as
  background; for whether an item is still open, check `OPEN-ITEMS.md`.

## RESUMING THE INFERENCE-CORRECTNESS SESSION (2026-08-17)

**Session ID:** `65609893-f929-46fe-831e-9f067428cc07`
**Resume with:** `claude --resume 65609893-f929-46fe-831e-9f067428cc07`
(transcript: `~/.claude/projects/-Users-kmt-phasic/65609893-f929-46fe-831e-9f067428cc07.jsonl`)

**Copy-paste prompt for the resumed session** (or for a fresh one — it is
written to stand alone):

> I have reviewed the models in `tests/pytest/test_notebook_model_recovery.py`
> myself and checked them against your findings. Read
> `plans-and-findings/b3-budget-vs-defect-findings.md`, `plans-and-findings/b3-mixed-scale-defect-settled.md`,
> `plans-and-findings/b3-likelihood-path-map.md` and `plans-and-findings/b3-stocktake-2026-08-16.md` first, then
> continue. Note that inference correctness is the requirement and must be
> tracked by tests in the suite; typical models are 20k-60k vertices and
> ~200k-600k must work; use manually-set step-size schedules in every
> experiment; and priors in recovery tests must exclude the true value.

### What to review, and the claim to check against each

Models live in `tests/pytest/test_notebook_model_recovery.py`, all derived
from the `docs/pages/tutorial/svgd-*` notebooks. **My findings depend on
these being set up correctly — that is exactly what you wanted to verify.**

| model (builder) | what it fits | my claim |
|---|---|---|
| `coalescent_graph` | one coalescence rate | recovers; but posterior is UNDER-DISPERSED — see pin 1 |
| `two_island_graph` | coalescence + migration (same scale) | recovers at 21v; 186v is budget-limited |
| `island_split_populations` | 1/2N1, 1/2N2, migration (20x span) | all three move off their priors; 2 of 3 intervals cover |
| `two_locus_arg` | coalescence + recombination | coalescence recovers, recombination does NOT — see pin 4 |
| `coalescent_indexed` + `joint_prob_graph` | coalescence, mutation fixed | 25v recovers; 168v does not — see pin 2 |

Two model-design points worth checking first, because both were wrong in
my first attempt and both changed the conclusions:

1. `island_split_populations` starts lineages in **both** populations. With
   all of them in pop1 (the notebook arrangement) the second population's
   size is barely identified and its posterior just sits at the prior.
2. Recombination is **not identified at 0.05** — the log-likelihood is flat
   to ±0.03 over a 25-fold range, so a recovery test there is impossible in
   principle. The test uses 0.5, where it IS identified (penalties -6.0 at
   a quarter and -62 at four times the true value).

Also check: `MUTATION_RATE = 1e-2`, not the notebook's 1e-4. At 1e-4 the
joint distribution is degenerate (top outcome holds 99.97% of the mass,
every sampled observation identical), and the recovery test passes on the
prior alone. `assert_informative()` guards this.

### The four pins and their settled verdicts

Run `pixi run pytest tests/pytest/test_notebook_model_recovery.py -m "not slow"`
(17 tests, ~2 min). Full evidence in `plans-and-findings/b3-budget-vs-defect-findings.md`.

- **Under-dispersion — DEFECT.** More iterations shrink the posterior
  (sd 0.2525 → 0.0735 at 60 particles, 150 → 600 iterations). Mean pinned
  at 6.51-6.57 vs an independent MLE of 6.99.
- **joint_prob 168v — DEFECT.** Plateaus ~54% low; HPD lower bound sits at
  the 1e-9 parameter floor at every budget (particles stuck at boundary).
- **mixed-scale two-locus — DEFECT.** 6.7x budget moves recombination 86% →
  87% off while its interval contracts 4x around the wrong value.
- **two_island 186v — BUDGET-LIMITED** (the exception). 910% → 129% off
  going from 40 to 150 iterations; needs more than the suite can afford.

### State

- 22 commits unpushed on master (you push, I do not).
- Working tree otherwise clean apart from your own `.gitignore`,
  `.vscode/settings.json` and `docs/pages/tutorial/discrete.ipynb`.
- Test ledger: 11th stamp 2012/0/84/24 at `dac5fe8c`, plus the correctness
  tests added since (`test_likelihood_correctness.py` 9+2,
  `test_notebook_model_recovery.py` 17 fast + 3 slow + 2 mixed-scale).
- A 400-iteration confirmation run for the two_island budget pin may still
  be finishing in `/tmp/budget/p3.out`; its trend is already unambiguous.

### Open items, in the order I would take them

1. **The three defects are unexplained mechanically.** Variance collapse is
   the observed behaviour; the cause (kernel bandwidth, preconditioner,
   step schedule interaction) has not been diagnosed.
2. **Deferred 1/2/3 decisions remain open** — see `plans-and-findings/b3-stocktake-2026-08-16.md`
   §5. D1 was activated and its plan (`plans-and-findings/b3-d1-implementation-plan.md` v3) is
   drafted and adversarially reviewed but NOT signed off.
3. **Two cheap, high-value fixes identified but not built:** a
   moments-family conditioning-gate opt-out (the sojourn family already has
   one), and caching the moments tape across calls (the sojourn family
   already does; measured 3,062x cost difference).
4. **Mixed-scale recovery with richer observations** (multivariate rewards /
   joint probabilities) — these carry the recombination signal that
   absorption times do not; not yet made to converge.

## Scale targets (load-bearing — size every design decision against these)

**Typical production models are 20,000-60,000 vertices, and the package
must also handle models an order of magnitude larger (~200,000-600,000
vertices).** This is the ordinary case, not an aspiration: real
joint-probability graphs already reach n~7e5 (see
`plans-and-findings/b3-joint-index-plan.md`). Treat any algorithm whose memory or time
becomes impractical below ~60k vertices as OUT OF SCOPE for production
use, and say so explicitly rather than benchmarking on toy graphs.

Concretely, this is already violated by one shipped path: the
monolithic exact-moments gradient (`exact_moment_grad`, reverse-mode
over the whole elimination tape) measured 96.5 s / 3.7 GB at 8,407
vertices, and at 59,522 vertices consumed ~50 GB RAM (plus a >=2.5 GB
partial on-disk tape) — i.e. it fails across the typical range. The
sojourn/joint-index family is forward-mode over few parameters and was
designed for large graphs; the two families scale differently and must
be measured separately. Full record: `plans-and-findings/b3-d1-derisk-findings.md` (E0).

**Tape growth is MODEL-DEPENDENT — never quote a single exponent.**
Measured elimination-tape length L against vertex count n:
coalescent (sparse, acyclic) **L ~ n^1.20**; two_island (cyclic via
migration) **L ~ n^1.86**; two-locus ARG (dense, cyclic) **L ~ n^2.0**.
So a sparse acyclic model of 50,000 vertices needs only ~400 MB of tape
and is feasible on the monolithic path, while a two-locus model of the
same size needs ~240 GB and is not. The binding constraint is model
STRUCTURE, not vertex count alone. Any scale claim must name the family
it was measured on (`plans-and-findings/b3-scale-reality-findings.md` §2b).

**Any scale measurement must be memory-capped** — `RLIMIT_DATA` in a
child process plus a parent RSS watchdog. A subprocess timeout does NOT
bound memory; a fast allocation outruns it (this is how a 50 GB
run-away happened on 2026-08-15).

## Inference-correctness tests (added 2026-08-16)

`tests/pytest/test_notebook_model_recovery.py` guards that inference
recovers known parameter values, using the four models from the
`docs/pages/tutorial/svgd-*` notebooks (coalescent, two-island,
reward-transformed coalescent, joint-probability). Each runs at three
sizes spanning three decades of vertex count (tens/hundreds/thousands).
Three tiers: a Kolmogorov-Smirnov check that `sample()` agrees with
`cdf()` (everything else rests on it), a fast likelihood-surface check
(the true parameters must be a local maximum) at every model and size,
and a slower end-to-end SVGD fit asserting the truth lies in the 95%
HPD where affordable. Run the fast tier with `-m "not slow"` (17 tests,
~48s); the slow tier adds 3 tests, ~5.8min.

**Seeding gotcha:** `Graph.sample()` does NOT use numpy — the pybind
layer seeds the C sampler from Python's stdlib `random`
(`phasic_pybind.cpp` `set_c_seed`). `np.random.seed` alone leaves
sampling non-deterministic; seed BOTH or tests are flaky.

`experiments/dr_inference_accuracy_table.py` regenerates
`plans-and-findings/b3-inference-accuracy-table.md`: true vs inferred parameters with prior
and posterior intervals, gated on three independent convergence checks
(R-hat across seeds, trace stationarity, and an independent scipy MLE
landing inside the posterior interval) rather than on `summary()`.

`tests/pytest/test_likelihood_correctness.py` guards the likelihood
itself against closed forms — see the accuracy floor below.

## Likelihood accuracy floor (measured 2026-08-16)

The default continuous PDF path is accurate to only about 2.5e-3
relative. `granularity=0` (the default, hardcoded at
`src/cpp/parameterized/graph_builder.cpp:890`) resolves to
`2*max(512, max_exit_rate)` = 1024 for ordinary rates, and the
uniformization error is FIRST ORDER in 1/granularity.

That error is a systematic bias in the ESTIMATE, not just noise:
maximising phasic's likelihood against the true likelihood on identical
data displaces the estimate by the same 2.5e-3, and unlike sampling
error it does not shrink with sample size — so it dominates the answer
for large datasets. Guarded by
`tests/pytest/test_likelihood_correctness.py`; full analysis in
`plans-and-findings/b3-mixed-scale-defect-settled.md`.

Practical consequence: for the default PDF path the accuracy limit is
the FORWARD, not the gradient. Exact-gradient work cannot improve an
estimate there while the forward is three digits accurate. The
mixed-scale FD defect, by contrast, only dominates once a parameter
approaches the absolute FD step of 1e-7 (measured 2.6e-2 relative
gradient error at theta=[1,1e-8]; >10% only past a ~1e9 scale ratio) —
the previously recorded "4-9% at theta=[1,1e-8]" was overstated.

## Joint-probability likelihood is conditional (normalised) on every path (2026-11-19)

Observations beyond `reward_limit`/`tot_reward_limit` cannot be passed
to inference (over-cap rows raise in the observation mapping), so every
joint-graph likelihood is prod p_i / Z(theta, alpha_i), where Z is the
table mass of the observation's own (exposure-scaled) parameters. Data
must be truncated at exactly the graph's caps. The epoch (daisy-chain)
path was raw (unnormalised) until branch `fix/epoch-normalization`
(plan `plans-and-findings/epoch-normalization-plan.md`), which biased estimates toward
parameters that minimise overflow (test.py reproducer: 6.44 for a true
5.0). `final_read='stopprob'` is rejected for epoch fits (rule R33):
normalising it would cancel the penalty for mass unabsorbed at t_eval.

**Potential efficiency gain, not implemented:** if users keep over-cap
observations as an explicit overflow category, the full likelihood
prod_in p_i x prod_over (1 - Z) is unbiased and about twice as
informative (tied two-epoch test model: sd 0.036 vs 0.074). A reviewed
design exists in `plans-and-findings/overflow-observations-plan.md` (v3, deferred).
Constraints found: the single-epoch joint-index model reads sojourn =
probability / mu on continuous graphs, so censoring must use the epoch
path (`epoch_starts=[0.0]`), whose build is ~36x slower at 45k vertices
though per-iteration cost is within 6-12%.

**Outcome vertices (t-vertices) carry no mutation and no overflow**
(fix `86e1f8ac`, 2026-11-20): `joint_prob_graph` skips the reward/trash
computation at a vertex whose base state is absorbing. Before, a
t-vertex at `tot_reward_limit` got a trash edge, which on a continuous
graph divided its sojourn read by the extra exit rate (single-epoch
likelihood 43-49% wrong; `test_joint_prob_tot_cap.py`). The epoch path
never read t-vertex out-edges, so it was unaffected. Open follow-ups
(continuous `joint_prob_table()` is probability / mu, degenerate
outcomes, prior fallbacks, ...) are tracked in
`plans-and-findings/joint-prob-followups-plan.md`.

**C++ thread_local caches: destruction order matters** (fix `2dc4f60f`,
2026-11-20). thread_locals are destroyed in reverse construction order
at thread exit, and JAX's worker threads exit at interpreter shutdown.
`~GraphBuilder` erased from the persistent-graph map after that map had
been destroyed (the FFI `builder_cache` is built first, so destroyed
last), segfaulting at exit after long test runs. The map now sits
behind a trivially-destructible live pointer. Any new destructor that
touches another thread_local must do the same. Reproducer:
`tests/pytest/test_thread_local_teardown.py` (reliable on macOS/libc++
only).

**Index order, never address order** (refactor phase 0b, rule R14,
2026-12). Never order, merge or compare vertices or edges by pointer
address in the C core: heap layout varies run to run, so results differ
in the last bits (and reward-transformed graphs in edge order, serialize
and seeded samples). Sort by `vertex->index` (`ptd_vtx_order_key`,
`ptd_edge_order_key`/`ptd_edge_order_cmp`, ties by original position)
and use the static order sentinels. Guarded by
`tests/pytest/test_gate_r14_determinism.py` (one bit pattern under the
heap-perturbation harness `tests/pytest/_heap_perturb.py`). The two
parameterized builders still use pointer-arithmetic sentinels (OI-139).
A graph has at most one edge from a vertex to each other vertex.
The constant-rate read-outs (expectation, variance, moments, sojourn) and
`reward_transform` raise "Multiple edges to the same vertex!" on any
duplicate (OI-138); `pdf`, `sample` and parameterized read-outs do not
check, and treat parallel edges as summed (OI-145). The SCC search
(`strongconnect2`) is iterative: no recursion depth limit.

**JIT sources: one rule** (refactor phase 0c, 2026-12). `moments_from_graph`
and `pmf_from_cpp` compile phasic's C/C++ at runtime from the source set
installed with the extension (`phasic/include/jit`, in the repository
layout). The set is `_JIT_SOURCE_FILES` in `src/phasic/__init__.py`, and
the install list in `CMakeLists.txt` must stay equal to it: a file the JIT
compiles or includes goes into both. `PHASIC_SOURCE_DIR` is only a developer
override (INFO once, WARNING when its files differ from the installed tree);
run gates with it unset. Every library's file name embeds `_jit_key` (wrapper,
model file, every source file, flags, compiler paths and versions) and lives
in the per-process 0700 directory of `_secure_artifact_dir()`, with the
wrapper source; there is no persistent JIT cache. Tests:
`tests/pytest/test_jit_source_rule.py`. Related: `from_serialized` refuses
top-level keys `serialize()` never writes (`_KNOWN_SERIALIZE_KEYS` in
`src/phasic/_graph_serialize.py`), so a new serialize key must be added
there.

## Priors under positive_params; default epoch prior (2026-11-23)

Merged `070728cd` + `357329ef` (plan `plans-and-findings/epoch-default-prior-and-truncated-gauss-plan.md`).

- `GaussPrior(lower=0.0)` samples the Gaussian truncated to theta > 0
  exactly (inverse CDF, no 1e-6 clip). Under `positive_params=True` SVGD
  and MCMC REQUIRE `lower=0.0` on every GaussPrior and `lower=None` without
  it (`svgd._check_gauss_prior_lower`); GammaPrior / LogGaussPrior /
  HalfCauchyPrior require positive_params. The density is unnormalised, so
  truncation changes sampling and plots only, not gradients.
- Joint-probability tables are invariant to multiplying every rate by c
  (exposure too), so with no rate fixed the scale is not identified:
  `probability_matching` raises ("cannot determine the overall scale"), and
  with it every default prior (DataPrior, svgd/mcmc `prior=None`, epoch).
  Its former silent std fallbacks now raise.
- Epoch fits with `prior=None` get `GaussPrior(m, max(5*se, |m|), lower)`
  from a time-homogeneous `probability_matching` reference fit that uses the
  user's `fixed` (differing per-epoch fixed values raise) and exposure
  (binned above 100 distinct values, with a notice). Built in svgd /
  FreeEpochModel.fit, not in `_daisy_chain_svgd_model`.
- `SVGD.theta_mean/theta_std` are on the parameter scale (`bc851e2c`);
  `SVGD.particles` remain unconstrained (phi).
- Docs notebooks were NOT updated: cells with an untruncated GaussPrior
  under positive_params now raise until the user adds `lower=0.0`.

## Build & environment

The project is managed with **pixi** (conda-based). All commands run inside the pixi environment. The build stack is scikit-build-core + CMake + pybind11, compiling C and C++ into the `phasic_pybind` extension module. MPFR/GMP (high-precision arithmetic) are required on Linux/macOS; OpenMP and JAX/XLA-FFI headers are used when present.

```bash
pixi install                 # create/sync the environment
pixi run install-dev         # build C/C++ + (re)install the package  <-- run after EVERY source change
```

**Critical gotcha: the package is installed as a real copy into `.pixi/envs/default/lib/.../site-packages/phasic`, NOT as an editable install.** Editing anything under `src/phasic/` (Python) or `src/c` / `src/cpp` (native) has no effect until you re-run `pixi run install-dev`. Do not assume a Python-only edit is live.

`install-dev` sets `XLA_FFI_INCLUDE_DIR` from the installed JAX so the C++ FFI handlers compile. If JAX/XLA-FFI headers are missing at build time, the module still builds but JAX integration silently falls back to slower Python callbacks (CMake prints a warning). To get the fast path, JAX must be importable when building.

The root `Makefile` is a standalone one-off compile of an experimental file (`jax_graph_method_pmf.cpp`) and is not part of the normal build.

## Tests

**Suite gate and seeding (phase 0a):** run the suite memory-capped, one
process per file, with `scripts/gate/run_suite.sh --out <dir outside any
worktree>`, and compare runs with `scripts/gate/compare.py`; see
`scripts/README.md`. Test seeding is in `tests/pytest/_seeding_plugin.py`
(on by default; `PHASIC_TEST_SEEDING=0` turns it off). On macOS no memory rlimit applies, so runcap's RSS
watchdog is the only cap there.

**Where gates run (since 2026-12, OI-155):** on the SLURM cluster, as jobs,
with `scripts/gate/slurm/gate_submit.sh` and `gate_collect.sh` (commands and
the standard configuration in `scripts/README.md`). The session itself runs in
a walls box on a compute node; every build, test, probe and gate is a job
submitted through the box's `sbatch`, sized to what it needs (2 CPUs and a few
GB per shard, never whole nodes), with `--mem` on the job and runcap inside it.
Nothing heavy runs in the session process. A gate includes the scale tier
(`tests/pytest/test_scale_*.py`, skipped unless `PHASIC_SCALE_TESTS=1`):
likelihood and gradient checks at 19k-278k vertices and pinned memory limits.
The local `run_suite.sh` gate still works on a laptop (one heavy run at a time
there).

```bash
pixi run test                                        # full suite (also converts tutorial notebooks to scripts first)
pixi run pytest tests/pytest/                        # pytest only
pixi run pytest tests/pytest/test_svgd.py -v         # single file
pixi run pytest tests/pytest/ -k "weight_formula"    # by name pattern
```

Tests live in `tests/pytest/` (`test_*.py`). A global `--timeout=600` is set in `pyproject.toml` as a hang-safety net; the slow SVGD accuracy tests legitimately take ~150–300s. Output is captured with `--capture=tee-sys` (printed *and* captured). Native C/C++ tests are in `tests/cpp/`.

## Refactor gates, fixtures and baselines (phase 1, 2026-12)

Plan and findings: `plans-and-findings/core-ssot-p1-inventory-gates-plan.md`
(rules §4.0, decisions §5, records §9).

- **Frozen fixtures** in `tests/pytest/data/`: `golden_elimination`,
  `golden_p2`, `golden_p3`, `golden_p3_exceptions` (the C++ throw-site
  census), `golden_p4`, `routing_gate`, `refusal_matrix`, `api_pins`,
  `fd_domain_steps_golden`, `discretize_pins` (generators listed in
  `tests/pytest/_golden_registry.py`), plus `corpus_axes.json` (every weight
  mode x graph kind x rewards x exposure x route cell covered or waived,
  OI-065) and `graph_cache_keys.json`. Tests: `tests/pytest/test_gate_*.py`.
  The tests compare bitwise on the reference host (a cluster gen5 node,
  `_golden_env.is_reference_host()`) and fail there with "reference
  environment changed ...; regenerate" when the OS, compilers, Python/numpy/jaxlib
  or the pixi package list changed. On every other host they compare at a
  per-class tolerance (`DEFAULT_CLASSES` in `_golden_common.py`).
- **Regenerate** only as a gen5 cluster job (`--constraint gen5
  --cpus-per-task 4`): `scripts/fixtures/golden.py NAME` (refuses off the
  reference host), then `scripts/fixtures/mutation_check.py` and
  `scripts/fixtures/corpus_axes.py`. Each regeneration is a deliberate
  commit naming its cause, and any value that changes is listed for the
  user. A new C++ `throw` needs a rule and a trigger in
  `tests/pytest/_golden_p3_exceptions.py`, or the census test fails. After
  merging master into a phase branch, rerun `test_gate_*.py` before any
  dispatch.
- **Baselines** (D-3: interleaved before/after pairs on gen5 in
  non-exclusive jobs, median ratio, 5% rule; SVGD in the split form, N = 9
  per side): `scripts/bench/bench.py` and `compare.py`; records in
  `plans-and-findings/p1-batch2-records/bench/` (the families) and
  `p1-batch3-records/bench/` (codec latency `codec_latency.py`,
  `pmf_from_cpp` `cpp_latency.py`). A later phase rebuilds the phase-1 side
  from phase 1's merge commit.
- **Gate steps of every later phase** (master plan §4), besides the
  cluster suite gate:
  - `scripts/fixtures/refusal_matrix.py --compare`, as a cluster job;
  - `golden-ab.yml` A/B of the phase's base and tip, with the phase's
    `change` file under `tests/pytest/data/ab_exceptions/` (phases 2 on);
  - a `sanitizers.yml` dispatch on the phase branch (phases 3-14). ASan/UBSan
    and TSan fail on any report not in
    `scripts/sanitizers/known_findings.txt`. ASan also runs on the cluster:
    `scripts/sanitizers/build.sh asan TREE`, then `run.sh asan TREE OUT`;
  - the arm64 gate: a green `arm64-gates.yml` run, or a green
    `scripts/gate/arm64_laptop.sh` run of the same commit on the user's
    Mac (D-5 as amended 2026-12-23);
  - the memory-capped notebook execute-smoke (`scripts/nbsmoke.py`) on
    read-only copies.
- **Platforms** (README "Supported platforms"): Linux x86_64 and macOS
  arm64 tested; Linux aarch64 wheels built, untested; Windows wheels built,
  core API only.

## Architecture (layers, bottom to top)

The stack is four layers; a change in the domain logic usually touches Python only, but performance-critical elimination/FFI lives in C/C++.

1. **C core** — `src/c/`, public header `api/c/phasic.h`. Defines the fundamental graph structs (`ptd_graph`, `ptd_vertex`, `ptd_edge`) plus AVL-tree state lookup, hashing (`phasic_hash.c`), logging, and SCC machinery (`scc_synthetic.c`, `scc_compose.c` — the latter is OpenMP-parallel). Note: `phasic_symbolic.c` (symbolic elimination) is **obsolete and disabled** in the build — the trace-based approach replaced it.

2. **C++ layer** — `src/cpp/`, `api/cpp/`. `phasic::Graph` (`phasiccpp.cpp/.h`), SCC graph (`scc_graph.cpp/.h`), and the **parameterized subsystem** in `src/cpp/parameterized/` (`graph_builder*.cpp`, `ffi_handlers.cpp`) which implements the JAX XLA FFI fast path.

3. **pybind11 bindings** — `src/cpp/phasic_pybind.cpp`, compiled to the `phasic_pybind` extension. Exposes the C++ `Graph` as the Python base class `_Graph`.

4. **Python package** — `src/phasic/`. `__init__.py` (very large, ~13k lines) defines `class Graph(_Graph)`, the primary user-facing object; nearly all user-visible methods hang off it. Everything else in the directory is a supporting submodule.

### The central computation pattern: record the elimination once, replay it per θ

For a parameterized graph, the C core eliminates the graph ONCE with symbolic weights and records the arithmetic as a command tape over a memory arena (`ptd_precompute_reward_compute_graph`, `src/c/phasic.c`). After `update_weights(θ)`, expectation/moments/variance, sojourn times, the exact-gradient cores and the JAX FFI handlers (GraphBuilder) replay that tape instead of eliminating again. The tape is cached in memory per graph, optionally on disk (rev-3 files, mmap-loaded), and per strongly connected component for the C composer (`scc_compose.c`, used by `parallel_elimination` / `PHASIC_HIERAR_ELIMINATION`). JAX never sees the tape: its gradients come from finite differences or the C exact-gradient cores.

**Retired (2026-11-26 check):** the older Python trace pipeline (`trace_elimination.py` recorder and `evaluate_trace_jax` replay, `hierarchical_trace_cache.py` stitching, `trace_serialization.py`) is reachable only through the deprecated `Graph.compute_trace()`; its other call sites are commented out. It is scheduled for deletion (refactor plan `plans-and-findings/core-engine-ssot-plan.md`, decision R12', phase 2). Do not build on it.

### Hierarchical / SCC caching and distribution

For large graphs the graph is decomposed into strongly connected components; each SCC's elimination tape is computed in parallel and **hash-deduplicated**, then composed in topological order by the C composer (`scc_compose.c`; the SLURM per-SCC path is `distributed_scc.py`). The Python stitching in `hierarchical_trace_cache.py` belongs to the retired trace pipeline above. Parallelism runs via JAX vmap/pmap, OpenMP (C composer), or across SLURM nodes. Related: `graph_cache.py` / `trace_cache.py` (on-disk caches under `~/.phasic_cache/`), `cloud_cache.py` + `compute_repository.py` (IPFS-published trace registry), `srun_magic.py` / `cluster_configs.py` / `parallel_utils.py` (SLURM). The `test_slurm_*` and `test_scc_*` tests cover this.

### Inference & likelihood entry points

Parameter inference methods are `Graph` methods: `svgd()` (Stein Variational Gradient Descent — the primary method, implemented in `svgd.py` / configured by `svgd_config.py`), `mcmc.py`, `method_of_moments.py`, `probability_matching.py`. The `Graph.pmf_from_graph*` / `moments_from_graph` classmethods build **JAX-differentiable** likelihood callables (routing through `ffi_wrappers.py` and the trace machinery). `bffg.py` implements backward-forward-backward-Gibbs / importance-weighting on sampled paths.

### Parameterized edges & weight modes

Edges can carry coefficient vectors and be re-weighted per θ via `update_weights(theta)`. Weight modes: **linear** (dot product of edge coefficients with θ: `w = Σ c_k θ_k` — lengths must match), **log** (PRODUCT of edge coefficients with θ, computed in log-space for stability: `w = Π(c_k θ_k)` over ALL k, requiring every `c_k θ_k > 0` — this is NOT a dot product and NOT "θ on a log scale"; conflating the two produced a real bug, see the B3 log-weight-mode gradient below), or **callback/formula** (`weight_formula.py`, a small expression language over `t0..` = θ and `c0..` = full coefficients, allowing auxiliary data in coefficients beyond θ). `theta_dim` is the parameter dimension; for formula/callback modes it is resolved at inference time rather than at construction.

### State indexing

`state_indexing.py` provides `StateIndexer` / `Property` / `PropertySet`: a mixed-radix bijective mapping between flat integer state indices and structured lineage-property dicts, so population-genetics state spaces can be defined at runtime instead of via hard-coded structs.

### Configuration

`config.py` — explicit configuration with **no silent fallbacks**; features/backends must be enabled deliberately. Use `phasic.configure(...)` and `phasic.get_available_options()`. Note `OMP_NUM_THREADS` is auto-detected and set *at import time before the native module loads* (OpenMP reads it on library load); pre-set it in the shell to override. JAX is forced into 64-bit mode at import because the FFI requires F64 buffers. JAX-dependent symbols are lazily imported via the package-level `__getattr__`.

## Release workflow

Version lives in `pyproject.toml`. `pixi run bump [patch|minor|major]` bumps and commits; `pixi run release` tags and triggers conda/pypi builds; `pixi run version` chains test → docs → bump → release. Docs are Quarto/quartodoc (`pixi run docs`, `pixi run api`).

## Disabled paths / follow-ups

### `load_cpp_builder` — disabled until refactor phase 12 (phase 0d, D19)

`phasic.load_cpp_builder` and `phasic.phasic_pybind.load_cpp_builder` raise
`NotImplementedError` (one message: `_LOAD_CPP_BUILDER_DISABLED` in
`src/phasic/__init__.py`, `kLoadCppBuilderDisabled` in
`src/cpp/phasic_pybind.cpp`) before anything is read, written, compiled or
loaded. The route loaded `/tmp/ptd_builder_<hash>.so`, keyed on the source
text only, without compiling when the file existed, and shared graph structs
between two compiled copies of phasic (OI-089, OI-116). The old bodies are
kept below the raise; phase 12 rebuilds the route with a bytes hand-off. For
C++ models use `Graph.pmf_from_cpp`. Tests:
`tests/pytest/test_load_cpp_builder_disabled.py`; sub-plan
`plans-and-findings/core-ssot-p0d-load-cpp-builder-plan.md`.

### `Graph.pmf_from_graph_parameterized` — disabled, needs revival

The **builder-based** (`θ → Graph` *function*) likelihood API `Graph.pmf_from_graph_parameterized` (and its only helper `_create_jax_parameterized_wrapper`, both in `src/phasic/__init__.py`) is **disabled** — it raises `NotImplementedError`; the original implementation is preserved directly below the raise (now unreachable) for revival. It is **unused**: SVGD, the model-selection LRT (`model_selection.py`), and everything else route through the **graph-based** parameterized API (`pmf_from_graph` / `pmf_and_moments_from_graph`, which take a pre-built parameterized `Graph` whose edges carry coefficient vectors). It was also **broken** three ways:

- **bug 5a** — it never calls `_ensure_jax_active()`, so the module-level lazy `jax`/`jnp` are `None` → `AttributeError: 'NoneType' has no 'ShapeDtypeStruct'` (unless another JAX path activated them first).
- **bug 5b** — it hardcodes `jnp.float32` for the `pure_callback` result, but the FFI/native path returns/expects **F64** → `Wrong buffer dtype: expected F64 but got F32`.
- **F-001** — its `discrete=True` C wrapper still calls `g.normalize()` on the raw graph. For a native DPH that continuous normalize collapses the chain to a deterministic walk (and zeroes the gradient) — the same defect fixed as "bug 4" in `pmf_from_cpp` (which documents "NO normalize() here").

**Revival checklist:** (1) call `_ensure_jax_active()` at the top of the returned model fn (fix 5a); (2) declare the `pure_callback` result dtype as `times.dtype` / F64, not `jnp.float32` (fix 5b); (3) delete the `g.normalize()` in the discrete `compute_dph_pmf_from_arrays` wrapper, or reject row-sum > 1 (fix F-001, mirroring `pmf_from_cpp`); (4) un-skip and strengthen its tests in `tests/pytest/inference/test_jax_integration.py` (`TestPMFFromGraphParameterized`, `TestJAXGradients`, and `test_jit_parameterized` / `test_jit_with_grad` / `test_vmap_over_parameters` / `test_vmap_nested`, currently `@pytest.mark.skip`) so they assert **values** against a native oracle (they only checked `pmf.shape` before, which is why the normalize bug went unnoticed); add a discrete cross-path gate (`pmf_from_graph_parameterized` == `pmf_from_cpp` == FFI, vs a NegBinomial closed form) on a row-sum≠1 graph. Only worth doing if the builder-function style is actually wanted — otherwise the graph-based API fully covers it.

### B3 exact moment gradient (`exact_moment_grad`, now default `True`) — known gaps, flagged not fixed

`Graph.pmf_and_moments_from_graph`'s exact reverse-mode moment-vector adjoint
(continuous + discrete/was_dph for `weight_mode='linear'`; continuous only
for `weight_mode='log'`, added in the log-weight-mode batch,
`plans-and-findings/b3-log-weight-mode-plan.md`; continuous + ALIGNED-theta-dim only for
`weight_mode='formula'`, added by Batch B `c6cc38b9` 2026-08-14 — a
Wengert-list reverse-mode autodiff over the weight-formula tape; the
lazily-built decoupled formula class, C `param_length` ≠ model theta
dimension, statically declines to FD with a log, full decoupled support
being a ledgered follow-up in `plans-and-findings/b3-batchB-plan.md` v2 §A; and continuous
+ JAX-NATIVE-under-jit only for `weight_mode='callback'`, added by
Batch C `35a17364` 2026-08-14 — the pre-contraction binp exit + Python
`binp @ jax.grad(callback)` contraction, decoupled theta dimensions
FULLY supported there, non-JAX-native callbacks permanently FD — the
honest boundary for the arbitrary-Python escape hatch) defaults to
`True` as of commit `f89b5b2b`;
FD is used (and logged at INFO) only when out of scope or explicitly
requested. *(Update 2026-08-14, Batch A `798ddcaa`: 1-D `rewards` are now
supported by the exact path — `ptd_b3_moments_core` re-scales at every
stage of the moment chain (seed-only scaling is provably wrong for K≥2)
with the matching adjoint-side VJP; linear + log wrappers take
`(rewards, rewards_len)`. Two static declines are permanent and
INFO-logged: DISCRETE+rewards — the continuous→discrete moment correction
is REFUTED under reward weighting (needs U/P commutation, broken by
reward scaling; 2nd moments provably wrong) — and 2-D rewards on the 1-D
leaf (the multivariate wrapper's per-feature 1-D slices engage exact).
A direct 2-D-rewards call on the 1-D leaf fails in the FORWARD with a
shape-contract error — pre-existing, ledgered at Batch A's merge
review.)* Found via adversarial review of the default-flip (three
independent review passes tasked with refuting, not confirming); two real
bugs surfaced there were fixed (rewards silently ignored by the exact
Jacobian, commit `315ce9c8`; a gradient-norm-clip defect in `svgd_step` that
could crush healthy particles' gradients when a majority of a batch
diverges simultaneously, commit `839a6400`). A separate adversarial review
of the log-weight-mode PLAN (before any C was written) caught two more
would-be bugs pre-emptively (the private clone needed `update_weights(t,
log=True)`; `discretize()`+`log` does not always fail elsewhere, so the
was_dph/is_discrete exclusion is load-bearing, not defensive; since
2026-10-12 `discretize()` widens parameterized graphs and refuses log mode,
but a was_dph log graph can still be built by hand, so the exclusion
stays) — see
`plans-and-findings/b3-log-weight-mode-plan.md` D1. The following were flagged across these
reviews but judged lower-severity / out of scope for those passes:

- **Conditioning verdict (Deferred-4 Phase 0, CC-2, 2026-08-15,
  `plans-and-findings/b3-d4-sweep-findings.md`):** the moments-family exact gradients are
  verified NEVER silently wrong — a 64-point sweep against an
  exact-rational oracle (calibrated 1e-16-class) found zero GAP points;
  every decline is gate-driven, logged, and 3-4 decades EARLY on the
  swept fixtures (lifted-gate accuracy 1e-16..7e-14); in the large-θ
  regime FD is 30-100% wrong while the exact path stays correct with no
  gate involvement. Deferred 4 is PARKED by user decision (2026-08-15);
  the pin test is `inference/test_d4_conditioning_pin.py` (skips on
  non-MPFR builds). This verdict covers the MOMENTS family only — the
  sojourn family's gate evidence (Batch E: lifted answers 34-144% off
  at extreme θ ratios) is a separate function class and stands.
- **fwd/bwd inconsistency at rate-blowup.** When the primal hits the
  existing `_rate_blowup_penalty` (theta implies an uncomputable rate; the
  forward returns a fixed 0-moments penalty instead of the real PMF/moments),
  FD correctly differentiates through that penalty (its probes re-evaluate
  the same fail-soft forward, so the FD slope reflects the penalty), but the
  exact path has no equivalent guard — `ptd_moments_grad_theta` /
  `ptd_moments_grad_theta_dph` / `ptd_moments_grad_theta_log` just compute
  the true analytic Jacobian of the (never-computed) real moments, as if
  the penalty hadn't fired. No test currently exercises this combination
  (exact_moment_grad=True at a theta past the rate-blowup threshold).
- **Unguarded "slow band" in continuous PDF cost.** Between a "normal" rate
  and the much higher threshold where `_is_rate_blowup`/the native step-cap
  actually fires (~2.5e8, `src/phasic/__init__.py` `_RATE_BLOWUP_EXC`
  comment), the continuous PDF's uniformization cost scales with
  rate·granularity·Σt with no guard at all. The `svgd_step` gradient-norm
  clip (`_GRAD_NORM_CLIP_MULT`, `src/phasic/svgd.py`) makes a particle
  landing in this band far less likely (it damps the update that would
  fling a particle there) but does not structurally prevent it — a
  different model/regularization/seed could still land a particle in the
  slow band and pay the cost every iteration thereafter.
- **`Graph.moments_from_graph` and `Graph.method_of_moments` are entirely
  separate FD-only code paths**, untouched by the exact-grad work.
  `moments_from_graph` has its own `custom_vjp` with an unconditional
  central-difference backward (`src/phasic/__init__.py`, no
  `exact_moment_grad` param, no logging). *(Update 2026-08-13, Batch D
  Tier-1 `164e2758`: its vmap CRASH is fixed — the ctypes callback now
  handles 2-D batches and rejects ndim>2 loudly — but the backward remains
  FD-only. Same batch: `Graph.svgd(exact_moment_grad=...)` now exists —
  forwarded on the no-rewards moments leaf only; every other leaf rejects
  an explicit value via svgd_config rule R29, so it can never be silently
  inert. Update 2026-08-14, Batch A: the 1-D-rewards svgd leaf now ALSO
  forwards it (R29's 1-D arm relaxed; the 2-D/multivariate leaf forwards
  too since Batch G.2, `f73d0650`). One documented exception to "never silently inert": an
  effectively-discrete model + 1-D rewards + explicit value is accepted
  but permanently FD (the refuted discrete correction) — R29 polices
  leaf routing only, matching the non-JAX-native-callback precedent on
  leaf 5 (formula is COVERED since Batch B, callback since Batch C for
  JAX-native callbacks, bar each mode's own static declines);
  the Batch A G4 disposition, reversible by an additive reject arm.)* `method_of_moments.py` hands its
  model to `scipy.optimize.least_squares` with no `jac=`, so scipy computes
  its own internal FD Jacobian, independent of `exact_moment_grad`, with no
  visibility either way.
- **`pmf_and_moments_from_graph_multivariate` has no `exact_moment_grad`
  passthrough kwarg.** It composes correctly via per-feature calls to
  `pmf_and_moments_from_graph` (so it inherits the default-on exact path and
  its logging automatically), but a caller cannot force FD directly through
  this entry point — only by editing the underlying 1-D model construction.
- **Reverse-tape skeleton duplication** (flagged during the log-weight-mode
  batch, `plans-and-findings/b3-log-weight-mode-plan.md`). `ptd_moments_grad_theta` (linear),
  `ptd_moments_grad_theta_dph` (discrete/was_dph), and
  `ptd_moments_grad_theta_log` (log) in `src/c/phasic.c` are three
  near-identical (~150 line) copies of the same stage-0 (forward moment
  chain + MPFR gate) / stage-1 (reverse chain) / stage-2 (param-tape
  reverse) skeleton — only the per-edge contraction step differs. A bug
  (the coefficient-length-0 tape-input skip) already had to be fixed
  identically in two copies during the discrete batch. An adversarial
  review of the log-mode plan argued for extracting the shared core into
  one static helper (verifiable via re-running the three existing gates —
  `dr_moments_jac_gate.py`, `dr_mpfr_gate_test.py`,
  `dr_dph_moments_jac_gate.py`, `dr_log_mode_moments_jac_gate.py` — as a
  value-identical check) before any further weight-mode variant is added.
  Deliberately NOT done unilaterally: this repo has an explicit, repeatedly
  stated preference for purely additive changes
  ([[feedback_no_modify_existing]]), and refactoring shipped, gate-verified
  functions is exactly the kind of change that preference means asking
  about first. Worth doing before a 4th variant (`'formula'`) is attempted.
  **RESOLVED 2026-08-13 (Batch 0, merge `d2cca7ab`, user-authorized via the
  signed-off master plan):** the shared stage-0/1/2 core now exists as
  `ptd_b3_moments_core` (enum-dispatched contraction; the three public
  functions are thin wrappers owning ptape/off); per-conversion
  byte-identity gates + full-suite ledger match verified. The linear
  wrapper now also declines on `was_dph` graphs (previously
  Python-routing-only safety; micro-gate
  `experiments/dr_batch0_m4_wasdph_gate.py`).
  **SYNTHETIC-SCC DECLINE (2026-08-16, D1-E2 guard micro-batch):**
  `ptd_b3_moments_core` now declines at its FIRST statement — with a
  `PTD_LOG_WARNING`, visible at the default log level — whenever
  `graph->synthetic` is set, i.e. on graphs originating from
  `ptd_scc_build_synthetic_graph`. Those carry PLACEHOLDER
  coefficients on their Type-A/phantom edges, and contracting them as
  real `dw/dtheta` returned a full-size *plausible-but-wrong* Jacobian
  (measured `[-1.0, 0.0]` on the de-risk fixture). The marker is set
  at creation, propagated by `ptd_clone_graph` (load-bearing — the
  Python exact path computes on a private `graph.clone()`), and
  re-applied by `distributed_scc.deserialize_scc_synth` (the SLURM
  per-SCC worker round-trip); it is NOT serialized, so a bare
  `Graph(synth).serialize()` → `from_serialized` round-trip is a
  documented residual. Honest limit: the FD fallback differentiates
  the same placeholder forward, so the NUMBERS a Python caller gets
  are ~unchanged (5.6e-10) — the guard's value is an honest C/pybind
  surface plus protection for the future two-level adjoint. Tests:
  `tests/pytest/test_synthetic_scc_guard.py`; record
  `plans-and-findings/b3-d1-e2-guard-plan.md`.

None of these are regressions from the default flip (the multivariate/
moments_from_graph/method_of_moments gaps predate it and were never in
scope; the rate-blowup and slow-band gaps are pre-existing robustness edges
that the clip merely makes less likely to hit). Worth a dedicated follow-up
pass: de-risk each fix independently (as with the two bugs already found),
and put every plan and every fix through adversarial review before
merging — the two real defects fixed this session were both found by
review, not by the original implementation or its own tests.

### B3 joint-index exact sojourn gradient (`exact_grad`, default `False`) — known gaps, flagged not fixed

`Graph.pmf_from_graph_joint_index`'s `exact_grad` kwarg (new C function
`ptd_sojourn_grad_theta_subset`, `src/c/phasic.c`; see
`plans-and-findings/b3-joint-index-plan.md` for the full derivation) is the first B3
exact-gradient kwarg in this codebase to default to **`False`**, not
`True`. Reason: it uses forward-mode (cost scales with `theta_dim` `P`,
unlike every other B3 gradient function here, which is reverse-mode and
`P`-independent), and under SVGD's actual `vmap(grad(loss))(particles)`
usage the internal `jax.lax.cond` used to skip finite differences when the
exact path succeeds cannot skip anything — JAX/XLA computes both branches
of a `cond` whenever its predicate is batched, which it always is here —
so `exact_grad=True` currently costs FD **plus** the exact computation on
every call under `vmap`, a net regression at this model's typical native
`P`=2 (found via adversarial review of the implemented fix, not the
original plan review). The wiring itself is correct and available as an
explicit opt-in for richer (`P`≳10-20) models. Follow-ups flagged during
that same review, judged lower-severity / out of scope for it:

- **The `lax.cond`/`vmap` composition redesign: DONE (Batch F, merged
  `eaf86e82`, 2026-08-13).** The wiring now uses a construction-time probe
  (`theta=ones` over `union(all_terminal, [0])`) latched into a plain
  Python bool: committed models never trace the FD branch (verified by a
  vmap-wrapped call-counting spy), probe failure = whole-model FD (logged,
  cause-split), and a committed per-theta decline RAISES a multi-cause
  diagnostic `RuntimeError` (the user-decided failure mode; legibility
  under `vmap(jit(grad))`/`jit(vmap(grad))` proven by
  `dr_batchF_jit_raise_derisk.py`). `exact_grad=False` remains
  byte-identical. **The default stays `False` — USER-DECIDED 2026-08-13
  (post-Batch-F): the FD-favoured cost at this model's typical P=2 plus
  the hard-stop raise semantics of the committed path make opt-in the
  right default; the trade-off is documented in the `exact_grad`
  docstring** (decision recorded in `plans-and-findings/b3-batchF-plan.md`'s merge review,
  item 1). Also documented there: the
  batched forward sojourn FFI silently NaN-fills out-of-range indices (a
  pre-existing gap); the backward callback's bounds check is the live
  defense under vmap, with its own test.
- **The offset-tape conversion (`ptd_pcg_convert_to_offset`) is not
  itself cached.** `ptd_sojourn_grad_theta_subset` reuses the graph-level
  RAW parameterized tape cache (`ptd_precompute_reward_compute_graph`),
  fixing the catastrophic `O(n^3)`-rebuild-per-call risk the original plan
  worried about, but the `O(commands)` conversion to offset form still
  happens fresh on every call (the Stage-A2 on-disk cache that would avoid
  this is off by default). A size guard (`L > 5e7` declines to FD) and
  NULL-checked allocations were added as a safety net. *(Update
  2026-08-13, Batch H merge `ecd708fc`: MEASURED and caching DECLINED
  with evidence — the whole adjoint call containing the conversion is
  1.0-1.3% of the FD backward it replaces, stable across a 37× size
  range; master plan §16b item 3 closed.)*
- **Synthetic SCC graphs are DECLINED (2026-08-16, D1-E2 guard).**
  `ptd_b3_sojourn_grad_core` declines at its first statement (WARNING,
  default-visible) when `graph->synthetic` is set — covering BOTH
  `ptd_sojourn_grad_theta_subset` and `..._nogate`, gate-skipping or
  not. Same rationale/marker mechanics as the moments family above.
- **The `was_dph`/discrete/was_dph quotient-rule combination remains
  deferred** (native DPH, `is_discrete=True`/`was_dph=False`, IS
  supported — only `was_dph=True`, i.e. `Graph.discretize()`, is excluded),
  as is `weight_mode` in `{'formula', 'callback'}`. *(Update 2026-08-14,
  Batch E merge `c475a78c`: `observed_indices` BAKED/dedup mode is now
  SUPPORTED — the backward scatter-adds the cotangent to unique
  granularity and reuses the quotient rule at the static index set; the
  probe covers the exact baked union, so probe set == call set. Public
  `Graph.svgd(exact_grad=...)` reaches it on CONTINUOUS jpgs (rule R31
  rejects the discrete default with a rebuild message). NEW model kwarg
  `exact_grad_decline={'raise','fd'}`: the svgd entry forwards `'fd'` —
  a conditioning-gate-declined particle gets a host-side FD gradient +
  WARNING instead of killing the cloud (user decision 2026-08-14); the
  model-level default keeps the hard-raise contract.)*
- **The MPFR-conditioning decline's rationale doesn't actually transfer**
  from `ptd_moments_grad_theta`'s gate (which protects against a genuine
  primal/gradient MPFR-representation mismatch that has no counterpart
  here — `ptd_expected_sojourn_time_subset` has no MPFR path at all) — the
  gate is a pure, build-dependent (inert without `HAVE_MPFR`) conservatism
  knob here, not a correctness necessity. *(Update 2026-08-13, Batch H
  merge: the comment is CORRECTED in situ, and the conservatism claim is
  now QUANTIFIED — the gate declines 100% of realistic coalescent-scale
  calls (real handoffs span ~1e148, past any threshold below ~1e300)
  while its lifted answers match an fp64 oracle to ~1e-13. Batch H's
  `exact_final_grad` path uses the new additive
  `ptd_sojourn_grad_theta_subset_nogate` / `skip_condition_gate=True` to
  bypass it, user-decided; the default/joint-index path keeps the gate.)*
- **No test fixture exercises a trap/deficit-sink vertex** (an infinite
  primal sojourn value), so the `0*inf=0`-per-summand tangent guard fix
  (itself already applied — see the plan) is untested end-to-end and its
  real decline rate on production coalescent joint-prob graphs (which do
  have such vertices) is unmeasured. *(Narrowed 2026-08-13: Batch H's
  micro-gate (c) probes a manually-built trap cycle — the adjoint
  declines with the gate skipped — but the pytest suite still has no
  trap fixture; gap remains open.)*

### Batch H (merged `ecd708fc`, 2026-08-13) — exact FINAL-epoch gradient for daisy-chain SVGD

`Graph._daisy_chain_svgd_model(exact_final_grad=False)` (public via
`Graph.svgd(exact_final_grad=...)` since Batch G.1, merged `0c052cfe`
2026-08-13 — rule R30 in `svgd_config.py` scopes the kwarg to the epoch
leaf and rejects any explicit value elsewhere, incl. config-level
`final_read='stopprob'` and non-linear-weight-mode pre-emption via a
combined-form snapshot; the R9 exposure rule gained a kind-aware
joint_stop_prob arm closing its classifier hole. Batch D.3 — svgd
plumbing of the joint-index `exact_grad` to an exposure leaf — was
CLOSED by user decision: shipped rule R9 makes that leaf unreachable by
design, and the epoch route `svgd(obs, exposure=..., epoch_starts=
[0.0], exact_final_grad=True)` delivers the same user value with
batched exposure and fully-exact gradients): when True, the final
epoch's theta slots get an EXACT gradient — the r_v product-rule term
(r_v is theta-dependent) plus the C sojourn adjoint with the
conditioning gate skipped, evaluated at the handoff extracted by pybind
replication of the fused FFI chain (validated to 2.2e-16) — while
earlier epochs' slots keep the unchanged full-chain FD. Requires
`final_read='sojourn'` + `weight_mode='linear'` (loud `ValueError`
otherwise); a residual C decline RAISES (no FD fallback once opted in);
`mass==0` handoff returns the linear-limit zero block (production's
forward NaN-fills there, pre-existing). Exposure supported (per-unique
blocks; the chain rule scales ONLY the `exposure_param_index` column by
alpha_u). Measured: final-epoch gradient components 3.6e5-5.0e5× more
accurate than FD at ~7.4% of the FD backward's cost (net speedup —
removes 2·P FFI calls). Full record: `plans-and-findings/b3-batchH-plan.md` (v3.1 + merge
review), `plans-and-findings/b3-batchH-findings.md`. Known gaps: no pytest trap fixture;
no exposure+tied combination test; subnormal-mass handoffs decline→raise
(by decision, micro-gate (d)).
