# Refactor phase 0b (determinism, R14): Batch 0 findings

Plan: [core-ssot-p0b-determinism-plan.md](core-ssot-p0b-determinism-plan.md)
v2.1 (signed off 2026-12-02, all decisions as recommended). Batch 0 runs on
branch `derisk/p0b-determinism` (worktree
`/Users/kmt/phasic/.claude/worktrees/p0b-derisk`), which is never merged.

Labels: R14 = the approved exception "address order → index order"; OI-022 /
OI-023 / OI-015 = the non-reproducibility items 0b closes; OI-128 / OI-132 =
the Linux 1-ulp items (D-3: phase 1); OI-138 = the broken duplicate-edge check
(D-9 (b): fixed here); "base" = the library at the base commit.

**Status: Batches 0-3 done; review fix (iterative SCC search) gated; merge pending (2026-12-05).** Source line numbers cite the base
commit `7be49b8f` unless stated otherwise.

## 0. Setup

- **Base commit B = master `7be49b8f`.** CI on it is green (native-tests run
  46886818386, push: CTest, FFI-vs-pybind gates, suite shards 1-5, aggregate).
  It differs from the plan's base `09fc5d84` only by the plan and its
  evidence (no change under `src/`, `tests/`, `scripts/`), so no rebase or
  re-baseline was needed. The plan branch was fast-forwarded to it.
- Worktrees: `p0b-base` (detached at B), `p0b-derisk`
  (`derisk/p0b-determinism`), `p0b-determinism` (plan branch). Each has its
  own pixi environment; `install-dev` did not rewrite `pyproject.toml` or
  `pixi.lock` (git status clean after it).

## 0.1 Base baseline

- **Suite:** `run_suite.sh --out /Users/kmt/phasic/.gate_base_p0b` from
  `p0b-base` (`PHASIC_SOURCE_DIR` = the base worktree, under `caffeinate
  -i`): 79 min, 207 files. Provenance clean: commit `7be49b8f`, tree diff
  clean, installed package `sha256:e892eed43d6ebb6a` unchanged from start to
  end. 203 files exit 0; `test_mcmc.py`, `test_svgd.py`,
  `test_trace_recording.py` exit 5 (no tests; allowed);
  `inference/test_jax_integration.py` exit 1 (9 failed, 7 passed, 10
  skipped): pre-existing on base.
- **Native CTest** (the CI step's commands, without coverage): `test_cpp`
  passes; **`test_c` FAILS on macOS on the base build** (it passes in Linux
  CI). lldb: the failing assertion is in `test_pmf`
  (`tests/cpp/tester.cpp`; the file's own `assert` exits 1 silently,
  `:26-30`). `test_pmf` compares the exact DPH pmf against 100 000 draws of
  `ptd_dph_random_sample` seeded with `srand(1234)` at tolerance 0.001; the
  sampling standard error is ~0.0015, and macOS `rand()` is a different
  generator from glibc's, so this is a platform-RNG fragility of the test,
  not a library defect. It does not reach the four R14 functions (DPH pmf
  stepping and DPH sampling). New open item for Batch 3 (not registered
  before). The 0b criterion for CTest: the prototype fails the same
  assertion and nothing else.
- **Base instrumentation.** After the baseline, the de-risk counter and
  tape-length accessor (no fix) were applied to the base worktree as an
  uncommitted patch and rebuilt
  (`experiments/core_ssot/p0b/base_instrumentation.patch`), so the census
  has rule (ii) and tape lengths on both sides. Numerically inert.

## 0.2 Harness, self-test and gate against the base library (macOS)

### Harness changes found necessary

1. **A perturbation round must free blocks.** The plan's `perturb` (from
   `probe_p0b_facts.py`) frees half its blocks only with probability 1/2.
   Measured: after a round without frees, a fixed sequence of 200
   `malloc(48)` lands in fresh, monotone memory (98% of consecutive pairs in
   allocation order, same as a no-op). `perturb` now frees a random 30-70%
   of its kept blocks, shuffled, every round.
2. **The self-test cannot use exact permutation equality.** On macOS even a
   no-op round changes the rank order of the 200 blocks against the first
   round (11 of 11 rounds, slab-boundary jumps). The self-test instead counts
   a round as SCRAMBLED when more than 25% of consecutive pairs have
   decreasing addresses. Measured over 10 seeds, K = 12 rounds: real
   perturbation 8-12 scrambled rounds, no-op 0 (no-op rounds measure
   0.02-0.13). Threshold M = 6 of 12.

### Positive control (base build, macOS)

Gate `tests/pytest/test_gate_r14_determinism.py`, K = 12 perturbed builds per
case, run with SEEDS = 0..4 (the committed gate uses seeds 0, 1):

| case | base result |
|---|---|
| constant acyclic / cyclic, plain and `dyn_ordering` (expectation, variance, moments(3), expectation(r), expected_sojourn_time) | FAIL 5 of 5 seeds (12 of 12 patterns) |
| continuous reward transform: edge order, weights, serialize, read-outs, seeded sample | FAIL 5 of 5 |
| discrete reward transform (`reward_transform_discrete`): same five | FAIL 5 of 5 |
| MPFR legacy (`PHASIC_USE_MPFR_LEGACY=1`, `PHASIC_FORCE_MPFR=1`), cyclic | FAIL 5 of 5 |
| FFI `pmf_and_moments_from_graph` 1-D and 2-D rewards, forward and eager FD gradient | FAIL 5 of 5 |
| discretized constant `expectation_discrete(rewards)` (N = 22, K = 32) | FAIL 10 of 10 (2-3 patterns); at N = 14, K = 12 only ~4 of 5 seeds, so tuned up |
| continuous transform edges ordered by target index | FAIL (e.g. vertex 5: [9, 8, 11]) |
| duplicate edges, NON-adjacent, `add_edge` and callback | FAIL (no exception: OI-138) |
| duplicate edges, adjacent | pass (already raised on base) |
| two fresh subprocesses agree | FAIL (different digests) |
| controls: parameterized read-outs; FFI without rewards; discretized pdf/cdf at jumps 12-19 | pass 5 of 5 |
| self-test (3 seeds) + global-RNG isolation | pass |

**Dropped from the gate:** MPFR legacy on the ACYCLIC model: one pattern on
the base build at every size tried (N = 14, 18, 22; 3 seeds each), so it
cannot serve as a positive control. Covered by the census (cell C09).

**Evidence correction (plan §2.2/§2.3).** The plan's evidence that the
discretized `pdf` is order-invariant (`probe_p0b_facts.py`, "1 of 16") read
`pdf(1..5)`, where the 14-lineage model has NO mass (all exactly 0.0; the
mass lies at jumps 13-19). Re-measured at jumps 12-19 (pdf and cdf), 5 seeds,
K = 12: one pattern. So the conclusion stands (the discretized pdf does not
depend on address order on macOS, hence OI-128 is probably not an
address-order effect), but on the new evidence, not the old.

**Sample sites.** `scripts/list_sample_sites.py`: 0 problems. Re-checked by
hand: the tests that call both `reward_transform` and a sampler
(`test_reward_validation`, `test_discrete_row_sum`,
`test_notebook_model_recovery`) sample from the ORIGINAL graph, with
`sample(n, rewards=...)` at most; that scales waiting times
(`src/c/phasic.c:12217-12219`) and never reward-transforms. So
`reward_sample_sites.txt` stays empty for existing tests; the new gate's
sites go into it in Batch 2.

### 0.2b Linux positive control

Committed test-only on `derisk/p0b-determinism` at `57905ee6` (no library
change). Dispatch is the user's (plan §6.1); `rerun` mode passes each node id
straight to pytest (`scripts/gate/sweep.py:89-92`), so file paths work:

```
git push origin derisk/p0b-determinism   # at 57905ee6 or later test-only commit
gh workflow run native-tests.yml --ref derisk/p0b-determinism -f mode=rerun \
  -f nodeids="tests/pytest/test_gate_r14_determinism.py tests/pytest/test_heap_perturb_selftest.py" -f reps=1
```

Note: the branch tip has moved on (prototype commits); to dispatch the
test-only state, push `57905ee6` to a separate ref, e.g.
`git push origin 57905ee6:refs/heads/derisk/p0b-pc-linux` and dispatch with
`--ref derisk/p0b-pc-linux`. Result: see "0.2b Linux positive control" below
(dispatched as `derisk/p0b-harness`, run 47176504772).

## 0.3 Prototype

Commits on `derisk/p0b-determinism`: `d5f321f2` (the change, `src/c/phasic.c`
only) and `8a49d990` (DE-RISK-ONLY instrumentation: exported
`ptd_dbg_r14_calls[4]` entry counters, pybind `Graph._dbg_r14_tape_length`).

Deviations from plan §4, both small:
- The three helpers moved to just before `ptd_validate_graph` (not after
  `struct arr_p`), because D-9 (b) makes validation use them too.
- `ptd_validate_graph`: besides the index sort, the now-dead `edges_buffer`
  (allocated, reallocated and freed, read by nothing once the address sort
  was gone) is removed.
- The new `malloc` of the key array is unchecked, exactly as in the
  precedent (`ptd_edge_order_key` arrays in the parameterized builders) and
  the surrounding `calloc`s.

### Prototype results (macOS)

- Built cleanly (`pixi run install-dev`, no compiler warning from
  `phasic.c`; `pyproject.toml` / `pixi.lock` untouched).
- Gate + self-test: 56 of 56 pass (seeds 0, 1); 125 of 125 with seeds 0..4;
  125 of 125 again under `MallocScribble=1 MallocPreScribble=1`.
- **Call counter settles plan §2.3** (entries [reward transform, plain,
  dyn, mpfr]):

  | computation | calls |
  |---|---|
  | discretized `pdf` / `cdf`, jumps 12-19 | [0, 0, 0, 0] |
  | discretized `expectation_discrete(rewards)` | [0, 1, 0, 0] |
  | `dc_exp` gradient, eager and jit(vmap) (OI-132's model) | [0, 0, 0, 0] |
  | `pfg_wasdph` gradient | [0, 0, 0, 0] |

  So neither OI-128's discretized pdf nor OI-132's gradient can be changed
  by 0b: both are not address-order effects, and D-3 (a) (both to phase 1)
  stands. The discretize pins' `expected_aux_visits` field
  (`expectation_discrete`) does reach the plain builder, so it is expected
  to move (re-record, D-2).

The instrumentation is also applied (without the fix) to the base worktree
after the base suite baseline, so that the census has the counter and the
tape-length accessor on both sides. It is numerically inert (an atomic
counter increment and a read-only accessor).

## 0.4 Census corpus (fixed BEFORE the census runs)

Script: `experiments/core_ssot/p0b/census.py` (+ `census_compare.py`). Axes
(master plan §4): weight mode × graph kind × rewards × exposure × route.

### Cells

| cell | weight mode | kind | rewards | exposure | route | read-outs |
|---|---|---|---|---|---|---|
| C01 | constant | continuous, acyclic (43 v) | none, 1-D, 2-D | none | plain | expectation, variance, moments(1..4), expected_sojourn_time, pdf, cdf, seeded sample, serialize, tape length, expectation(r), variance(r), moments(2, r), covariance(r1, r2) |
| C02 | constant | continuous, cyclic (90 v) | none, 1-D, 2-D | none | plain | as C01 |
| C03 / C04 | constant | continuous acyclic / cyclic | none, 1-D, 2-D | none | `dyn_ordering` | as C01 |
| C05 / C06 | constant | continuous acyclic / cyclic | 1-D | none | `reward_transform` | structure (vertex set, edge multiset, order, weights), serialize, expectation, variance, pdf, seeded sample |
| C07 | constant | continuous, cyclic (560 v) | none | none | SCC env (`PHASIC_HIERAR_ELIMINATION=1`: parallel sojourn replay) | expected_sojourn_time, expectation |
| C08 | constant | continuous | none, 1-D | none | MPFR-A (forced) | expectation, variance, expectation(r) |
| C09 | constant | continuous | none, 1-D | none | MPFR legacy (forced) | as C08 |
| C10 | constant | native DPH | none, 1-D | none | plain + `reward_transform_discrete` | pdf_discrete, expectation_discrete(r), variance_discrete(r), expectation, tape length; transform structure, serialize, pdf_discrete, expectation, seeded sample |
| C11 | constant | was_dph (`discretize`) | aux rewards | none | plain | expectation_discrete, variance_discrete, pdf, cdf, serialize, tape length |
| P01 | linear | continuous, acyclic + cyclic | none, 1-D | none | plain, SCC (composer) | expectation, variance, expectation(r), sojourn, pdf, parameterized tape BYTES |
| F01-F21 | linear / log / formula / callback | continuous, native DPH, was_dph, joint, epoch | none, 1-D, 2-D | none, exposure (F19) | plain; JIT `moments_from_graph` (F14), JIT `pmf_from_cpp` (F15) | the Plan A FD-golden cells (`tests/pytest/_fd_golden_cells.py`): forward + eager FD gradient |
| B-{linear, formula, callback}-{none, 1D, 2D} | as named | continuous (coalescent 43 v) | as named | none | plain | `pmf_and_moments_from_graph` (multivariate for 2-D): forward + FD gradient |
| F22 | linear | native DPH | 1-D (integer) | none | plain | pam forward + FD gradient |
| F23 / F24 | log | continuous | 1-D / 2-D | none | plain | forward + FD gradient |
| F25 / F26 | formula / callback | native DPH | none | none | plain | `pmf_from_graph` forward + FD gradient |
| F27 / F28 | formula / callback | was_dph (`discretize(1.0)`) | none | none | plain | `pmf_from_graph` forward + FD gradient |
| S01 | linear | continuous | 1-D | none | SVGD (12 particles, 25 iterations, fixed learning rate 0.01) | particles and mean |
| D01 | constant | continuous, cyclic 5 v | none | none | plain, `dyn_ordering` | OI-138 graphs: duplicate A->B adjacent / non-adjacent × `add_edge` / callback |

K = 8 perturbed instances per read-out on each side.

### Waived combinations

| combination | reason |
|---|---|
| log × {native DPH, was_dph} | refused by design: `discretize()` refuses log mode; the exact paths exclude was_dph log graphs (CLAUDE.md) |
| 2-D rewards × {native DPH, was_dph} | the multivariate entry composes per-feature 1-D calls (CLAUDE.md, B3 notes), so it reaches the same per-theta transform as F22 |
| rewards × {joint, epoch} | no reward-vector input on these leaves; rewards are part of the joint graph's structure |
| exposure × {continuous, DPH, was_dph, joint} | rejected by svgd rule R9 (exposure only on the epoch leaf; CLAUDE.md Batch H notes); covered by F19 |
| SCC route × rewards | the composer is skipped when `rewards != NULL` (`src/c/phasic.c:10077`), so these equal the plain cells |
| SCC route × {log, formula, callback} | the composer reads the graph's LIVE weights, independent of weight mode (`src/c/phasic.c:10078-10084`); covered by P01's linear SCC read-out |
| SCC route × {DPH, was_dph, joint, epoch} | the env switch is read only in `ptd_expected_waiting_time` and the sojourn replay (`src/c/phasic.c:10072`, `:12111`; grep of `src/c`), which C07 and P01 cover (no reader in `src/cpp` or `api`; grep) |
| constant × {joint, epoch} | joint and epoch graphs are parameterized by construction |

### 0.4 Census result (base `7be49b8f`+instrumentation vs prototype `d5f321f2`+instrumentation)

Runs: `census.py --k 8` per side, each with its own environment and
`PHASIC_SOURCE_DIR` (results in `/Users/kmt/phasic/.gate_p0b_census/`; the
full table is `experiments/core_ssot/p0b/census_compare_b0.md`). 79 s / 83 s,
peak RSS 2.3 GB.

**Counts: 121 identical, 54 changed and attributed, 8 OI-138, 4 refused
identically on both sides, 0 unattributed, 0 controls changed.**

Three defects in my own comparison tooling were found and fixed before this
result (the first run reported 5 "unattributed"): the counter measured the
read but not the build (a reward transform runs in the build); seeded samples
of reward-transformed graphs were held to a numeric bound although they are a
listed change; the discrete transform's aux vertices share one state, so
per-(from, to) weight keys collided (now compared as sorted groups).

Required invariants: constant tape LENGTHS identical (C01-C04, C10, C11);
parameterized tape BYTES identical (P01, acyclic and cyclic); every
reward-transform vertex set and edge multiset identical; every control
identical (parameterized read-outs incl. the SCC composer, FFI and JIT routes
without rewards, uniformization and sampling of untransformed graphs,
serialize of untransformed graphs, discretized pdf/cdf, joint and epoch
leaves incl. `dc_exp`).

Magnitude table (changed outputs; "d/bound" is the fraction of the bound
(iii) used; every row is attributed by rule (i) AND rule (ii)):

| family | outputs that changed | largest change | largest d/bound |
|---|---|---|---|
| constant read-outs (expectation, variance, moments, sojourn, covariance; plain, dyn, MPFR-A, MPFR legacy, SCC parallel sojourn) | 30 | 10 ulp (sojourn, 560 v, HIERAR=1); otherwise <= 8 ulp | 0.16 |
| continuous reward transform | structure (order only), serialize, pdf, seeded sample | weights **0 ulp** (bit-identical; only the edge ORDER changes); pdf 1 ulp | 0.02 |
| discrete reward transform | structure, serialize, pdf_discrete, seeded sample, variance_discrete(r) | weights 8 ulp; pdf_discrete 4 ulp | 0.06 |
| FFI forward, 1-D / 2-D rewards (linear, formula, callback, log) | 5 | 2 ulp | 0.03 |
| FFI FD gradient, 1-D / 2-D rewards | 10 | 4.6e-8 relative (`pam_linear_rw`) | 0.50 (amplified bound: 2 x base spread) |
| SVGD fit, 1-D rewards, fixed learning rate | particles + mean | 6.5e-4 relative; base itself gave 8 different fits in 8 perturbed runs | 0.04 |

Unchanged although they run the four functions: the expectation of every
reward-transformed graph (C05, C06) and several constant read-outs; their
last bits happened to agree.

**OI-138 (D01), base → prototype:**

| graph (5-vertex cyclic, A->B listed twice) | base | prototype |
|---|---|---|
| `add_edge`, adjacent (± dyn) | raises "Multiple edges to the same vertex!" | raises (same) |
| `add_edge`, NON-adjacent | 1.33 (dyn: 1.84068); exact with the edges summed: see plan §2.5 | raises |
| callback, adjacent (± dyn) | raises | raises |
| callback, NON-adjacent (± dyn) | 1.09809 | raises |

**Refused identically on both sides (waivers by measurement):** F27 / F28,
formula and callback graphs through `discretize()`: "discretize() adds
coefficient slots, which is only defined for weight_mode='linear'". So
formula / callback × was_dph is not a reachable cell today.

### 0.5 Accuracy

`accuracy.py` (oracle: 50-digit mpmath dense solve; checked against phasic
to 0.1-2 ulp first). 5 models (acyclic and cyclic up to 136 vertices, one
with `dyn_ordering`) × 5 read-outs. **0 failures of 25.** The prototype gives
one value per read-out over 16 perturbed instances; its error is within the
base build's own range everywhere (largest: variance of coag10, 5.98 ulp vs
base median 1.98 / max 9.98). Table: `experiments/core_ssot/p0b/accuracy_b0.md`.

### 0.6 Benchmark

`bench.py` (one process per side, model and size, under runcap `--mb 8000`;
model built once, then 5 timed repetitions on fresh clones, median
reported; constant graphs, `expectation()` from scratch; `rt_coal` times
`reward_transform`; `ffi_rw` times the FFI forward with 1-D rewards after a
compile warm-up). Raw records: `experiments/core_ssot/p0b/bench_b0*.jsonl`.

| model | vertices | tape length (both) | base median s | prototype median s | ratio | peak RSS base / proto MB | expectation diff |
|---|---|---|---|---|---|---|---|
| coalescent N=43 | 63,262 | 853,537 | 0.2455 | 0.2418 | 0.985 | 661 / 510 | 0 ulp |
| coalescent N=50 | 204,227 | 3,181,452 | 0.8395 | 0.8307 | 0.989 | 1500 / 1539 | 3 ulp |
| two-island N=20 (cyclic) | 24,843 | 5,319,806 | 0.8293 | 0.8274 | 0.998 | 1190 / 1066 | 7 ulp |
| two-locus ARG N=9 (dense cyclic) | 22,653 | 4,717,684 | 0.7285 | 0.7698 | 1.057, rerun: **1.022** | 1067 / 933 | 8 ulp |
| two-locus ARG N=10 | 59,522 | 20,520,173 | 4.4431 | 4.3811 | 0.986 | 2484 / 2599 | 12 ulp |
| reward_transform, coalescent N=43 | 63,262 | n/a | 0.4985 | 0.4902 | 0.983 | 859 / 712 | (vertex count equal) |
| FFI forward, 1-D rewards, coalescent N=37 | 21,638 | n/a | 13.332 | 13.208 | 0.991 | 577 / 561 | bit-identical |

The first two-locus N=9 pair exceeded the 5% rule (1.057). It was rerun
three times per side, interleaved, 9 repetitions each: pooled median 0.7608
(base) vs 0.7779 (prototype), **2.2% slower**, consistent across the three
runs (minimum 2.6% slower); the first base run was unusually fast. Within
the 5% rule, so the fallback (caching the order key in `arr_c`) was not
tried. Every other model is 0.2-1.7% faster. Peak RSS is process-level
(includes build) and moves by -150 / +115 MB without a pattern.

Tape lengths are identical at every size (the change reorders summation,
it does not change what is eliminated). Expectation changes of 0-12 ulp at
22k-204k vertices are the D-1 last-bit consequence; at these sizes the
base build itself was not run under the heap harness, so they are not
compared against a base spread.

**Verdict: passes.**

### 0.6b Native CTest on the prototype

CI's commands without coverage (`cmake -S . -B <dir> -DPHASIC_BUILD_TESTS=ON`,
build `test_c test_cpp`, `ctest --output-on-failure`; build dir
`/Users/kmt/phasic/.gate_p0b_ctest_proto`). `test_cpp` passes; `test_c`
fails at the same assertion as base (lldb, breakpoint on `exit`: `exit` <-
`assert(bool)` <- `test_pmf()` <- `main`). Criterion met: the same failure
and nothing else.

### 0.7 Prototype suite gate

`run_suite.sh --out /Users/kmt/phasic/.gate_p0b_proto` from the derisk
worktree at `aa2ca6ba` (with `PHASIC_SOURCE_DIR` set to it; the prototype
carries the de-risk counter, numerically inert; the one dirty path was this
findings file), compared with `compare.py .gate_base_p0b .gate_p0b_proto
--new-file <gate> <self-test>`: **GATE PASS, no outcome change.**

- base 3369 passed / 9 failed / 77 skipped of 3455 (207 files);
  prototype 3425 / 9 / 77 of 3511 (209 files); the 56 new tests (R14 gate,
  self-test) all pass.
- The 9 failures are the same `test_jax_integration` tests on both sides
  (pre-existing).
- Test time 66.6 vs 65.7 min. The machine slept twice on battery during the
  run (pmset log, 16:51-17:22 local); `caffeinate -i` does not prevent
  that. No test timed out and none changed outcome, so it did not affect
  the result.
- **Candidate allow-change list: empty.** No existing test builds a
  duplicate-edge graph that starts raising (OI-138), and no bit pin in the
  macOS suite moved.
- Full output: `experiments/core_ssot/p0b/suite_compare_b0.txt`.

### 0.9 OI-015 (1-D-reward SVGD fit reproducibility)

`oi015.py` (census cell S01: coalescent 6, 1-D rewards, 12 particles, 25
iterations, fixed learning rate 0.01; digest over particles, mean and
history, 325 numbers). Per build: `fresh` twice (two processes), `inproc`
once (two fits in one process, heap perturbed before each). Log:
`experiments/core_ssot/p0b/oi015_b0.log`.

| build | fresh 1 | fresh 2 | in-process 1 | in-process 2 |
|---|---|---|---|---|
| base | 2cd0a93f | d51ff328 | 7b354365 | 84946c9e |
| prototype | 29e86e5d | 29e86e5d | 29e86e5d | 29e86e5d |

Base gives four different fits; the prototype gives one. **OI-015's
non-reproducibility was address order, and the fix removes it** for this
fit. The D-7 time box was not needed. OI-015 can close for the address-order
part (Batch 3 records it; no residual measured).

### 0.10 Notebook check for OI-138 (incomplete)

`nbsmoke.py --notebooks all` on the prototype only (no baseline), notebooks
from the derisk worktree (master's committed versions: nbsmoke refuses an
output directory under `--src`, and gate results live under
`/Users/kmt/phasic/.gate_*`, so the user's uncommitted notebook edits and the
untracked `mcmc` / `svgd-priors` notebooks are not covered). **Stopped by
Claude Code after 13 of 55 notebooks because the system was critically low on
memory** (not a failure of the run; not restarted). No notebook output
contains "Multiple edges to the same vertex". But 12 of the 13 stopped at an
early environment error before any model code ran (`rpy2`, `bitarray`,
graphviz `dot`, `phasic.set_theme`, a `NameError` in
`popgen/coalescent-derived`), so this is weak evidence.

## 0.10 Summary for the user (before Batch 1)

1. **Candidate allow-change list (macOS): empty.** Suite gate: no outcome
   change (0.7). Linux: see 0.8 below (no outcome change, no D-3 case).
2. **Census and D-1 consequences:** 0.4. Every change is a listed change
   and attributed; largest direct change 10 ulp; the continuous reward
   transform's weights are bit-identical (only edge order changes); the
   discrete transform's weights move up to 8 ulp; FFI rewarded forward
   <= 2 ulp, its FD gradient <= 4.6e-8 relative; the 1-D-reward SVGD fit
   moves 6.5e-4 relative (base itself gave 8 fits in 8 runs).
3. **OI-138 list (what starts raising under D-9 (b)):**
   - tests: none (suite gate, 3455 tests);
   - census models: only the purpose-built duplicate-edge cells D01
     (non-adjacent duplicates via `add_edge` and via callback); all other
     census models, incl. the notebook-derived ones, build unchanged;
   - notebooks: none in the D-8 scope (0.10b); scope limits listed there.
4. **D-3 Linux cases:** need the user's dispatches 0.2b and 0.8.
5. **Accuracy and benchmark failures: none** (0.5, 0.6). CTest: only the
   pre-existing macOS `test_pmf` failure (new OI, registered in Batch 3).
6. **OI-015** closes for the address-order part (0.9).

Re-plan notes for Batches 1-3: Batch 1 ships the harness and gate as tuned
here (0.2); Batch 2 has no bit pins to re-record on macOS; F27/F28
(formula/callback x was_dph) are refused by `discretize()` and are recorded
as a waiver, not a cell.

### 0.2b Linux positive control (run 47176504772, ref `derisk/p0b-harness` = `57905ee6`, base library)

Artifacts in `/Users/kmt/phasic/.gate_p0b_linux_02b/`. Rerun mode reports
the run "success" whatever the tests do; the outcomes are:

- self-test: 4 passed (scrambling detected on Linux for seeds 0, 1, 2);
- gate: 39 failed, 13 passed. As intended: every control passes
  (`param_readouts`, `discretized_pdf_cdf`, `ffi_norewards`), the adjacent
  duplicate-edge cases pass (base already detects those), and the rest fail.
- **Non-control cases that do NOT fail on Linux base (5):**
  `ffi_rw1_fd_grad` and `ffi_rw2_fd_grad` (seeds 0 and 1), and
  `discretized_expectation_discrete` seed 1 (seed 0 fails). Per §7 Batch
  0.2b they leave the gate's Linux expectations or are re-tuned in Batch 1.
  Recommendation: keep them in the gate (they must pass on the fixed build
  on every platform, which is what the gate asserts after the fix), and
  record that on Linux their positive control is carried by the census
  and by the other cases of the same route (`ffi_rw*_forward` fail on
  Linux base). A re-tune (larger K) is the alternative.

**Decision (user, 2026-12-03):** keep the 5 cases in the gate as they are
(recommendation above). On Linux their positive control is carried by the
`ffi_rw*_forward` cases of the same route and by the census.

### 0.8 Linux de-risk of the prototype (runs 47176550205 suite, 47177091829 rerun; ref `derisk/p0b-determinism` at `5b75b296`)

Artifacts in `/Users/kmt/phasic/.gate_p0b_linux_08/`.

- **Suite:** every job green (5 shards, CTest, FFI-vs-pybind gates,
  aggregate). Per-test comparison with master's last green run 46886818386
  (shards merged; `compare.py`, output
  `experiments/core_ssot/p0b/linux_suite_compare_b0.txt`): **GATE PASS, no
  outcome change**; master 3214 passed / 0 failed / 241 skipped-xfailed,
  prototype 3270 / 0 / 241 (+56 new tests, all pass).
- **OI-128** (`test_gate_discretize_pins.py`): 42 passed, 21 strict xfails,
  3 of 3 reps; no XPASS, so the pins are unchanged on Linux.
- **OI-132** (`dc_exp` jit(vmap) node of `test_fd_domain_steps.py`): still a
  strict xfail, 3 of 3; no XPASS. (The other 11 xfails there are OI-127.
  The logged `pure_callback failed` lines are the deliberate log-weight-mode
  refusal case; those tests pass.)
- **R14 gate on Linux, prototype:** 52 passed, 3 of 3 reps.
- **D-3 cases: none.** No new Linux-only failure, no XPASS. Linux markers
  stay as they are.
- Timing observation (not a 0b effect): `test_svgd_exposure::
  test_exposure_shifts_posterior_inverse_to_alpha` took 545 s on Linux
  (master 300 s), 55 s under the 600 s timeout. Same test on macOS: base
  349.6 s, prototype 349.9 s. Runner variance: its shard ran 1.44x slower
  overall while shard 5 ran 0.65x. A pre-existing timeout risk, for
  OPEN-ITEMS in Batch 3.

### 0.10b Notebook execute-smoke per D-8 (a) (user choice 2026-12-03)

The 12 runnable D-8 notebooks (B1, B2, B4 hits of plan §9 minus the 4 R
benchmark notebooks, which need an R kernel), master's committed versions
from the derisk worktree. Two separate `nbsmoke.py` runs, prototype then
base, each with its own `--env` AND its own `PHASIC_SOURCE_DIR` (nbsmoke's
`--baseline-env` would have let the base kernels JIT-compile the
prototype's `phasic.c`); compared by hand. Results:
`/Users/kmt/phasic/.gate_p0b_nbsmoke_d8_{proto,base}/`. nbsmoke runs every
cell, also after an error.

- **No cell raises "Multiple edges to the same vertex" on either build.
  OI-138 notebook list (D-8 scope): empty.**
- 11 of 12 notebooks: identical error lists (cell, exception type) and the
  same number of completed cells on both builds. Every error is
  pre-existing and environmental or notebook-side: graphviz `dot` missing;
  `PTDConfigError: Unknown configuration option: graph_cache`
  (`popgen/moran-coalescent-derived`, `popgen/old-moran-coalescent-derived`);
  GaussPrior without `lower=0.0` under positive_params (the documented
  2026-11-23 change; `_maybe_trash_method-of-moments`,
  `svgd-multi-feature`); `NameError`s following those; a coefficient-length
  mismatch (`moran-coalescent-derived`); `uranium_decay` cells 17-18
  (rate check, reward length).
- `tutorial/_maybe_trash_method-of-moments.ipynb`: prototype 43/47 cells ok
  (583 s); base 20 ok, then cell `a1b9c0d0` (`graph.svgd(observed_data,
  prior=mom_fixed.prior, fixed=[(0, 0.7)], optimizer=Adam(0.25))`) hit the
  1800 s cell timeout and the rest did not run. **Not a 0b effect**,
  established by rerunning the notebook's non-SVGD cells up to the
  moment-matching cell twice per build (`ptd_dbg_r14_calls` counter):
  - the four functions are never called (counter `[0, 0, 0, 0]` on both);
  - the notebook samples `observed_data` without a seed: 4 runs, 4
    different data digests, 4 different moment-matching estimates;
  - one base run gave a degenerate prior for theta[1] (sigma = 2.2e6,
    `0x1.1a7b9611a7b96p+21`), the kind of start that sends an SVGD fit into
    the unguarded slow band (CLAUDE.md, "Unguarded slow band").
  So the timeout is unseeded data plus a pre-existing robustness gap, hit
  by chance on the base run.

Not covered: the user's uncommitted edits to 11 notebooks, the untracked
`mcmc` and `svgd-priors` notebooks, the 4 R notebooks, and the 39 notebooks
outside D-8 (13 of the 55 ran partly in the stopped all-notebook run, no
hit). Batch 3's nbsmoke repeats D-8 on the final tip.

---

# Batches 1 and 2 (plan branch `refactor/p0b-determinism`)

This file was copied from the derisk branch (never merged) at its last
commit `7197dfad`; from here it is kept on the plan branch.

## Batch 1 (`5e9bc3cc`, test-only)

- `tests/pytest/_heap_perturb.py`, `test_heap_perturb_selftest.py` (as
  tuned in 0.2), `scripts/nbscan_patterns/core_ssot_p0b.py`,
  `experiments/core_ssot/p0b/census.py` and `census_compare.py`.
- One change beyond the copy: `census_compare.py` classes a constant tape
  length that cannot be read because the build has no de-risk accessor as
  "not measured (uninstrumented)" (the Batch 2 tip has none). Checked: the
  Batch 0 base/prototype comparison is unchanged, and the prototype against
  a copy with its tape lengths replaced by the real AttributeError gives 169
  identical, 6 not measured, exit 0.
- Gate: self-test 4 passed; `list_sample_sites.py` 0 problems.

## Batch 2 (`badaab3b`, the fix)

- `src/c/phasic.c` byte-identical to the prototype `d5f321f2` (no
  instrumentation); `install-dev` did not rewrite `pyproject.toml` or
  `pixi.lock`; the installed extension has no `ptd_dbg_r14_calls` symbol.
- Gate file landed (unchanged since `57905ee6`, the version of the macOS and
  Linux positive controls). On the tip: 56 of 56 with the self-test.
  **Positive control re-run (macOS) against the base library: 44 failed, 8
  passed** (the 6 controls and the 2 adjacent-duplicate cases).
- `scripts/gate/reward_sample_sites.txt`: the gate's two sites (`:147`,
  `:154`); `list_sample_sites.py` 0 problems.
- **D-2 (a).** No bitwise pin moved (the 0.7 and 0.8 suites). The three
  `NON_REPRODUCIBLE` FD cells, re-captured with
  `experiments/core_ssot/p0b/recapture_nonrepro.py` (the golden file's own
  route functions), results in `/Users/kmt/phasic/.gate_p0b_b2_recapture/`:
  - tip: 3 fresh processes + 1 heap-perturbed run, **bit-identical**;
  - base library: 2 fresh processes, NOT identical (up to 4.6e-8 relative),
    and neither equals the stored golden;
  - change of the tip against the stored goldens: `cdf_zero` none;
    `multivar` <= 1.04e-8 relative; `pam_linear_rw` at [0.7, 1.3] <=
    4.60e-8 (eager, jit; vmap unchanged); at [0.7, 2e-7] none. Within the
    base build's own run-to-run spread.
  - The 12 keys are re-recorded (old and new hex: `git show badaab3b --
    tests/pytest/data/fd_domain_steps_golden.json`; provenance block
    `p0b_recaptured`), and `NON_REPRODUCIBLE` is now empty, so these cells
    compare bitwise (20 affected tests pass).
- Discretize pins: unchanged (no re-record). Linux markers: unchanged (no
  D-3 case).
- **Census on the tip** (`census.py --k 8`): identical to the prototype's
  census in every measured read-out (169 identical, 6 tape lengths not
  measured, same 8 OI-138 and 4 refused cells;
  `experiments/core_ssot/p0b/census_compare_proto_vs_b2.md`); against base
  the same classification as Batch 0 (54 attributed, 0 unattributed, 0
  controls changed).
- Benchmark not re-run: the code differs from the prototype only by the
  removed instrumentation (plan §7 Batch 2).
- **Full local gate** (`run_suite.sh --out /Users/kmt/phasic/.gate_p0b_b2`
  on `badaab3b`, clean tree, fixed library installed): **GATE PASS, no
  outcome change** against `.gate_base_p0b`; 3425 passed / 9 failed (the
  same pre-existing `test_jax_integration` 9) / 77 skipped of 3511; test time
  66.5 vs 66.6 min. No `--allow-change` needed.
  (`experiments/core_ssot/p0b/suite_compare_b2.txt`)
- **CI `suite` on the tip** (run 47410111289, `7a8ec871` = fix + findings;
  user dispatch §6.3): every job green (5 shards, CTest, FFI-vs-pybind
  gates, aggregate). Per-test comparison with master's last green run
  46886818386: **GATE PASS, no outcome change** (master 3214 / 0 / 241,
  tip 3270 / 0 / 241; no test above 540 s this time;
  `experiments/core_ssot/p0b/linux_suite_compare_b2.txt`). The three
  re-recorded FD cells are compared bitwise only on macOS (the goldens'
  platform); on Linux their in-process emulated-master comparison is now
  bitwise too, and passes.

# Batch 3 (records, notebooks, review, final CI)

## Records

- `OPEN-ITEMS.md`: OI-015, OI-022, OI-023, OI-138 moved to Closed (fix
  `badaab3b`, merge pending); Tier 2 priorities marked DONE; OI-128 and
  OI-132 updated per D-3 (unchanged, not address order); new rows:
  OI-139 (parameterized builders' pointer-arithmetic sentinels, D-4 a, for
  phase 13), OI-140 (reversed `memcpy` of the starting state in the reward
  transform, §2.1 side observation, impact unverified), OI-141 (`test_c`
  `test_pmf` macOS RNG fragility), OI-142 (`test_svgd_exposure` near the
  600 s timeout on slow Linux runners), OI-143 (unseeded data in
  `_maybe_trash_method-of-moments`), OI-144 (near-flat moment-matching
  prior, one dataset). D-5 needs no row (resolved by D-9 b).
- Master plan §5 row 0b: implemented, merge pending.
- `CLAUDE.md`: "Index order, never address order" note pointing at the gate.
- Notebook scan (`scripts/nbscan.py --src /Users/kmt/phasic --patterns
  scripts/nbscan_patterns/core_ssot_p0b.py`) on the final tree: output
  identical to the plan-time scan (`p0b_plan/nbscan_p0b.log`), so plan §9's
  cell list stands unchanged.

## Notebooks (D-8, on the fix `3be20e65`'s library = `badaab3b`)

The 12 runnable D-8 notebooks from copies of the user's working copies
(`/Users/kmt/phasic/.gate_p0b_nbsrc`, copied from the main checkout; it
includes the user's uncommitted edits to `tutorial/state-lumping`,
`tutorial/time-inhomogeneous` and `popgen/moran-coalescent-derived`; nbsmoke
refuses an output directory under `--src`, hence the copy). Two runs, fix
then base, each with its own `--env` and `PHASIC_SOURCE_DIR`
(`/Users/kmt/phasic/.gate_p0b_nbsmoke_b3_{tip,base}`).

- **No cell raises "Multiple edges to the same vertex" (OI-138 list: empty).**
- 11 of 12: identical per-cell status counts and identical error lists
  (cell, exception type) on both builds; all errors pre-existing
  (environment or notebook-side, see 0.10b; OI-091, OI-092, OI-097).
- `_maybe_trash_method-of-moments`: as in 0.10b, base timed out (1800 s)
  in the SVGD cell `a1b9c0d0`, the fix ran it. With 2 of 2 base runs timing
  out and 0 of 2 fix runs, the cell itself was checked
  (`experiments/core_ssot/p0b/nb_mom_svgd_cell.py`: the notebook's cells
  with the global seeds set first, then that cell): same data on both builds
  (digest `5332653e5d17`), **the R14 functions never run during the fit**
  (base counter `[0, 0, 0, 0]` before and after), the posterior mean is
  identical on both builds (`[0.7, 0.9166763236197876]`), 146 s vs 144 s.
  So the timeouts come from the notebook's unseeded data (OI-143, OI-144),
  not from the fix; the 2-of-2 split is chance.
- **No NEW failure** under D-8.

## Implementation review (one Opus review, 2026-12-05) and fixes

Reviewer brief: adversarial review of `git diff 7be49b8f..HEAD` at `3bc5c051`
(C correctness, downstream address dependence, vacuous-gate risk, records).
Findings and dispositions:

- **B1 (blocker), confirmed by me:** reward-transformed CYCLIC models of
  about 7.9k vertices and more segfaulted on the fix. Two-island model,
  `g.reward_transform(r).expectation()`: base fine up to N=300 (45,451
  vertices); fix fine at N=120 (7,381), exit -11 from N=125. Same crash
  through `pmf_and_moments_from_graph(..., rewards=)` (the FFI per-theta
  reward transform). Cause: the RECURSIVE Tarjan SCC search
  `strongconnect2` (one C stack frame per vertex on the DFS path); the
  index-ordered transform output made that path ~n deep. The gate's
  351-vertex models could not see it. **User decision 2026-12-05: option
  (a), an iterative SCC search with the same visit order** (options were:
  (a); (b) another fixed edge order that happens to keep the DFS shallow;
  (c) drop the reward-transform part of 0b).
  - Fix: `strongconnect2` keeps an explicit heap frame stack (vertex, next
    edge); visit order and the low-link folding are those of the recursion.
  - Identity: census on the new build bit-identical to the Batch 2 tip's
    (169 identical, `compare_b2_vs_a.md` in `.gate_p0b_census`); SCC output
    (sizes, hashes, member indices in order) identical to the recursive
    prototype's on original and reward-transformed coalescent and island
    graphs up to 5,151 vertices.
  - Crash gone: N=140, 200, 300 transformed return the base values to the
    last bits (e.g. N=140: 7.24673002814279 vs base 7.246730028142781); SCC
    search of a transformed graph of 501,501 vertices in 92 ms.
  - Speed (user question): on transformed graphs the recursive search on
    the index-ordered output was 15-70% slower than base (0.27-1.35 ms vs
    0.27-1.01 ms up to 7.4k vertices; deep recursion). The iterative one is
    back at base's level (0.27-0.91 ms); untransformed graphs unchanged.
  - New gate case `test_large_reward_transformed_cyclic_model` (child
    process; 20,301-vertex transformed island: SCC search, expectation equal
    to `g.expectation(r)` to 1e-9, FFI rewarded forward finite; 5 s). Positive
    control: on the prototype library it fails (child exit -11), and the FFI
    part alone also crashes there.
- **M2 (records), confirmed by probe:** duplicate edges raise only where
  `ptd_validate_graph` runs (constant-rate read-outs, `reward_transform`);
  `pdf`, `sample` and parameterized read-outs treat parallel edges as summed
  (correct values). CLAUDE.md and the OI-138 closure reworded; new OI-145.
- **M3:** the five new allocations are NULL-checked (`DIE_ERROR` in the
  builders, an error message and return 1 in `ptd_validate_graph`).
- **N4:** the static sentinels get `index = SIZE_MAX`; the moved comment
  above `ptd_vtx_order_key` updated.
- **N5:** `recapture_nonrepro.py` names its three cells (the set it used
  is empty now).
- **N6:** stale status lines here fixed; OI-139 wording corrected (the
  `vertex - 1` branch is dead).
- **N7 (test hygiene):** no change. Seeding inside the sample cases is what
  the plan specifies (§7 Batch 1); the per-test seeding plugin resets it.

## Gates after the review fixes (`74e7f30e`)

- **Full local gate** (`run_suite.sh --out /Users/kmt/phasic/.gate_p0b_b3`,
  clean tree): **GATE PASS, no outcome change** against `.gate_base_p0b`;
  3426 passed / the same 9 pre-existing failures / 77 skipped of 3512; the 57
  new tests (incl. the scale case) pass; 65.6 vs 66.6 min
  (`experiments/core_ssot/p0b/suite_compare_b3.txt`).
- **Benchmark re-run** (the code now differs from the prototype; same
  protocol as 0.6, `experiments/core_ssot/p0b/bench_b3*.jsonl`), median
  tip / base: coalescent N=43 0.989, N=50 1.016; two-island N=20 0.990;
  reward_transform 0.996; FFI rewarded forward 0.992; two-locus N=9 1.081 and
  N=10 1.029 in the single pass. Two-locus re-run interleaved, 3 runs per
  side x 9 repetitions: **N=9 1.005 (min 0.999), N=10 0.979 (min 0.991)**; the
  single-pass 8% came from an unusually fast base pass (0.711 s vs its usual
  0.76 s). **Passes the 5% rule.**
- **Final CI on the tip** (run 47546173613, `5634c690`): every job green
  (CTest + coverage, FFI-vs-pybind equivalence gates, 5 suite shards,
  aggregate). Per-test comparison against master's last green run
  46886818386 (`/Users/kmt/phasic/.gate_p0b_linux_b3/compare.txt`):
  **GATE PASS, no outcome change**; 3271 passed / 0 failed / 241 skipped of
  3512, the 57 new tests pass; 82.9 vs 90.0 min. The Linux-only 545 s
  `test_svgd_exposure` case (OI-142) stayed under 540 s this time.
- **Not re-run after the review fixes:** the D-8 notebook smoke. The SCC
  rewrite gives identical SCC output and a bit-identical census, so the
  notebook result carries over.
