# Refactor phase 0b: determinism (rule R14, address order → index order)

**Status: v1, 2026-12-02. DRAFT, awaiting one adversarial Opus review and the
user's sign-off. No library code changed.**

This is a sub-plan of [core-engine-ssot-plan.md](core-engine-ssot-plan.md)
v2.17, §5 row 0b:

> Address order → index order everywhere: the `arr_c_cmp` sorts, the pointer
> comparisons in the merge loops and the pointer-arithmetic sentinels, all in
> the `ptd_vtx_order_key` form. Confirm and close OI-022, OI-023, and OI-015
> (time-boxed; the FFI rewarded path reward-transforms per theta). Heap-
> perturbation harness (in-process). **Listed changes:** last digits of
> constant-model read-outs; the EDGE ORDER and `serialize()` output of
> reward-transformed graphs, and any content hash or cache key computed from
> them; seeded `sample()` sequences on reward-transformed graphs.

Rule R6 of the master plan (no deliberate numeric change during the refactor)
has one approved exception for this phase: R14 (address-ordered edges become
index-ordered). Anything that changes numbers and is NOT one of the three
listed changes, or a consequence the user approves under decision D-1 (§5),
needs the user's decision. Size M.

Labels used below, in plain words:
- **R6**: no deliberate numeric change; **R14**: its exception for this phase.
- **D15**: the master plan's approved build-wide `-ffp-contract=off` (no fused
  multiply-add), applied in phase 1, not here.
- **OI-015**: fits with 1-D rewards are not bit-reproducible run to run.
- **OI-022**: the continuous `reward_transform` is not bit-reproducible.
- **OI-023**: fresh builds of one constant model differ in the last bit of
  `expectation()` / `variance()`.
- **OI-121**: bit-identity tests share one model forward between both sides
  (a workaround for OI-022; closed in phase 0a).
- **OI-128**: the bit-exact discretize pins differ by 1 ulp on Linux (strict
  Linux xfails).
- **OI-132**: one FD-gradient case (`dc_exp`, jit(vmap)) differs in the last
  bit on Linux (strict Linux xfail).
- **OI-135**: parallel local gates (designed, not reviewed, not built), so
  local gates here are serial.
- D-1 .. D-8: this plan's decisions (§5).

## 0. Copy-paste prompt for the implementing session

> Read `plans-and-findings/core-ssot-p0b-determinism-plan.md` in full
> (including §12 and `experiments/core_ssot/p0b_review1/REPORT.md`), then
> `plans-and-findings/core-engine-ssot-plan.md` §2 (R6, R14), §4 and §5,
> `OPEN-ITEMS.md` (Priorities, rows OI-015, OI-022, OI-023, OI-128, OI-132),
> `scripts/README.md` and `CLAUDE.md`. The plan and its evidence live on
> branch `refactor/p0b-determinism` (worktree
> `/Users/kmt/phasic/.claude/worktrees/p0b-determinism`); check that master
> has not moved past the plan's base (§1) and rebase the plan branch if it
> has. Implement phase 0b batch by batch (§7), gating each batch (§8) before
> the next. Batch 0 runs on branch `derisk/p0b-determinism` (from the plan
> branch) and is never merged; its findings go to
> `plans-and-findings/core-ssot-p0b-findings.md`, and Batches 1-3 are
> re-evaluated from them before Batch 1 starts. Keep every gate result
> directory outside worktrees, under `/Users/kmt/phasic/.gate_*`. Memory-cap
> every run with `scripts/gate/runcap.py` (on macOS only its RSS watchdog
> protects); one heavy run at a time; never run a reviewer alongside a test
> run. Run `pixi run install-dev` after every source change and never commit
> `pyproject.toml` or `pixi.lock` unless intended. Never `git add -A`; commit
> named paths. Never edit notebooks: list cells for the user. Ground every
> code claim (file:line, or say it is a guess). Anything that changes numbers
> beyond the listed changes and the D-1 consequences stops the batch and goes
> to the user. One Opus implementation review for the phase. The assistant
> may merge with `--no-ff` only when the user says so; it never pushes, never
> runs `gh workflow run`, and takes no other GitHub write action (§6).

## 1. State snapshot (2026-12-02)

- **master** = `09fc5d84` (merge of gate-hardening Batch 1: runcap with a
  monotonic clock, a fail-closed blind watchdog and a process-group kill;
  `source.txt` provenance; run_suite/rerun fixes), pushed by the user.
- **CI on master**: run 46866326327 (push of `09fc5d84`) completed
  **success**: resolve, C/C++ CTest + gcov, FFI-vs-pybind equivalence gates,
  suite shards 1-5 (seeding 1) and the aggregate all green; rerun, Linux
  probes and seed sweep skipped (push run).
- **Phase 0a** (refactor prerequisites) merged and closed (`c5065991`): CI
  runs the broad suite in 5 shards, gate tools in `scripts/gate/`, test
  seeding on by default.
- **Gate-hardening Batch 2** (parallel local gates, OI-135) designed, not
  reviewed or built: a full local gate is serial, 70-80 min, machine awake.
- **Plan branch** `refactor/p0b-determinism` from `09fc5d84`, worktree
  `/Users/kmt/phasic/.claude/worktrees/p0b-determinism`, with its own pixi
  environment (built 2026-12-02 by `pixi run install-dev`; `pyproject.toml`
  and `pixi.lock` were not rewritten).
- **Main checkout** `/Users/kmt/phasic`: the user's uncommitted notebook
  edits and untracked files. Not touched by this phase.
- **Evidence written for this plan** (`experiments/core_ssot/p0b_plan/`):
  `probe_p0b_facts.py` + `probe_p0b_facts.log` (in-process perturbation,
  16 instances), `digest_run{1,2}.log` (two fresh processes),
  `nbscan_p0b.py` + `nbscan_p0b.log` (notebook scan).

## 2. Facts this plan rests on

Read from source on `09fc5d84` unless marked measured or guess. The master
plan's line numbers (2026-11-26) are correct for the first function and
about +11 off for the other three.

### 2.1 The address-ordered sites (read from source, `src/c/phasic.c`)

`struct arr_c { double prob; struct ptd_vertex *to; size_t arr_p_index; }`
(:6077-6081). `arr_c_cmp` (:6088-6094) compares `.to` POINTERS and never
returns 0; for equal keys (parallel edges) it answers 1 both ways, an
inconsistent comparator, so the order of ties is left to the platform's
`qsort` (a second, platform-dependent source of divergence, guess for its
practical effect).

| Function | Sentinel declaration | Sentinel arithmetic | Sentinels placed | `qsort(arr_c_cmp)` | Sentinel guard | Merge pointer compare |
|---|---|---|---|---|---|---|
| `_ptd_graph_reward_transform` (:6184) | :6187 | :6246-6252 | :6308, :6324 | :6327 | :6478 | :6489 |
| `ptd_graph_ex_absorbation_time_comp_graph` (:7281) | :7286 | :7334-7340 | :7406, :7422 | :7425 | :7536 | :7546 |
| `..._comp_graph_dyn` (:7649) | :7654 | :7706-7712 | :7776, :7792 | :7795 | :7927 | :7937 |
| `..._comp_graph_mpfr` (:8047, inside `#ifdef HAVE_MPFR` from :8040) | :8063 | :8111-8117 | :8172, :8188 | :8191 | :8302 | :8312 |

- Sentinels: `dummy__ptd_min = (struct ptd_vertex *) 1`, `dummy__ptd_max = 0`,
  then `dummy__ptd_max = vertex + 1` for the highest-addressed vertex and
  `dummy__ptd_min = vertex - 1` for the lowest (never taken in practice,
  since no vertex lies at or below address 1). `vertex - 1` is undefined
  pointer arithmetic, and `vertex >= dummy__ptd_max` compares unrelated
  pointers.
- Sentinels are never dereferenced: the per-child loops run
  `j = 1 .. len-2` (:6334, :7431, :7801, :8197), and in the merge only the
  smaller-keyed side, always a real vertex, is dereferenced (`<` branch
  :6489-6512, else branch :6513-6519); the equal branch guards with
  `!= dummy__ptd_min && != dummy__ptd_max` (:6478).
- Every function re-indexes vertices in SCC-topological order first
  (non-absorbing, then absorbing; e.g. :6198-6223, :7300-7324), so `->index`
  is unique in `[0, vertices_length)` for the whole function, and restores
  `index = i` at the end (:6630-6632, :7610-7612).
- **What the order controls.**
  - Reward transform: the output graph's edges are added in the sorted order
    (:6576-6590, `ptd_graph_add_edge` per entry), so its EDGE ORDER, its
    `serialize()` output and seeded `sample()` follow the heap; the
    normalisation sum `new_parent_total_prob` (:6481, :6507, :6516) is
    summed in that order.
  - Elimination: the command tape is emitted in merge order (parent edges
    :7493-7499, self-loop :7511-7520, back-substitution :7593-7608), and
    `ptd_expected_waiting_time` (:10053) and `ptd_expected_sojourn_time` /
    `_subset` (:12027, :10262) replay it, so the summation order of every
    constant-graph moment and sojourn read-out follows the heap.
  - `_dyn` picks its elimination order by current degree with ties by index
    (:7820-7841): not address-dependent; only the within-list order is.
- **Which builder runs** (read from source): constant graphs use
  `..._dyn` or the plain builder (:2119-2124, `graph->use_dyn_ordering`,
  default from env `PHASIC_DYN_ORDERING` :2996, per-graph setter
  `Graph.dyn_ordering`, `src/phasic/__init__.py:2256-2271`). The MPFR builder
  runs only under `PHASIC_USE_MPFR_LEGACY=1` (:10168-10181); the default
  MPFR path (MPFR-A) replays the ordinary double tape, so it inherits the
  fix through it. Both reward transforms use `_ptd_graph_reward_transform`:
  continuous `ptd_graph_reward_transform` (:6659-6689) and discrete
  `ptd_graph_dph_reward_transform` (:6789, call at :6839).
- **Already index-ordered (precedent `8e79ac68`):** the two parameterized
  builders (:8574, :9084) sort each child list by target index with
  `ptd_edge_order_cmp` (:8564-8572; key struct `{to_index, orig}`, ties by
  original position) and compare `ptd_vtx_order_key` (:8552-8559) in the
  merge (:8895-8896, :9438-9439). They still COMPUTE their sentinels by
  pointer arithmetic (:8577 + :8632-8638, :9087 + :9149-9155), but use them
  only for identity, never for order (decision D-4).
- **Other address comparisons found by the sweep** (grep of `qsort(` and of
  relational pointer comparisons over `src/c`, `src/cpp`):
  - `ptd_validate_graph`'s `edge_cmp` (:4769-4775, `qsort` at :4789) sorts a
    copy by address, but the copy is never read: the duplicate-edge check
    reads the unsorted `vertex->edges[j]` (:4791-4792). No output depends on
    it. Side finding: duplicate targets are therefore detected only when
    adjacent in insertion order; `ptd_graph_add_edge` (:4834) rejects
    self-loops but not duplicates (decision D-5).
  - Not address-ordered: `scc_edge_cmp` (:2221, by index),
    `ptd_pcg_anchor_cmp` (:3127, by anchor value), the content hash's
    `compare_edges` (`src/c/phasic_hash.c:147-166`, by target index then
    coefficients). The C++ pointer-keyed `unordered_map`s
    (`graph_builder.cpp:476`, `graph_builder_ffi.cpp:166`) are lookup caches
    keyed by builder identity (guess, from reading their declarations: not
    iterated to produce numbers).
- **No code assumes pointer-sorted edges** (grep: no `bsearch`, no
  "sorted by address" use).
- **Side observation, out of scope:** `_ptd_graph_reward_transform` calls
  `memcpy(graph->starting_vertex->state, new_graph->starting_vertex->state, ...)`
  (:6557), i.e. it copies the NEW graph's starting state over the input
  clone's, which looks like reversed arguments. Impact unverified (starting
  states are usually all zero). Registered as a new open item in Batch 3,
  not changed here.
- **Caches.** The constant tape is built in memory only (:2119-2124); the
  on-disk Stage-A2 cache holds PARAMETERIZED tapes only (:1963-2036), and
  the SCC composer builds with the parameterized builder
  (`src/c/scc_synthetic.c:1185`). So no cache replays an old order. The
  content hash hashes coefficient BITS (`phasic_hash.c:195-198`), so the
  hash of a reward-transformed graph changes when its weights' last digits
  do (listed). Whether any production cache key hashes a reward-transformed
  graph is a guess (none found); Batch 0 checks.
- **Callers.** Python reaches the reward transform through
  `Graph.reward_transform` / `reward_transform_discrete`
  (`src/phasic/__init__.py:3584-3684`, via `phasiccpp.cpp:2125-2140`), and
  the FFI rewarded paths reward-transform PER THETA:
  `graph_builder.cpp:955, :993, :1159, :1186, :1355`,
  `graph_builder_ffi.cpp:746, :819, :1020, :1071`. At :990-1011 the
  transformed constant graph is then evaluated with `pdf`/`dph_pmf` and
  `compute_moments_impl`. That is OI-015's candidate mechanism.

### 2.2 Measured on master `09fc5d84` (this plan, `probe_p0b_facts.log`)

16 instances in ONE process, heap perturbed between builds (random numpy
buffers plus libc `malloc` blocks of 16-96 bytes, kept alive, half freed at
random). "distinct n of 16" = number of different bit patterns.

| Read-out | Distinct | Read-out | Distinct |
|---|---|---|---|
| constant `expectation()` (136 v, acyclic) | 3 | reward-transformed: edge order | 11 |
| constant `variance()` | 5 | reward-transformed: structure + weights | 11 |
| constant `moments(3)` | 10 | reward-transformed: `serialize()` | 11 |
| constant `expectation(rewards)` | 4 | reward-transformed: `expectation()` | 3 |
| constant `expected_sojourn_time()` | 16 | reward-transformed: `pdf` | 7 |
| constant cyclic `expectation()` (351 v) | 6 | reward-transformed: seeded `sample(20)` | 11 |
| constant cyclic `variance()` | 5 | discretized constant `expectation_discrete(rewards)` | 2 |
| constant cyclic, `dyn_ordering`, `expectation()` | 2 | discretized constant `pdf` | **1** |
| FFI `pmf_and_moments` + 1-D rewards forward | 2 | parameterized `expectation()` / `variance()` (control) | **1 / 1** |
| FFI multivariate (2-D rewards) forward | 3 | FFI `pmf_and_moments` no rewards (control) | **1** |
| FFI 1-D rewards FD gradient (eager, 6 instances) | 4 of 6 | `dc_exp` gradient eager / jit(vmap) (OI-132's model) | **1 / 1** of 6 |

- **Fresh processes also differ** (`digest_run1.log` vs `digest_run2.log`,
  instance 0 of two separate processes): the same keys differ. Review 6's
  guess that separate processes keep the same relative order is refuted on
  macOS for this probe; OI-022's "run to run" holds.
- Earlier evidence agrees: `experiments/core_ssot/review6/r14.log` (2-4
  patterns constant, 1 parameterized), `r14b.log` (3 edge orders and 3
  serialize outputs in 16 reward-transform instances),
  `experiments/core_ssot/review3/probe_determinism.py`.
- The FD golden cells `pam_linear_rw`, `multivar`, `cdf_zero` are already
  marked non-reproducible because of this (two fresh-process captures
  differed by up to 9.6e-8 relative in the FD gradient, forward last-bit
  noise times 1/(2e-7); `tests/pytest/_fd_golden_cells.py:216-225`) and
  compared at rtol 1e-6 instead of bitwise. That is the measured
  amplification path for OI-015.

### 2.3 Consequences for OI-128 and OI-132 (measured + read)

- **OI-128** (discretize pins 1 ulp off on Linux): the Linux difference is
  in `pdf` (`tests/pytest/test_gate_discretize_pins.py:19-35`), and the
  discretized `pdf` is perturbation-invariant on master (1 of 16). So
  OI-128 is NOT caused by address order. But the same pins also record
  `expected_aux_visits = expectation_discrete(rewards)`
  (`tests/pytest/_discretize_pins.py:335`, and :91 for the in-place cases),
  which IS address-dependent for constant cases (2 of 16), so 0b will
  probably change that field on macOS for constant cases (re-record, D-2).
  The probable cause of OI-128 is fused multiply-add on arm64 (review 6: 63
  FMA instructions in the arm64 extension, none on x86), i.e. D15, phase 1
  (guess for the attribution).
- **OI-132** (`dc_exp` jit(vmap) gradient 1 bit off on Linux): the `dc_exp`
  gradient is perturbation-invariant on master in eager and jit(vmap) mode
  (1 of 6 each), and the daisy-chain epoch model runs on parameterized joint
  graphs (index-ordered builders). So OI-132 is NOT caused by address order;
  probable cause a platform-specific arithmetic-order difference between
  the real and emulated paths (guess), phase 1.
- Decision D-3 settles how 0b treats both.

### 2.4 Test-suite surfaces (read from source)

- Bitwise pins that can move: `tests/pytest/data/discretize_pins.json`
  (`expected_aux_visits` of constant cases), `tests/pytest/data/
  fd_domain_steps_golden.json` (any cell whose forward reaches the four
  functions; captured on macOS and skipped elsewhere,
  `test_fd_domain_steps.py:63-77`).
- `scripts/gate/reward_sample_sites.txt` is empty: no test samples from a
  reward-transformed graph today (phase 0a's search), so seeded test data
  should not move; Batch 0 re-checks with `scripts/list_sample_sites.py`.
- `tests/pytest/inference/test_log_prob_unified_bit_identity.py:204-215`
  replays one forward per theta for both sides because of OI-022 (the
  OI-121 fix). It stays (harmless); 0b does not rely on it.
- Native CTest (`tests/cpp/tester.cpp`, `testcpp.cpp`) asserts structure,
  not values of the affected functions (read from source; Batch 0 runs it).
- `compare.py` compares per-test OUTCOMES. A number that changes but keeps
  its test passing is invisible to it, so the gate needs a separate numeric
  census (§7 Batch 0.4) to enforce "only listed changes".

## 3. Goal and definition of done

**Goal.** Every ordering decision in the four functions of §2.1 depends on
vertex indices, never on addresses, so constant-model read-outs,
reward-transformed graphs and everything computed from them are
bit-reproducible within a process, across processes and under heap
perturbation, on one platform. Cross-platform bit identity is phase 1 (D15).

**Done means all of:**

1. **Code** (`src/c/phasic.c` only, §4): in the four functions, the
   `arr_c_cmp` sorts are replaced by the precedent's index sort, the merge
   comparisons by `ptd_vtx_order_key`, and the pointer-arithmetic sentinels
   by two dedicated sentinel objects; `arr_c_cmp` is deleted (no other user;
   grep). No other library file changes. D-4 and D-5 sites only as decided.
2. **Determinism gate** `tests/pytest/test_gate_r14_determinism.py` (new)
   passes: every case of §7 Batch 1 gives ONE bit pattern over K perturbed
   in-process instances for each of S harness seeds, plus equal digests from
   two fresh subprocesses; and the SAME test FAILS on the base build for
   every non-control case (positive control, recorded in the findings).
3. **Structural properties hold** (in the gate): the reward-transformed
   graph's edges are ordered by target index in the returned graph (§4.5);
   the constant tape length equals the base build's for every corpus model;
   the reward-transform output's vertex set and edge multiset equal the base
   build's, weights within the census tolerance.
4. **Harness self-test** `tests/pytest/test_heap_perturb_selftest.py` (new)
   passes: the harness demonstrably permutes the allocator's address order
   (independent of phasic, so it stays meaningful after the fix).
5. **Numeric census** (Batch 0.4, repeated on the Batch 2 tip): every output
   that differs between the base and the fixed build is ATTRIBUTED (§7
   Batch 0.4); every control is bit-identical; the magnitude table is in the
   findings. Any unattributed change stops the phase for the user.
6. **Accuracy** against an independent high-precision oracle is not worse
   (Batch 0.5 criterion).
7. **Performance**: median over N = 5, memory-capped, at target scale
   (Batch 0.6): no regression above 5% (master plan §4 protocol).
8. **Open items**: OI-022 and OI-023 closed with the gate as evidence;
   OI-015 closed, or narrowed with its residual registered, per D-7; OI-128
   and OI-132 per D-3; the D-4/D-5 items registered if left; all in
   `OPEN-ITEMS.md`.
9. **Pins** per D-2, each changed value listed (old and new hex) in the
   findings; `reward_sample_sites.txt` re-verified.
10. **Gates** (§8): local serial gate PASS against a fresh base baseline
    with declared `--new-file` and `--allow-change`; a CI `suite` dispatch
    green on the EXACT commit to be merged.
11. **Notebooks**: the cell list (§9) handed to the user; the execute-smoke
    per D-8 with no NEW failure, or each failure listed for the user.
12. **Records and review**: findings file complete; master plan §5 row 0b
    status; `CLAUDE.md` note on the index-order rule; one Opus implementation
    review signed off (no blocker or major open); merge with `--no-ff` only
    on the user's word.

## 4. The change (design)

All in `src/c/phasic.c`, mirroring `8e79ac68`.

1. **Helpers moved up, unchanged.** `ptd_vtx_order_key`, `struct
   ptd_edge_order_key` and `ptd_edge_order_cmp` (with their comment,
   :8541-8572) move verbatim to just after `struct arr_p` (:6083-6086), so
   the four earlier functions can use them. The parameterized builders keep
   using them unchanged; their tapes must stay byte-identical (gate).
2. **Sort.** In each function's fill loop (:6304-6328 and equivalents):
   build `struct ptd_edge_order_key {to_index = edges[j]->to->index,
   orig = j}` for the real edges, `qsort` it with `ptd_edge_order_cmp`, and
   fill `vertex_edges[i][1 .. edges_length]` in that order (prob =
   `edges[orig]->weight / rate`; `rate` still summed in edge-array order, as
   today); the sentinels go directly to `[0]` and `[edges_length + 1]`. The
   `qsort(..., arr_c_cmp)` call goes; `arr_c_cmp` is deleted. Ties (parallel
   edges) are broken by original position, so the order is a total order and
   no longer depends on the platform's `qsort`.
3. **Merge.** `me_to_child_v < parent_to_child_v` becomes
   `ptd_vtx_order_key(me_to_child_v, dummy__ptd_min, dummy__ptd_max) <
   ptd_vtx_order_key(parent_to_child_v, dummy__ptd_min, dummy__ptd_max)`, as
   at :8895-8896. The `==` identity tests are unchanged.
4. **Sentinels.** Two file-scope objects, `static struct ptd_vertex
   ptd_order_sentinel_lo = {.index = SIZE_MAX}, ptd_order_sentinel_hi =
   {.index = SIZE_MAX};` (the `SIZE_MAX` index makes an accidental
   dereference fail loudly, e.g. an out-of-range array index under ASan,
   instead of reading index 0). Each function sets `dummy__ptd_min =
   &ptd_order_sentinel_lo; dummy__ptd_max = &ptd_order_sentinel_hi;` and the
   address-arithmetic blocks (:6246-6252 etc.) are deleted. The objects are
   never written, only their addresses compared, so concurrent eliminations
   (OpenMP, FFI threads) are safe. `ptd_vtx_order_key` maps them to 0 and
   `SIZE_MAX` by identity, before any dereference.
5. **Expected effects (claims Batch 0 verifies).**
   - Same arithmetic, different order: the number of commands is
     order-independent (one per parent edge, per self-loop, per surviving
     child; read from :7490-7608), so tape LENGTH is unchanged and only the
     sequence is permuted. Read-outs change in the last digits.
   - Reward transform: same vertices and edge set; weights in the last
     digits. The returned graph's edges are ordered by target index: the
     new-graph index `new_indicesGtoN[i]` (:6553-6570) increases with `i`
     except for the starting vertex, which is mapped to 0 and has no
     in-edges (guess for "no in-edges" in every corpus model; the gate
     checks it).
   - No change for parameterized graphs, the FFI path without rewards,
     uniformization on untransformed graphs, the SCC composer, discretize's
     structure and `pdf` (all measured invariant on master, §2.2, or not
     reaching the four functions).
6. **Out of the change:** `_dyn`'s degree ordering, the self-loop handling,
   the parent-list processing order (deterministic once child order is), and
   any other file.

## 5. Decisions for the user

Each has feasible options and a recommendation.

- **D-1, downstream consequences of the listed changes.** Last-digit
  changes are amplified downstream: FD gradients by about 1/(2·step)
  (measured up to 9.6e-8 relative, §2.2), and from there SVGD/MCMC fits and
  posteriors with rewards, `method_of_moments` / `probability_matching` on
  constant models, and any test tolerance near those numbers.
  - **(a) recommended:** approve them as consequences of the listed changes
    IF the census attributes each one (§7 Batch 0.4: the output is
    address-dependent on the base build under perturbation, or its
    computation reaches one of the four functions per the de-risk call
    counter). Unattributed changes still stop the phase.
  - (b) every changed number or test beyond last digits is listed for
    approval one by one.
- **D-2, pinned fixtures that move.**
  - **(a) recommended:** re-record exactly the fields that change, on
    macOS, through each file's own regeneration route
    (`tests/pytest/_discretize_pins.py`, the golden capture of
    `_fd_golden_cells.py`), each with old and new hex in the findings; and,
    once bit-reproducible, compare the three `NON_REPRODUCIBLE` FD cells
    (`pam_linear_rw`, `multivar`, `cdf_zero`) bitwise against re-captured
    goldens, as evidence that OI-022/OI-015 are closed.
  - (b) re-record, but keep the three cells at rtol 1e-6.
  - (c) replace the bitwise pins of changed fields by tolerances (an R6
    tolerance exception, master plan §4).
- **D-3, OI-128 and OI-132.** Neither is caused by address order (§2.3).
  - **(a) recommended:** out of 0b scope, both move to phase 1 (with D15).
    0b re-checks them on Linux CI. If 0b turns a strict Linux xfail into
    XPASS, the marker is removed as an allowed change. If 0b produces NEW
    Linux-only failures of the OI-128 class (a macOS-recorded bit pin of a
    constant read-out off by at most 2 ulp on Linux), each case joins
    OI-128's strict Linux list, listed in the findings; anything else on
    Linux stops the phase.
  - (b) investigate both inside 0b (time-boxed, one session).
  - (c) per-platform records for the discretize pins now.
- **D-4, the parameterized builders' pointer-arithmetic sentinels**
  (:8577 + :8632-8638, :9087 + :9149-9155; identity only, no effect on
  order or numbers).
  - **(a) recommended:** leave them; register them for phase 13 (one
    elimination driver), which rewrites these builders anyway.
  - (b) convert them in 0b to the same sentinel objects; gate: parameterized
    tapes byte-identical.
- **D-5, `ptd_validate_graph`'s unused address sort and its duplicate-check
  gap** (:4769-4792).
  - **(a) recommended:** leave both; register a new open item for phase 3
    (construction), where duplicate-edge rules are decided. Fixing the check
    changes which graphs are accepted: a behaviour change.
  - (b) switch only the comparator to index order (no behaviour change, the
    sorted copy stays unused).
  - (c) fix the check (non-adjacent parallel edges become errors).
- **D-6, retrofitting the harness into existing bit-identity gates** (master
  plan §4: every bit-identity gate re-runs with the heap perturbed).
  - **(a) recommended:** 0b ships the harness, its self-test and the R14
    gate; the retrofit belongs to phase 1, which builds the bit-identity
    gates after D15.
  - (b) retrofit every existing `test_gate_*` bit-identity test in 0b.
- **D-7, OI-015 time box.**
  - **(a) recommended:** after the fix, one investigation session of at most
    3 hours if 1-D-reward fits are still not bit-reproducible (Batch 0.9);
    then OI-015 closes for the address-order part and a new open item
    records the residual with what was measured.
  - (b) investigate until the cause is found.
- **D-8, notebook execute-smoke scope** (§9).
  - **(a) recommended:** the 15 notebooks with B1 or B2 hits (reward
    transforms, rewards given to models or fits), minus those nbsmoke
    skips (the R benchmark notebooks need an R kernel); B3-only notebooks
    (moment read-outs, last digits) are listed but not run.
  - (b) all 30 notebooks with any hit.

## 6. Pushing and GitHub actions (the user's)

The assistant never pushes, never runs `gh workflow run`, and takes no
GitHub write action. It prepares each command and reads results with
`gh run view` / `gh run download`.

1. **Batch 0.8 (Linux de-risk):** push `derisk/p0b-determinism`; dispatch
   `gh workflow run native-tests.yml --ref derisk/p0b-determinism -f mode=suite`;
   and one rerun dispatch for the OI-128/OI-132 nodes:
   `-f mode=rerun -f nodeids="<ids from the findings>" -f reps=3`.
2. **Batch 2 (the branch):** push `refactor/p0b-determinism` and dispatch
   `-f mode=suite` on its tip. Any later commit (e.g. a review fix) needs a
   new dispatch on the new tip.
3. **After the merge:** push master (its push run must be green); delete
   `derisk/p0b-determinism` on GitHub.

## 7. Batches

### Batch 0: de-risk (branch `derisk/p0b-determinism`, never merged)

Order matters: 0.1 needs the unmodified build.

1. **Base baseline.** A second, detached worktree at the base commit B
   (master at the time; `09fc5d84` today):
   `git worktree add --detach /Users/kmt/phasic/.claude/worktrees/p0b-base <B>`,
   `pixi run install-dev` there. It serves as the base library for the
   suite baseline, the census, the benchmark and nbsmoke's
   `--baseline-env`. Then the full serial gate:
   `bash scripts/gate/run_suite.sh --out /Users/kmt/phasic/.gate_base_p0b`
   (from that worktree; 70-80 min; nothing else heavy).
2. **Harness and gate, against the base build.** Write
   `tests/pytest/_heap_perturb.py`, the self-test and
   `test_gate_r14_determinism.py` (Batch 1's design) on the derisk branch;
   run them with the BASE library. Expected: self-test passes; every
   non-control gate case FAILS. Tune K, model sizes and the perturbation so
   that every non-control case fails on the base build for each of 5
   harness seeds (record the rates). A case that cannot be made to fail
   reliably is dropped from the gate and covered by the census only (named
   in the findings).
3. **Prototype the fix** (§4) on the derisk branch, plus a DE-RISK-ONLY call
   counter: a global `ptd_dbg_r14_calls[4]` incremented on entry to each of
   the four functions, read through `ctypes` from the extension (never
   merged). `pixi run install-dev`. Run the gate: all cases one pattern;
   fresh-process digests equal; parameterized tapes byte-identical
   (`serialize` of the tape or the command arrays, via the existing
   precompute path; the method is chosen and recorded in the findings).
4. **Numeric census** (`experiments/core_ssot/p0b/census.py`, committed to
   the derisk branch and copied to the plan branch in Batch 1). A corpus
   over the master plan's §4 axes, each cell present or waived by name:
   weight mode {constant, linear, log, formula, callback} × graph kind
   {continuous, native DPH, was_dph, joint, epoch} × rewards {none, 1-D,
   2-D} × {exposure, none} × {plain, SCC/hierarchical}; read-outs:
   `expectation`, `variance`, `moments(1..4)`, `covariance`,
   `expected_sojourn_time`, `expectation_discrete`, `pdf`/`cdf`/`dph_pmf`,
   seeded `sample`, `serialize`, reward-transform structure, the FFI
   leaves (`pmf_from_graph`, `pmf_and_moments_from_graph` with 1-D and 2-D
   rewards, multivariate, joint-index, daisy chain) forward and FD
   gradient, and one short SVGD fit with 1-D rewards (fixed, manually set
   step-size schedule, as CLAUDE.md requires). Each output is computed with
   the base and the prototype library (two processes, same seed) and stored
   as hex. Classification:
   - **identical**;
   - **changed, attributed**: (i) the output is address-dependent on the
     base build under the harness (more than one pattern over K), or (ii)
     the call counter shows one of the four functions ran while computing
     it. The table records its relative difference;
   - **changed, unattributed**: stops the phase; reported to the user.
   Every control (parameterized read-outs, FFI without rewards, untransformed
   uniformization, discretized `pdf`) must be identical. Tape lengths must
   be equal. Reward-transform edge multisets must be equal.
5. **Accuracy.** For the constant corpus models up to ~400 vertices, compare
   `expectation`, `variance`, `moments(3)` and a reward-transformed
   `expectation` against an independent 50-digit oracle (`mpmath` dense
   solve of the generator, or exact rationals where small). Criterion: the
   prototype's maximum ulp error is at most the base build's maximum over K
   perturbed instances (its run-to-run spread), per model.
6. **Benchmark** (memory-capped, N = 5, median, machine otherwise idle):
   constant-graph `expectation` (elimination plus replay) on a coalescent
   model at ~60k vertices and a two-island model at ~20k, `reward_transform`
   on a coalescent model at ~20k, and the FFI 1-D-rewards forward at ~5k;
   base versus prototype. Above 5% median regression: try caching the key in
   `arr_c` (an extra field set at fill time and in both merge branches),
   re-measure, and record the choice.
7. **Prototype suite gate.** `run_suite.sh --out
   /Users/kmt/phasic/.gate_p0b_proto` from the derisk worktree, then
   `compare.py .gate_base_p0b .gate_p0b_proto --new-file <the two new test
   files>`. Every outcome change is listed with its cause and attributed;
   the list of node ids becomes the candidate `--allow-change` list for the
   user (pins re-recorded in Batch 2 drop off it).
8. **Linux** (user actions §6.1): one `suite` dispatch and one `rerun`
   dispatch on the derisk branch. Recorded: Linux outcome changes against
   master's last green run, the OI-128 and OI-132 nodes' state, any new
   Linux-only failure (D-3 rule).
9. **OI-015** (needs the prototype): the short 1-D-reward SVGD fit from 0.4
   run twice in fresh processes and twice in one process under the harness;
   bitwise-identical particles and history close the address-order part. If
   not identical: the D-7 time box (candidates to check: OpenMP reductions,
   XLA ordering, the FD backward's batching).
10. **Findings and re-plan.** Everything in
    `plans-and-findings/core-ssot-p0b-findings.md`; Batches 1-3 revised
    from it; the candidate allow-change list, the census table and any
    D-1/D-3 cases go to the user before Batch 1.

### Batch 1: harness, self-test, tools (test-only, branch `refactor/p0b-determinism`)

- `tests/pytest/_heap_perturb.py`: `perturb(rng)` (numpy buffers plus libc
  `malloc` blocks in the 16-96-byte classes `ptd_vertex` (48 bytes,
  `api/c/phasic.h:282-289`) and `ptd_edge` use, kept alive and partly
  freed); `patterns(fn, k, seed)` returning the digests of `fn()` over k
  perturbed rounds; `subprocess_digest(snippet)` for fresh-process checks.
  Everything process-local; no global state left behind (buffers freed at
  the end of each call).
- `tests/pytest/test_heap_perturb_selftest.py`: over k rounds, the rank
  permutation of 100 fresh `malloc(48)` blocks against their allocation
  order takes at least 2 distinct values (the harness moves the allocator,
  independently of phasic); and buffers are released.
- `tests/pytest/test_gate_r14_determinism.py`, cases (sizes from Batch 0.2):
  constant acyclic and cyclic `expectation`, `variance`, `moments(3)`,
  `expected_sojourn_time`, `expectation(rewards)`; the same with
  `dyn_ordering = True`; with `PHASIC_USE_MPFR_LEGACY=1` plus
  `PHASIC_FORCE_MPFR=1` (skipped without MPFR); continuous and discrete
  `reward_transform` (edge order, `serialize`, weights, `expectation`,
  `pdf`, seeded `sample`); discretized constant `expectation_discrete`; FFI
  `pmf_and_moments_from_graph` with 1-D and 2-D rewards (forward and eager
  FD gradient); a hand-built constant graph with non-adjacent PARALLEL edges
  (order deterministic); the structural checks of §3 item 3; controls
  (parameterized read-outs, FFI without rewards); two fresh subprocesses.
  This file is written in Batch 1 but COMMITTED in Batch 2, together with
  the fix: committed earlier it would fail, and an xfail marker would hide a
  harness that silently stopped detecting. Its positive control (it fails on
  the base build) is recorded in Batch 0.2 and re-run once in Batch 2.
- `scripts/nbscan_patterns/core_ssot_p0b.py` (the patterns of
  `experiments/core_ssot/p0b_plan/nbscan_p0b.py`).
- `experiments/core_ssot/p0b/census.py` copied from the derisk branch.
- **Gate:** the self-test passes; `scripts/list_sample_sites.py` reports no
  new unseeded generator; no library change, so no full suite run (the
  final gate in Batch 2 covers these files as `--new-file`).

### Batch 2: the fix

- §4 in `src/c/phasic.c` (no call counter); `pixi run install-dev`.
- `test_gate_r14_determinism.py` lands; its positive control is re-run once
  against the base worktree's library and must fail (recorded).
- Pins per D-2: `discretize_pins.json` fields and FD goldens re-recorded on
  macOS; the three `NON_REPRODUCIBLE` cells per D-2.
- Linux markers per D-3 (from Batch 0.8).
- **Gate (§8):** census re-run on the tip (same classification, same table
  within rounding); full local gate against `.gate_base_p0b`; benchmark
  re-run if the code differs from the prototype; CI `suite` dispatch on the
  exact tip (user, §6.2).

### Batch 3: records, notebooks, review, merge

- Findings completed; `OPEN-ITEMS.md`: OI-022 and OI-023 closed (evidence:
  the gate, the census); OI-015 per D-7; OI-128 and OI-132 per D-3; new
  rows for the D-4/D-5 items if left and for any residual; master plan §5
  row 0b status; `CLAUDE.md` gets a short "index order, never address
  order" rule pointing at the gate.
- nbsmoke per D-8 (§9), memory-capped, serial, with `--baseline-env` the
  base worktree's interpreter.
- One Opus implementation review of the whole phase (not alongside any test
  run); fixes trigger a new CI dispatch.
- Merge `refactor/p0b-determinism` into master with `--no-ff` only on the
  user's word; `pixi run install-dev` in the main tree is the user's call
  (their checkout has uncommitted edits); the user pushes; remove the
  `p0b-base` worktree.

## 8. Gate plan

**Local, serial (OI-135 not built).** One heavy run at a time, nothing else
heavy, no reviewer running; each full run 70-80 min with the machine awake
(e.g. under `caffeinate -i`, the user's choice; runcap uses a monotonic
clock, pytest-timeout does not, OI-137).

| Run | From | Command | Compared with |
|---|---|---|---|
| base baseline | `p0b-base` worktree (base commit) | `bash scripts/gate/run_suite.sh --out /Users/kmt/phasic/.gate_base_p0b` | — |
| prototype | derisk worktree | `... --out /Users/kmt/phasic/.gate_p0b_proto` | base (Batch 0.7) |
| final | plan worktree, Batch 2 tip | `... --out /Users/kmt/phasic/.gate_p0b_b2` | base |

Final comparison:

```
pixi run python scripts/gate/compare.py /Users/kmt/phasic/.gate_base_p0b /Users/kmt/phasic/.gate_p0b_b2 \
    --new-file tests/pytest/test_gate_r14_determinism.py tests/pytest/test_heap_perturb_selftest.py \
    --allow-change <node ids approved from the Batch 0.7 list>
```

- `--allow-change` lists only tests the user approved from the Batch 0.7
  list (expected near-empty after the re-recording: pins pass again).
  Outcome changes that `compare.py` prints as informational (e.g. an xfail
  turning into a pass) are listed in the findings too.
- A test failing in the candidate only is rerun 3 times
  (`scripts/gate/rerun.sh`) before it is classified.
- `source.txt` of every run is checked: commit, tree-diff hash, installed
  package hash (the candidate must carry the fixed library).
- `compare.py` sees outcomes only; the numeric census (Batch 0.4 and 2) is
  the gate for "no unlisted numeric change".

**CI** (user dispatches, §6): Batch 0.8 `suite` + `rerun` on the derisk
branch; Batch 2 `suite` on the exact merge tip, green; master's push run
after the merge, green.

## 9. Affected notebooks (generated; never edited)

`pixi run python scripts/nbscan.py --src /Users/kmt/phasic --patterns
experiments/core_ssot/p0b_plan/nbscan_p0b.py`, run 2026-12-02 on the user's
working copies (uncommitted edits included). Cell numbers are 0-based code
and markdown cell positions as nbscan prints them.

**B1, reward-transformed graphs** (edge order, `serialize()`, weights,
read-outs and seeded `sample()` on them change): 31 cells in 11 notebooks.
- `benchmarks/R/benchmarks.ipynb` [51]
- `benchmarks/R/benchmarks/benchmarks_benchmarks_kingman_params.ipynb` [49]
- `benchmarks/R/benchmarks/benchmarks_benchmarks_rabbits_params.ipynb` [49]
- `benchmarks/R/running_time.ipynb` [40, 44, 49, 52, 56, 60, 64, 68]
- `tutorial/discrete.ipynb` [13, 29, 37, 45, 50]
- `tutorial/parametrization.ipynb` [30, 31]
- `tutorial/properties.ipynb` [43, 45, 47, 53, 57, 59, 61, 63]
- `tutorial/state-lumping.ipynb` [15]
- `tutorial/svgd-multi-feature.ipynb` [11, 14]
- `tutorial/time-inhomogeneous.ipynb` [21]
- `vignettes/uranium_decay.ipynb` [18]

**B2, rewards given to a model or fit** (FFI rewarded path; pdf/moments last
digits, amplified in fits and FD gradients): 7 cells in 5 notebooks.
- `popgen/coalescent-derived.ipynb` [14]
- `popgen/moran-coalescent-derived.ipynb` [18, 22]
- `popgen/old-moran-coalescent-derived.ipynb` [25]
- `tutorial/_maybe_trash_method-of-moments.ipynb` [46]
- `tutorial/svgd-multi-feature.ipynb` [15, 30]

**B3, moment-type read-outs** (last digits, CONSTANT graphs only; the scan
cannot tell constant from parameterized, so it over-lists): 93 cells in 23
notebooks.
- `getting_started.ipynb` [9, 10, 16, 20]
- `popgen/coalescent-selection.ipynb` [14, 16, 23, 26]
- `popgen/moran-coalescent-derived.ipynb` [1, 4, 5, 30, 31, 32, 33, 34, 38, 41]
- `popgen/old-moran-coalescent-derived.ipynb` [4]
- `popgen/smc.ipynb` [11]
- `tutorial/discrete.ipynb` [21, 23, 40, 43]
- `tutorial/distributed.ipynb` [24, 33]
- `tutorial/finite-markov-chains.ipynb` [12, 17, 21, 23, 27, 28, 30, 31, 32]
- `tutorial/joint-probability.ipynb` [14]
- `tutorial/laplace.ipynb` [15, 17, 19]
- `tutorial/matrix-solve.ipynb` [2, 4, 5, 6]
- `tutorial/model-hub.ipynb` [12, 16]
- `tutorial/mpfr.ipynb` [6, 11, 13]
- `tutorial/parametrization.ipynb` [9, 11, 13, 15, 28]
- `tutorial/properties.ipynb` [7, 8, 9, 11, 12, 15, 17, 19, 21, 22, 35, 37, 39, 49, 52, 53, 74, 79, 81]
- `tutorial/python_trace-and-jax-caching.ipynb` [15, 17, 24, 26]
- `tutorial/scc-decomposition.ipynb` [36]
- `tutorial/state-lumping.ipynb` [15]
- `tutorial/state-space-utils.ipynb` [63, 69, 71]
- `tutorial/state-space.ipynb` [49, 51]
- `tutorial/time-inhomogeneous.ipynb` [10, 17, 19, 21]
- `tutorial/trace-and-jax-caching-c-path.ipynb` [15, 19, 21, 25, 36]
- `vignettes/uranium_decay.ipynb` [19]

Printed numbers in these cells may differ in the last digits; stored outputs
are the user's to refresh. Batch 3 re-runs the scan on the final tree and
reports any difference from this list.

## 10. Risks

- **The harness does not perturb enough on some platform**, so the gate
  passes trivially. Mitigated by the positive control (the gate must fail on
  the base build, Batch 0.2 and Batch 2) and by the self-test, which checks
  the allocator directly.
- **A gate case is probabilistic on the base build** (it might show one
  pattern by chance): only its POSITIVE control is probabilistic; after the
  fix the assertion (one pattern) is deterministic. Batch 0.2 measures the
  base failure rate per seed.
- **An unexpected structural change** (tape length, edge set) would mean the
  merge relied on address order in a way §4.5 missed: the census checks
  lengths and edge multisets and stops the phase if they differ.
- **Sentinel misuse**: a missed dereference of a sentinel would now read a
  static object instead of crashing at a wild address; the `SIZE_MAX` index
  keeps it loud, and the ASan job (phase 1) will see it. Batch 0.3 also runs
  the gate under `MallocScribble=1`.
- **Performance**: the key reads `v->index` on each merge comparison
  (pointer chase). Measured in Batch 0.6, with a cached-key fallback.
- **Amplified downstream changes** larger than expected (e.g. a fit test near
  its tolerance flips): handled by D-1's attribution and the rerun policy;
  a statistically justified test fix needs the user's approval.
- **Linux**: new Linux-only last-ulp failures (D-3 rule) or a Linux-specific
  qsort tie order that the old comparator hid (the new comparator is a
  total order, so this should disappear).
- **Serial gates** cost three 70-80 min runs plus census and benchmarks; no
  parallel shortcut until OI-135.
- **Master moves** during the phase: rebase, and retake the base baseline if
  `src/` or `tests/` changed.

## 11. Out of scope

- Cross-platform bit identity, D15, OI-128 and OI-132 (phase 1, per D-3 (a)).
- The parameterized builders and `ptd_validate_graph` unless D-4 / D-5 say
  otherwise.
- Retrofitting the harness into existing gates (phase 1, per D-6 (a)).
- Any change to the FFI, Python, C++ wrappers, or the merge algorithm itself.
- OpenMP/XLA non-determinism beyond the D-7 time box.
- Notebook edits (the user's).

## 12. Review dispositions

(Filled in after the adversarial review.)
