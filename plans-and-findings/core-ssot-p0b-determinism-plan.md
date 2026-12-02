# Refactor phase 0b: determinism (rule R14, address order → index order)

**Status: v2.1, 2026-12-02. SIGNED OFF by the user on 2026-12-02, with
ALL decisions as recommended: D-1 (a), D-2 (a), D-3 (a), D-4 (a), D-5
resolved by D-9 (b), D-6 (a), D-7 (a), D-8 (a), D-9 (b).** One adversarial
review round (Opus, of v1 at `13725c8d`: CHANGES REQUIRED, 1 blocker, 5
majors, 10 minors, all folded in, §12), plus the user's clarification on
duplicate edges (v2.1). No library code changed. Review report:
`experiments/core_ssot/p0b_review1/REPORT.md`.

**Read first: decision D-9.** A vertex must have at most one edge to each
other vertex (user, 2026-12-02). The library means to enforce this:
validation raises "Multiple edges to the same vertex!". But the check is
broken: it catches only duplicates that are adjacent in the edge list. Review
1 found that a non-adjacent duplicate passes and, inside a cycle, gives WRONG
constant-model read-outs (37% low on a 5-vertex cyclic graph). This is
registered as OI-138. 0b's new tie-break would change those wrong numbers, so
D-9 proposes fixing the check in 0b (§2.5).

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

The master plan's rule R6 (no deliberate numeric change during the refactor)
has one approved exception for this phase, R14: address-ordered edges become
index-ordered. Anything that changes numbers beyond the three listed changes,
and beyond the consequences the user approves under D-1 and D-9, needs the
user's decision. Size M.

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
- **OI-138** (new, this review): non-adjacent parallel edges give wrong
  constant-model read-outs.
- D-1 .. D-9: this plan's decisions (§5).

## 0. Copy-paste prompt for the implementing session

> Read `plans-and-findings/core-ssot-p0b-determinism-plan.md` in full
> (including §12 and `experiments/core_ssot/p0b_review*/REPORT.md`), then
> `plans-and-findings/core-engine-ssot-plan.md` §2 (R6, R14), §4 and §5,
> `OPEN-ITEMS.md` (Priorities, rows OI-015, OI-022, OI-023, OI-128, OI-132,
> OI-138), `scripts/README.md` and `CLAUDE.md`. The plan, its decisions as
> the user made them (§5) and its evidence live on branch
> `refactor/p0b-determinism` (worktree
> `/Users/kmt/phasic/.claude/worktrees/p0b-determinism`). Check that master
> has not moved past the plan's base (§1); if it has, rebase the plan branch
> and retake the base baseline if `src/` or `tests/` changed. Implement phase
> 0b batch by batch (§7), gating each batch (§8) before the next. Batch 0
> runs in worktree `/Users/kmt/phasic/.claude/worktrees/p0b-derisk` on
> branch `derisk/p0b-determinism` (from the plan branch), is never merged,
> and writes its findings to `plans-and-findings/core-ssot-p0b-findings.md`.
> Batches 1-3 are re-evaluated from those findings, and the Batch 0.10
> items go to the user BEFORE Batch 1 starts. Keep every gate result
> directory outside worktrees, under `/Users/kmt/phasic/.gate_*`. Memory-cap
> every run with `scripts/gate/runcap.py` (on macOS only its RSS watchdog
> protects); one heavy run at a time; never run a reviewer alongside a test
> run. Run `pixi run install-dev` after every source change; never commit
> `pyproject.toml` or `pixi.lock` unless intended. Never `git add -A`; commit
> named paths. Never edit notebooks: list cells for the user. Ground every
> code claim (file:line, or say it is a guess). Any numeric change outside
> the listed changes and the approved D-1/D-9 consequences stops the batch
> and goes to the user. One Opus implementation review for the phase. The
> assistant may merge with `--no-ff` only when the user says so; it never
> pushes, never runs `gh workflow run`, and takes no other GitHub write
> action (§6).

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
  and `pixi.lock` were not rewritten). Commits: v1 plan + evidence
  (`13725c8d`), v2 + review 1 + OI-138 (this commit).
- **Main checkout** `/Users/kmt/phasic`: the user's uncommitted notebook
  edits and untracked files. Not touched by this phase.
- **Evidence** (`experiments/core_ssot/p0b_plan/`): `probe_p0b_facts.py` +
  `.log` (in-process perturbation, 16 instances), `digest_run{1,2}.log` (two
  fresh processes), `nbscan_p0b.py` + `.log` (notebook scan). Review 1
  (`experiments/core_ssot/p0b_review1/`): `REPORT.md`,
  `probe_parallel_edges.py/.log`, `probe_callback_dups.py/.log`.

## 2. Facts this plan rests on

Read from source on `09fc5d84` unless marked measured or guess. The master
plan's line numbers (2026-11-26) are correct for the first function and
about +11 off for the other three.

### 2.1 The address-ordered sites (read from source, `src/c/phasic.c`)

`struct arr_c { double prob; struct ptd_vertex *to; size_t arr_p_index; }`
(:6077-6081). `arr_c_cmp` (:6088-6094) compares `.to` POINTERS and never
returns 0. For equal keys (parallel edges) it answers 1 both ways, which is
an inconsistent comparator, so the order of ties is left to the platform's
`qsort`. Its practical effect across platforms is a guess.

| Function | Sentinel declaration | Sentinel arithmetic | Sentinels placed | `qsort(arr_c_cmp)` | Sentinel guard | Merge pointer compare |
|---|---|---|---|---|---|---|
| `_ptd_graph_reward_transform` (:6184) | :6187 | :6246-6252 | :6308, :6324 | :6327 | :6478 | :6489 |
| `ptd_graph_ex_absorbation_time_comp_graph` (:7281) | :7286 | :7334-7340 | :7406, :7422 | :7425 | :7536 | :7546 |
| `..._comp_graph_dyn` (:7649) | :7654 | :7706-7712 | :7776, :7792 | :7795 | :7927 | :7937 |
| `..._comp_graph_mpfr` (:8047, inside `#ifdef HAVE_MPFR` from :8040) | :8063 | :8111-8117 | :8172, :8188 | :8191 | :8302 | :8312 |

- **Sentinels.** `dummy__ptd_min = (struct ptd_vertex *) 1`,
  `dummy__ptd_max = 0`, then `dummy__ptd_max = vertex + 1` for the
  highest-addressed vertex and `dummy__ptd_min = vertex - 1` for the lowest.
  The latter is never taken in practice, since no vertex lies at or below
  address 1. `vertex - 1` is undefined pointer arithmetic, and
  `vertex >= dummy__ptd_max` compares unrelated pointers.
- **Sentinels are never dereferenced** (confirmed by review 1). The
  per-child loops run `j = 1 .. len-2` (:6334, :7432, :7802, :8198). In the
  merge only the smaller-keyed side, always a real vertex, is dereferenced
  (`<` branch :6489-6512, else branch :6513-6519). The equal branch guards
  with `!= dummy__ptd_min && != dummy__ptd_max` (:6478).
- **Re-indexing.** Every function re-indexes vertices in SCC-topological
  order first (non-absorbing, then absorbing; e.g. :6198-6223, :7300-7324),
  so `->index` is unique in `[0, vertices_length)` for the whole function.
  It restores `index = i` at the end (:6631, :7611).
- **What the order controls.**
  - **Reward transform:** the output graph's edges are added in the sorted
    order (:6576-6590, `ptd_graph_add_edge` per entry). Its EDGE ORDER, its
    `serialize()` output and seeded `sample()` therefore follow the heap.
    The normalisation sum `new_parent_total_prob` (:6481, :6507, :6516) is
    summed in that order.
  - **Elimination:** the command tape is emitted in merge order (parent
    edges :7493-7499, self-loop :7511-7520, back-substitution :7593-7608).
    `ptd_expected_waiting_time` (:10053) and `ptd_expected_sojourn_time` /
    `_subset` (:12027, :10262) replay it, so the summation order of every
    constant-graph moment and sojourn read-out follows the heap.
  - **`_dyn`** picks its elimination order by current degree, ties by index
    (:7820-7841), which does not depend on addresses; only the within-list
    order does.
  - **Tape LENGTH is order-independent** (confirmed by review 1): one command
    per live parent entry, per self-loop entry and per surviving child, and
    the sorted merge keeps the maximum multiplicity per key.
- **Which builder runs.**
  - Constant graphs use `..._dyn` or the plain builder (:2119-2124,
    `graph->use_dyn_ordering`). Its default comes from env
    `PHASIC_DYN_ORDERING` (:2996); per graph it is set with
    `Graph.dyn_ordering` (`src/phasic/__init__.py:2256-2271`).
  - The MPFR builder runs only under `PHASIC_USE_MPFR_LEGACY=1`
    (:10168-10181). The default MPFR path (MPFR-A) replays the ordinary
    double tape, so it inherits the fix through it.
  - Both reward transforms use `_ptd_graph_reward_transform`: continuous
    `ptd_graph_reward_transform` (:6659-6689) and discrete
    `ptd_graph_dph_reward_transform` (:6789, call at :6839; C++ entry
    `api/cpp/phasiccpp.h:1472-1485`). The discrete one then moves edges
    onto appended aux vertices with a back-edge to a lower index
    (:6903-6948), so ITS output is not ordered by target index (review 1
    m1).
- **Already index-ordered (precedent `8e79ac68`).** The two parameterized
  builders (:8574, :9084) sort each child list by target index with
  `ptd_edge_order_cmp` (:8564-8572; key struct `{to_index, orig}`, ties by
  original position). Their merges compare `ptd_vtx_order_key` (:8552-8559;
  merge at :8895-8896, :9438-9439). They still COMPUTE their sentinels by
  pointer arithmetic (:8577 + :8632-8638, :9087 + :9149-9155), but use them
  only for identity (D-4).
- **Other address comparisons** (my sweep, confirmed by review 1's grep of
  `src/c`, `src/cpp`, `api/cpp`).
  - `ptd_validate_graph`'s `edge_cmp` (:4769-4775): `memcpy` + `qsort` at
    :4787-4789 sorts a copy by address, but the copy is never read. The
    duplicate-edge check reads the unsorted `vertex->edges[j]`
    (:4791-4792), so duplicate targets are detected only when adjacent in
    insertion order (§2.5, D-5).
  - Not address-ordered: `scc_edge_cmp` (:2221, by index),
    `ptd_pcg_anchor_cmp` (:3127, by anchor value), and the content hash's
    `compare_edges` (`src/c/phasic_hash.c:147-166`, by target index then
    coefficients).
  - The C++ pointer-keyed `unordered_map`s (`graph_builder.cpp:476`,
    `graph_builder_ffi.cpp:166`) are lookup caches keyed by builder
    identity. That they are not iterated to produce numbers is a guess from
    reading their declarations.
- **No code assumes pointer-sorted edges** (grep: no `bsearch`, no "sorted
  by address" use).
- **Caches.**
  - The constant tape is built in memory only (:2119-2124). The on-disk
    Stage-A2 cache holds PARAMETERIZED tapes only (:1963-2036), and the SCC
    composer uses the parameterized builder (`src/c/scc_synthetic.c:1185`).
    So no cache replays an old order.
  - The content hash hashes coefficient BITS (`phasic_hash.c:195-198`), so a
    reward-transformed graph's hash changes when its weights' last digits
    do (listed).
  - That no production cache key hashes a reward-transformed graph is a
    guess (none found); Batch 0 checks.
- **Callers.**
  - Python reaches the reward transform through `Graph.reward_transform` /
    `reward_transform_discrete` (`src/phasic/__init__.py:3584-3684`, via
    `phasiccpp.cpp:2125-2140`).
  - The FFI rewarded paths reward-transform PER THETA:
    `graph_builder.cpp:955, :993, :1159, :1186, :1355` and
    `graph_builder_ffi.cpp:746, :819, :1020, :1071`. At :990-1011 the
    transformed constant graph is evaluated with `pdf`/`dph_pmf` and
    `compute_moments_impl`. That is OI-015's candidate mechanism.
- **JIT routes compile their own copy of `phasic.c`** (review 1 M4).
  - Which routes: `pmf_from_cpp` and `moments_from_graph` compile from
    `PHASIC_SOURCE_DIR` (`src/phasic/__init__.py:606-617`, `:1194-1265`;
    C11, `:1250`).
  - Where the source comes from: `tests/pytest/_fd_golden_cells.py:44` sets
    the variable to the test file's worktree. Without it, the package
    directory resolves to `.pixi/.../lib/python3.13`, which has no sources
    (review 1 probe).
  - Consequence: a call counter in the extension cannot see these calls, and
    a base-vs-prototype run from one worktree compiles the SAME `phasic.c`
    on both sides.
- **Side observation, out of scope.** `_ptd_graph_reward_transform` calls
  `memcpy(graph->starting_vertex->state, new_graph->starting_vertex->state, ...)`
  (:6557), copying the NEW graph's starting state over the input clone's.
  That looks like reversed arguments. Impact unverified (starting states are
  usually all zero). Registered as an open item in Batch 3, not changed
  here.

### 2.2 Measured on master `09fc5d84` (this plan, `probe_p0b_facts.log`)

16 instances in ONE process, with the heap perturbed between builds (random
numpy buffers plus libc `malloc` blocks of 16-96 bytes, kept alive, half
freed at random). "distinct n of 16" is the number of different bit
patterns.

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

- **Fresh processes also differ** (`digest_run1.log` vs `digest_run2.log`:
  instance 0 of two separate processes differs on the same keys). Review
  6's guess that separate processes keep the same relative order is refuted
  on macOS for this probe. OI-022's "run to run" holds.
- **Earlier evidence agrees:**
  - `experiments/core_ssot/review6/r14.log`: 2-4 patterns on constant
    models, 1 on parameterized;
  - `r14b.log`: 3 edge orders and 3 serialize outputs in 16
    reward-transform instances;
  - `experiments/core_ssot/review3/probe_determinism.py`.
- **The amplification path for OI-015 is already measured.** The FD golden
  cells `pam_linear_rw`, `multivar` and `cdf_zero` are marked
  non-reproducible because of this: two fresh-process captures differed by
  up to 9.6e-8 relative in the FD gradient, i.e. forward last-bit noise
  times 1/(2e-7) (`tests/pytest/_fd_golden_cells.py:216-225`). They are
  compared at rtol 1e-6 instead of bitwise.

### 2.3 OI-128 and OI-132 (measured + read)

- **OI-128** (discretize pins 1 ulp off on Linux; read by
  `test_gate_discretize_pins.py` and `test_gate_discretize_cpp.py`).
  - The Linux difference is in `pdf`
    (`tests/pytest/test_gate_discretize_pins.py:19-35`), and the discretized
    `pdf` is perturbation-invariant on master (1 of 16). So OI-128 is
    probably NOT caused by address order.
  - The same pins also record
    `expected_aux_visits = expectation_discrete(rewards)`
    (`tests/pytest/_discretize_pins.py:335`, and :91 for the in-place
    cases). That field IS address-dependent for constant cases (2 of 16),
    so 0b will probably change it on macOS (re-record, D-2).
  - Probable cause of OI-128: fused multiply-add on arm64 (review 6: 63 FMA
    instructions in the arm64 extension, none on x86), i.e. D15, phase 1.
    This attribution is a guess.
- **OI-132** (`dc_exp` jit(vmap) gradient 1 bit off on Linux).
  - The `dc_exp` gradient is perturbation-invariant on master in eager and
    jit(vmap) mode (1 of 6 each), and the daisy-chain epoch model runs on
    parameterized joint graphs (index-ordered builders). So OI-132 is
    probably NOT caused by address order.
  - Phase 0a classified it as "phase 0b class"
    (`plans-and-findings/core-ssot-p0a-findings.md:285`); this plan
    proposes to RECLASSIFY it to phase 1 (D-3).
- **Settling both.** The sampling evidence (1 of 16, 1 of 6) is not proof.
  Batch 0.3's call counter settles it: it shows whether the discretized
  `pdf` and the `dc_exp` gradient reach any of the four functions (review 1
  m7).

### 2.4 Test-suite surfaces (read from source)

- **Bitwise pins that can move:**
  - `tests/pytest/data/discretize_pins.json` (`expected_aux_visits` of
    constant cases), regenerated by `tests/pytest/_discretize_pins.py`;
  - `tests/pytest/data/fd_domain_steps_golden.json`: any cell whose forward
    reaches the four functions. It was captured on macOS, is skipped
    elsewhere (`test_fd_domain_steps.py:63-77`), is regenerated by
    `experiments/fd_domain_steps/batch1/capture_golden.py`, and carries a
    "captured on ff049679" provenance field that a re-capture updates.
- **Seeded test data should not move.** `scripts/gate/reward_sample_sites.txt`
  is empty: no test samples from a reward-transformed graph today (phase
  0a's search). Batch 0 re-checks this with `scripts/list_sample_sites.py`.
  The NEW gate does sample from reward-transformed graphs, so its sites are
  added to that file (review 1 m5).
- **The OI-121 workaround stays.**
  `tests/pytest/inference/test_log_prob_unified_bit_identity.py:204-215`
  replays one forward per theta for both sides because of OI-022. It is
  harmless, and 0b does not rely on it.
- **Native CTest** (`tests/cpp/tester.cpp`, `testcpp.cpp`) asserts
  structure, not values of the affected functions (read from source; Batch
  0 runs it).
- **`compare.py` compares per-test OUTCOMES.** A number that changes while
  its test keeps passing is invisible to it, so the gate also needs the
  numeric census (Batch 0.4) to enforce "only listed changes".

### 2.5 Duplicate edges: broken validation, wrong results (review 1 B1; OI-138)

- **The invariant** (user, 2026-12-02): a vertex has at most one edge to each
  other vertex.
- **Where it is enforced** (`probe_dup_edges.py/.log`, this plan):
  - neither `add_edge` nor `Graph(callback)` checks it; both build the
    graph with the duplicate;
  - `ptd_validate_graph` checks at the first read-out and raises "Multiple
    edges to the same vertex!" (:4817), but only for duplicates ADJACENT in
    the edge list. It sorts a copy (by address) and then checks the unsorted
    array (:4787-4792).
  - 1->2, 1->2, 1->3 raises (via `add_edge` and via a callback);
    1->2, 1->3, 1->2 passes.
  - On that ACYCLIC graph the passed-through duplicate happens to give the
    right expectation (1.2857, same as with the rates summed); inside a
    cycle it does not (below).
- **Wrong inside a cycle.** A cyclic 5-vertex graph with A->B listed twice,
  non-adjacent, passes validation (§2.1). `expectation()` gives 1.673
  against an exact 2.657 (37% low; the exact value is a dense solve with
  the parallel edges summed). Listing the 2.0 edge first gives 1.936; with
  `dyn_ordering` the two orders give 2.563 and 2.367. Graphs with the edges
  summed are exact (`probe_parallel_edges.log`).
- **Callbacks produce such graphs.** An ordinary `Graph(callback)` returning
  one target twice keeps both edges and gives the same 1.673
  (`probe_callback_dups.log`).
- **Mechanism** (review 1, read from source :7449-7508):
  - P->A appears twice in A's parent list;
  - the first pass skips every P->A entry (`parent_to_child_v == me`), so
    the second edge's mass is renormalised away;
  - the second pass reads P's rebuilt list at a stale `arr_c_index`.
  - Separately, `old_edges_buffer` is sized `vertices_length + 2` (:7444)
    and can overflow when duplicates grow a list.
- **Unverified scope:** the reward transform and the parameterized builders
  are probably affected too.
- **Why it matters for 0b.** The result depends on which parallel edge
  comes first. That is exactly the tie order §4.2 changes, from the
  platform's `qsort` order to original position. These graphs' numbers
  therefore change by tens of percent: wrong before and after. D-9 decides
  what 0b does about it.

## 3. Goal and definition of done

**Goal.** Every ordering decision in the four functions of §2.1 depends on
vertex indices, never on addresses. Constant-model read-outs,
reward-transformed graphs and everything computed from them are then
bit-reproducible within a process, across processes and under heap
perturbation, on one platform. Cross-platform bit identity is phase 1 (D15).

**Done means all of:**

1. **Code** (`src/c/phasic.c` only, §4). In the four functions:
   - the `arr_c_cmp` sorts are replaced by the precedent's index sort;
   - the merge comparisons use `ptd_vtx_order_key`;
   - the pointer-arithmetic sentinels are replaced by two dedicated
     sentinel objects.

   `arr_c_cmp` is deleted (no other user; grep). No other library file
   changes. The D-4, D-5 and D-9 sites change only as decided.
2. **Determinism gate** `tests/pytest/test_gate_r14_determinism.py` (new)
   passes:
   - every case of Batch 1 gives ONE bit pattern over K perturbed
     in-process instances, for each of S harness seeds;
   - two fresh subprocesses give equal digests;
   - the SAME test FAILS for every non-control case on the base build, on
     macOS AND on Linux (positive controls, recorded in the findings).
3. **Structural properties.** In the gate: the CONTINUOUS reward-transformed
   graph's edges are ordered by target index in the returned graph (§4.5).
   In the census: for every corpus model the constant tape length equals
   the base build's, the reward-transform output's vertex set and edge
   multiset equal the base build's, and weights lie within the census
   magnitude bound (Batch 0.4, rule iii).
4. **Harness self-test** `tests/pytest/test_heap_perturb_selftest.py` (new)
   passes: the harness changes the allocator's address order on a fixed
   allocation sequence significantly more often than a no-op perturbation.
   This is independent of phasic, so it stays meaningful after the fix.
5. **Numeric census** (Batch 0.4, repeated on the Batch 2 tip):
   - every output that differs between base and fixed build is ATTRIBUTED
     by rules (i)/(ii) AND within the magnitude bound (iii);
   - every control is bit-identical;
   - under D-9 (a) only: duplicate-edge graphs (OI-138) are reported
     separately; under D-9 (b) they raise and are not computed;
   - the magnitude table is in the findings.

   Any unattributed change stops the phase for the user.
6. **Accuracy** against an independent high-precision oracle is not worse,
   by the Batch 0.5 criterion. A failure goes to the user.
7. **Performance**: the master plan §4 protocol (Batch 0.6), with no median
   regression above 5%; otherwise a user decision.
8. **Open items** in `OPEN-ITEMS.md`:
   - OI-022 and OI-023 closed, with the gate as evidence;
   - OI-015 closed, or narrowed with its residual registered (D-7);
   - OI-128 and OI-132 per D-3;
   - OI-138 per D-9;
   - the D-4/D-5 items and the memcpy observation registered if left.
9. **Pins** per D-2: each changed value is listed (old and new hex) in the
   findings; `reward_sample_sites.txt` is updated.
10. **Gates** (§8):
    - the local serial gate PASSES against a fresh base baseline, with
      declared `--new-file` and `--allow-change`;
    - a CI `suite` dispatch is green on the EXACT commit to be merged, after
      the last commit of Batch 3.
11. **Notebooks**: the cell list (§9) is handed to the user; the
    execute-smoke runs per D-8 with no NEW failure, or each failure is
    listed for the user.
12. **Records and review**:
    - the findings file is complete;
    - master plan §5 row 0b has its status;
    - `CLAUDE.md` gets a note on the index-order rule;
    - one Opus implementation review signs off (no blocker or major open);
    - merge with `--no-ff` only on the user's word.

## 4. The change (design)

All in `src/c/phasic.c`, mirroring `8e79ac68`.

1. **Helpers moved up, unchanged.** `ptd_vtx_order_key`, `struct
   ptd_edge_order_key` and `ptd_edge_order_cmp`, with their comment
   (:8541-8572), move verbatim to just after `struct arr_p` (:6083-6086), so
   the four earlier functions can use them. The parameterized builders keep
   using them unchanged. Their tapes must stay byte-identical (census, via
   the existing save route `ptd_save_parameterized_reward_compute_graph`,
   reached from pybind at `phasic_pybind.cpp:1130-1140`).
2. **Sort.** In each function's fill loop (:6304-6328 and equivalents):
   - build `struct ptd_edge_order_key {to_index = edges[j]->to->index,
     orig = j}` for the real edges and `qsort` it with
     `ptd_edge_order_cmp`;
   - fill `vertex_edges[i][1 .. edges_length]` in that order, with prob =
     `edges[orig]->weight / rate`; `rate` is still summed in edge-array
     order, as today;
   - put the sentinels directly at `[0]` and `[edges_length + 1]`.

   The `qsort(..., arr_c_cmp)` call goes and `arr_c_cmp` is deleted. Ties
   (parallel edges) are broken by original position, so the order is a
   total order and no longer depends on the platform's `qsort` (§2.5 and
   D-9 for what that means for parallel edges).
3. **Merge.** `me_to_child_v < parent_to_child_v` becomes
   `ptd_vtx_order_key(me_to_child_v, dummy__ptd_min, dummy__ptd_max) <
   ptd_vtx_order_key(parent_to_child_v, dummy__ptd_min, dummy__ptd_max)`, as
   at :8895-8896. The `==` identity tests are unchanged.
4. **Sentinels.**
   - Two file-scope objects, `static struct ptd_vertex
     ptd_order_sentinel_lo, ptd_order_sentinel_hi;`.
   - Each function sets `dummy__ptd_min = &ptd_order_sentinel_lo;
     dummy__ptd_max = &ptd_order_sentinel_hi;`, and the address-arithmetic
     blocks (:6246-6252 etc.) are deleted.
   - The objects are never written, only their addresses compared, so
     concurrent eliminations (OpenMP, FFI threads) are safe.
     `ptd_vtx_order_key` maps them to 0 and `SIZE_MAX` by identity, before
     any dereference.
   - Sentinels are never dereferenced (§2.1). An accidental dereference
     would read the zeroed static object silently rather than crash (review
     1 m3: no index value makes it reliably loud). The ASan job (phase 1)
     and Batch 0.3's `MallocScribble=1` run are the backstop.
5. **Expected effects (claims Batch 0 verifies).**
   - **Tape length unchanged, order permuted.** The number of commands is
     order-independent (§2.1; review 1), so tape LENGTH is unchanged and
     only the sequence is permuted. Read-outs change in the last digits.
     Graphs with non-adjacent duplicate edges (§2.5) raise under D-9 (b);
     only under D-9 (a) would their already-wrong numbers move, by up to
     tens of percent.
   - **Continuous reward transform.** Same vertices and edge set; weights
     change in the last digits. The returned graph's edges are ordered by
     target index: the new-graph index `new_indicesGtoN[i]` (:6553-6572)
     increases with `i`, except for the starting vertex, which maps to 0
     and has no in-edges. "No in-edges" is a guess for every corpus model;
     the gate checks it. The discrete transform is checked for determinism
     only (§2.1, m1).
   - **Nothing else changes:** parameterized graphs, the FFI path without
     rewards, uniformization on untransformed graphs, the SCC composer, and
     discretize's structure and `pdf`. All were measured invariant on master
     (§2.2) or do not reach the four functions; the call counter confirms it
     (Batch 0.3).
6. **Out of the change:** `_dyn`'s degree ordering, the self-loop handling,
   the parent-list processing order (deterministic once child order is), any
   other file except as D-9 / D-5 decide (validation), and OI-138's mass
   loss inside the elimination itself (unreachable once validation rejects
   every duplicate, D-9 (b)).

## 5. Decisions for the user

**All DECIDED by the user on 2026-12-02, each as recommended:** D-1 (a),
D-2 (a), D-3 (a), D-4 (a), D-5 resolved by D-9 (b), D-6 (a), D-7 (a),
D-8 (a), D-9 (b). The options are kept below as the record.

- **D-9, the broken duplicate-edge check (OI-138, §2.5).** New from review
  1, reframed after the user's clarification (2026-12-02): at most one edge
  per target is the invariant. Read this before D-1 and D-5.
  - **(b) recommended: fix the check in 0b.** `ptd_validate_graph` checks the
    sorted copy, sorted by target INDEX (not address), so every duplicate
    raises with today's message. This also replaces D-5's dead address sort.
    It touches validation only; the four functions then never see a
    duplicate, so their tie-break no longer matters for results.
    - Behaviour change: graphs that slip through today (non-adjacent
      duplicates, from `add_edge` or from callbacks) start raising at their
      first read-out. Batch 0 lists every test, notebook and census model
      that builds one, and the user sees that list (Batch 0.10) before Batch
      2.
    - Gate: a new test that both duplicate orders raise, via `add_edge` and
      via a callback. The gate's parallel-edge determinism case is dropped.
    - Not in scope: raising at construction time instead of at the first
      read-out (an earlier, friendlier error; phase 3, construction).
  - (a) Leave the check broken in 0b and register OI-138 for phase 3.
    Duplicate graphs are excluded from census attribution as "wrong before
    and after", and their numbers move with 0b's tie-break.
  - (c) Sum duplicate edges instead of rejecting them. This contradicts the
    invariant, so it is not recommended.
- **D-1, downstream consequences of the listed changes.** Last-digit
  changes are amplified downstream: FD gradients by about 1/(2·step)
  (measured up to 9.6e-8 relative, §2.2), and from there SVGD/MCMC fits and
  posteriors with rewards, `method_of_moments` / `probability_matching` on
  constant models, and any test tolerance near those numbers.
  - **(a) recommended:** approve them as consequences of the listed changes
    if the census attributes each one by rule (i) or (ii) AND it passes the
    magnitude bound (iii) (Batch 0.4). Everything else stops the phase.
  - (b) every changed number or test beyond last digits is listed for
    approval one by one.
- **D-2, pinned fixtures that move.**
  - **(a) recommended:**
    - re-record exactly the fields that change, on macOS, through each
      file's own route (§2.4), each with old and new hex in the findings;
    - once bit-reproducible, compare the three `NON_REPRODUCIBLE` FD cells
      (`pam_linear_rw`, `multivar`, `cdf_zero`) bitwise against re-captured
      goldens, as evidence that OI-022/OI-015 are closed.
  - (b) re-record, but keep the three cells at rtol 1e-6.
  - (c) replace the bitwise pins of changed fields by tolerances (an R6
    tolerance exception, master plan §4).
- **D-3, OI-128 and OI-132.** Probably neither is caused by address order
  (§2.3); the call counter settles it.
  - **(a) recommended:** out of 0b scope; OI-132 is reclassified and both
    move to phase 1 (with D15). 0b re-checks them on Linux CI:
    - a strict Linux xfail that turns into XPASS has its marker removed, as
      an allowed change;
    - NEW Linux-only failures of the OI-128 class (a macOS-recorded bit pin
      of a constant read-out, off by at most 2 ulp on Linux) join OI-128's
      strict Linux list, case by case, listed in the findings;
    - anything else on Linux stops the phase.
  - (b) investigate both inside 0b (time-boxed, one session).
  - (c) per-platform records for the discretize pins now.
- **D-4, the parameterized builders' pointer-arithmetic sentinels**
  (:8577 + :8632-8638, :9087 + :9149-9155; identity only, no effect on
  order or numbers).
  - **(a) recommended:** leave them, and register them for phase 13 (one
    elimination driver), which rewrites these builders anyway.
  - (b) convert them in 0b to the same sentinel objects. Gate: parameterized
    tapes byte-identical.
- **D-5, `ptd_validate_graph`'s unused address sort** (:4769-4792).
  **Resolved by D-9 (b)** if that is chosen: the sort becomes an index sort
  and its result is used. Only if D-9 (a) is chosen:
  - **(d) recommended (from review 1 m6):** delete the dead `memcpy` +
    `qsort` (:4787-4789) and `edge_cmp`. There is no behaviour change. It
    removes a comparator that never returns 0 (undefined behaviour for
    `qsort`) and an O(E log E) cost on every per-theta FFI reward transform.
  - (a) leave it, and register it.
  - (b) switch only the comparator to index order (the copy stays unused).
- **D-6, retrofitting the harness into existing bit-identity gates** (master
  plan §4: every bit-identity gate re-runs with the heap perturbed).
  - **(a) recommended:** 0b ships the harness, its self-test and the R14
    gate. The retrofit belongs to phase 1, which builds the bit-identity
    gates after D15.
  - (b) retrofit every existing `test_gate_*` bit-identity test in 0b.
- **D-7, OI-015 time box.**
  - **(a) recommended:** after the fix, one investigation session of at most
    3 hours if 1-D-reward fits are still not bit-reproducible (Batch 0.9).
    OI-015 then closes for the address-order part, and a new open item
    records the residual with what was measured.
  - (b) investigate until the cause is found.
- **D-8, notebook execute-smoke scope** (§9).
  - **(a) recommended:** the 16 notebooks with B1, B2 or B4 hits (reward
    transforms, rewards given to models or fits, moment-matching
    estimators), minus those nbsmoke skips (the R benchmark notebooks need
    an R kernel). B3-only notebooks (moment read-outs, last digits) are
    listed but not run.
  - (b) all 31 notebooks with any hit.

## 6. Pushing and GitHub actions (the user's)

The assistant never pushes, never runs `gh workflow run`, and takes no
GitHub write action. It prepares each command and reads results with
`gh run view` / `gh run download`.

1. **Batch 0.2b (Linux positive control):** push `derisk/p0b-determinism`
   at its harness-and-gate-only commit (before the prototype), then
   dispatch:
   `gh workflow run native-tests.yml --ref derisk/p0b-determinism -f mode=rerun -f nodeids="tests/pytest/test_gate_r14_determinism.py tests/pytest/test_heap_perturb_selftest.py" -f reps=1`.
   Expected result: the gate's non-control cases FAIL, the self-test
   passes. (If `rerun` does not accept file paths, the assistant lists the
   node ids instead; it checks this in the workflow before asking.)
2. **Batch 0.8 (Linux de-risk of the prototype):** push the derisk branch
   again, then dispatch `-f mode=suite`, plus one `-f mode=rerun` for the
   OI-128/OI-132 nodes and the gate file (`reps=3`).
3. **Batch 2:** push `refactor/p0b-determinism` and dispatch `-f mode=suite`
   on its tip (code check).
4. **Batch 3, final:** after the LAST commit (records, review fixes),
   dispatch `-f mode=suite` on the exact tip that will be merged. It must be
   green.
5. **After the merge:** push master (its push run must be green), and
   delete `derisk/p0b-determinism` on GitHub.

## 7. Batches

### Worktrees and environments (all batches)

| Worktree | Branch | Purpose |
|---|---|---|
| `/Users/kmt/phasic/.claude/worktrees/p0b-base` | detached at base commit B (`09fc5d84` today) | base library: suite baseline, census and benchmark base side, nbsmoke `--baseline-env`, positive controls |
| `/Users/kmt/phasic/.claude/worktrees/p0b-derisk` | `derisk/p0b-determinism` (from the plan branch) | Batch 0 prototype, never merged |
| `/Users/kmt/phasic/.claude/worktrees/p0b-determinism` | `refactor/p0b-determinism` | Batches 1-3 |

Each worktree gets its own environment: `pixi install`, then
`pixi run install-dev`, memory-capped. After each `install-dev`, run
`git status`: if `pyproject.toml` or `pixi.lock` were rewritten, restore
them with `git checkout -- pyproject.toml pixi.lock` (never commit them).

**Running a new test file against the base library:** copy
`tests/pytest/_heap_perturb.py`, `test_heap_perturb_selftest.py` and
`test_gate_r14_determinism.py` into the BASE worktree's `tests/pytest/`
(untracked; deleted afterwards). Then from the base worktree:
`PHASIC_SOURCE_DIR=/Users/kmt/phasic/.claude/worktrees/p0b-base pixi run python scripts/gate/runcap.py --mb 6000 --timeout 1800 -- pixi run pytest tests/pytest/test_gate_r14_determinism.py -p no:cacheprovider`.
This way the base tree's conftest, seeding plugin and library apply.

**`PHASIC_SOURCE_DIR`** is set explicitly, to the matching worktree, for
EVERY census, gate, benchmark and positive-control run (review 1 M4).

### Batch 0: de-risk (`p0b-derisk`, never merged)

Order matters: 0.1 needs the unmodified build.

1. **Base baseline.** Create the base worktree
   (`git worktree add --detach /Users/kmt/phasic/.claude/worktrees/p0b-base <B>`)
   and its environment. Then run the full serial gate from it:
   `bash scripts/gate/run_suite.sh --out /Users/kmt/phasic/.gate_base_p0b`
   (70-80 min; nothing else heavy). Also run the native CTest there
   (`ctest` in its build directory, or the CI step's command).
2. **Harness, self-test and gate, against the base library.**
   - Write `tests/pytest/_heap_perturb.py`, the self-test and
     `test_gate_r14_determinism.py` (Batch 1's design) on the derisk branch,
     and run them against the base library (command above).
   - Expected: the self-test passes, and every non-control gate case FAILS.
   - Tune K, model sizes and the perturbation until every non-control case
     fails on the base build for each of 5 harness seeds. Record the rates.
   - A case that cannot be made to fail reliably is dropped from the gate
     and covered by the census only (named in the findings).
   - **2b. Linux positive control:** commit only these test files on the
     derisk branch (no library change), for the user's dispatch §6.1.
     Recorded: which cases fail on Linux. A case that passes on Linux's base
     build is dropped from the gate's Linux expectations, or re-tuned.
3. **Prototype the fix** (§4) on the derisk branch.
   - Add DE-RISK-ONLY instrumentation, never merged:
     - a global `ptd_dbg_r14_calls[4]`, incremented on entry to each of the
       four functions, read through `ctypes` from the extension (its C
       symbols are exported; review 1);
     - a pybind accessor returning the constant tape length.
   - Run `pixi run install-dev`, then the gate: every case one pattern;
     fresh-process digests equal; also once under `MallocScribble=1`.
   - Use the counter to settle §2.3: does the discretized `pdf` reach the
     four functions? Does the `dc_exp` gradient?
4. **Numeric census** (`experiments/core_ssot/p0b/census.py`, on the derisk
   branch; copied to the plan branch in Batch 1).
   - **Corpus.** It spans the master plan's §4 axes: weight mode {constant,
     linear, log, formula, callback} × graph kind {continuous, native DPH,
     was_dph, joint, epoch} × rewards {none, 1-D, 2-D} × {exposure, none} ×
     {plain, SCC/hierarchical}. The EXPLICIT cell list, with each invalid or
     skipped combination WAIVED by name and reason (e.g. log mode on a DPH),
     goes into the findings BEFORE the census runs. Add hand-built
     parallel-edge graphs (OI-138).
   - **Read-outs:**
     - `expectation`, `variance`, `moments(1..4)`, `covariance`,
       `expected_sojourn_time`, `expectation_discrete`;
     - `pdf`/`cdf`/`dph_pmf`, seeded `sample`, `serialize`, and the
       reward-transform structure;
     - the FFI leaves (`pmf_from_graph`, `pmf_and_moments_from_graph` with
       1-D and 2-D rewards, multivariate, joint-index, daisy chain), forward
       and FD gradient;
     - the JIT routes `moments_from_graph` and `pmf_from_cpp` (review 1 M4);
     - one short SVGD fit with 1-D rewards, with a fixed, manually set
       step-size schedule as CLAUDE.md requires.
   - **Method.** Each output is computed with the base and the prototype
     library: two processes, same seeds, each with its own
     `PHASIC_SOURCE_DIR`. Values are stored as hex.
   - **Classification:**
     - **identical**;
     - **changed, attributed**, which needs (i) or (ii), AND (iii):
       - (i) the output is address-dependent on the base build under the
         harness (more than one pattern over K ≥ 8);
       - (ii) the call counter shows one of the four functions ran while
         computing it. Not available for the JIT routes, which use (i)
         only;
       - (iii) the magnitude bound (review 1 M1). For a direct read-out:
         |Δ| ≤ max(the base build's spread over K perturbed instances,
         64 ulp of the value). For an amplified output (FD gradient, fit
         result): |Δ| ≤ 2 × the base build's own spread of that output
         under the harness (K ≥ 8);
     - **OI-138 graph**: reported separately per D-9, with base and
       prototype errors against the summed-edge oracle;
     - **changed, unattributed**: stops the phase; reported to the user.
   - **Required invariants:**
     - every control is identical (parameterized read-outs, FFI without
       rewards, untransformed uniformization, the discretized `pdf`);
     - tape lengths are equal (de-risk accessor);
     - parameterized tapes are byte-identical (save route, §4.1);
     - reward-transform edge multisets are equal.
5. **Accuracy** (review 1 M2).
   - **What:** constant corpus models up to ~150 vertices; `expectation`,
     `variance`, `moments(3)` and a reward-transformed `expectation`.
   - **Oracle:** 50-digit `mpmath` dense solve of the generator, or
     `python-flint` if it is installed.
   - **Criterion,** per model and read-out: the prototype's error in ulp is
     at most max(the base build's maximum over K = 16 perturbed instances,
     2 × the base build's median). A failure is reported to the user with
     the numbers, not silently re-run.
6. **Benchmark** (review 1 M5; master plan §4 protocol).
   - **Protocol:** N = 5, median, machine otherwise idle, each run under
     runcap `--mb 8000`.
   - **Records:** elimination time, tape length (accessor), peak RSS.
   - **Models:**
     - constant coalescent at ~60k and ~200k vertices (sparse, tape ~
       n^1.2);
     - constant two_island at ~20k;
     - constant two-locus as large as the cap allows. Size it up from the
       base build's measured RSS; record the size reached.
   - **Also:** `reward_transform` on the coalescent at ~60k, and the FFI
     1-D-rewards forward at ~20k.
   - Base versus prototype. Before each new size, the base run's RSS is
     recorded as that size's expected RSS. A size that exceeds the cap is
     reduced and the reduction noted.
   - **Above 5% median regression:** try caching the key in `arr_c` (an
     extra field set at fill time and in both merge branches) and
     re-measure. Still above 5%: stop, and bring a decision to the user.
7. **Prototype suite gate.**
   - Run `run_suite.sh --out /Users/kmt/phasic/.gate_p0b_proto` from the
     derisk worktree, then
     `compare.py .gate_base_p0b .gate_p0b_proto --new-file <the two new test files>`.
   - Every outcome change is rerun 3 times (`rerun.sh`), then listed with
     its cause and attribution.
   - The node ids become the candidate `--allow-change` list for the user.
     Pins re-recorded in Batch 2 drop off it.
8. **Linux** (user dispatches §6.2). Recorded:
   - Linux outcome changes against master's last green run;
   - the state of the OI-128 and OI-132 nodes;
   - the gate on Linux;
   - any new Linux-only failure (D-3 rule).
9. **OI-015** (needs the prototype).
   - Run the short 1-D-reward SVGD fit from 0.4 twice in fresh processes and
     twice in one process under the harness.
   - Bitwise-identical particles and history close the address-order part.
   - If they are not identical: the D-7 time box. Candidates to check:
     OpenMP reductions, XLA ordering, the FD backward's batching.
10. **Findings and re-plan.** Everything goes into
    `plans-and-findings/core-ssot-p0b-findings.md`, and Batches 1-3 are
    revised from it. Before Batch 1, the user gets:
    - the candidate allow-change list;
    - the census table, including every D-1 consequence;
    - the OI-138 list: every test, notebook and census model that builds a
      duplicate-edge graph, i.e. what starts raising under D-9 (b);
    - the D-3 Linux cases;
    - any accuracy or benchmark failure.

### Batch 1: harness, self-test, tools (test-only, `refactor/p0b-determinism`)

- **`tests/pytest/_heap_perturb.py`**:
  - `perturb(rng)`: numpy buffers plus libc `malloc` blocks in the 16-96-byte
    classes that `ptd_vertex` (48 bytes, `api/c/phasic.h:282-289`) and
    `ptd_edge` use, kept alive and partly freed;
  - `patterns(fn, k, seed)`: the digests of `fn()` over k perturbed rounds;
  - `subprocess_digest(snippet)`: fresh-process checks.

  It uses its OWN `random.Random(seed)` and `np.random.Generator`, never the
  global modules (review 1 m5). Cases that call seeded `sample()` seed the
  global `random` and `np.random` themselves just before the call, since
  `Graph.sample()` reads stdlib `random` (CLAUDE.md). Buffers are released
  at the end of each call; no global state is left behind.
- **`tests/pytest/test_heap_perturb_selftest.py`** (review 1 M3). It runs
  one FIXED allocation sequence (e.g. 200 `malloc(48)` without frees, as
  graph construction allocates) after the real perturbation and after a
  no-op perturbation, k rounds each.
  - Passes if the real perturbation changes the address-rank order of the
    sequence (against a reference round) in at least m of k rounds, AND
    strictly more often than the no-op does. k and m come from Batch 0.2.
  - Buffers are released.
- **`tests/pytest/test_gate_r14_determinism.py`**, cases (sizes from Batch
  0.2):
  - constant acyclic and cyclic `expectation`, `variance`, `moments(3)`,
    `expected_sojourn_time`, `expectation(rewards)`;
  - the same with `dyn_ordering = True`;
  - the same with `PHASIC_USE_MPFR_LEGACY=1` plus `PHASIC_FORCE_MPFR=1`
    (skipped without MPFR);
  - continuous and discrete `reward_transform`: edge order, `serialize`,
    weights, `expectation`, `pdf`, seeded `sample`;
  - discretized constant `expectation_discrete`;
  - FFI `pmf_and_moments_from_graph` with 1-D and 2-D rewards (forward and
    eager FD gradient);
  - duplicate edges (OI-138, D-9 (b)): both orders (adjacent and
    non-adjacent), via `add_edge` and via a callback, raise "Multiple edges
    to the same vertex!" at the first read-out (under D-9 (a) instead: a
    determinism-only case labelled OI-138);
  - the continuous transform's target-index edge order (§3 item 3);
  - controls (parameterized read-outs, FFI without rewards);
  - two fresh subprocesses.

  This file is written in Batch 0, but COMMITTED to the plan branch in Batch
  2, together with the fix. Committed earlier it would fail, and an xfail
  marker would hide a harness that silently stopped detecting. Its positive
  controls (macOS and Linux) are recorded in Batch 0.2 and re-run once on
  macOS in Batch 2.
- **Other files:**
  - `scripts/nbscan_patterns/core_ssot_p0b.py` (the patterns of
    `experiments/core_ssot/p0b_plan/nbscan_p0b.py`);
  - `experiments/core_ssot/p0b/census.py`, copied from the derisk branch.
- **Gate:**
  - the self-test passes;
  - `scripts/list_sample_sites.py` reports no new unseeded generator;
  - no library change, so no full suite run here: the final gate in Batch 2
    covers these files as `--new-file`.

### Batch 2: the fix

- §4 in `src/c/phasic.c`, without the instrumentation, plus D-4 / D-5 / D-9
  as decided. Then `pixi run install-dev`.
- `test_gate_r14_determinism.py` lands. Its positive control is re-run once
  against the base worktree's library and must fail (recorded). The gate's
  sample sites go into `scripts/gate/reward_sample_sites.txt`.
- Pins per D-2: the `discretize_pins.json` fields and the FD goldens are
  re-recorded on macOS (provenance updated), and the three
  `NON_REPRODUCIBLE` cells are handled per D-2.
- Linux markers per D-3 (from Batch 0.8).
- **Gate (§8):**
  - census re-run on the tip: same classification, same table within
    rounding;
  - full local gate against `.gate_base_p0b`;
  - benchmark re-run if the code differs from the prototype;
  - CI `suite` dispatch on the tip (user, §6.3).

### Batch 3: records, notebooks, review, final CI, merge

- **Records:**
  - the findings are completed;
  - `OPEN-ITEMS.md`: OI-022 and OI-023 closed (evidence: the gate and the
    census); OI-015 per D-7; OI-128 and OI-132 per D-3; OI-138 per D-9; new
    rows for the D-4/D-5 items if left, for the memcpy observation (§2.1)
    and for any residual;
  - master plan §5 row 0b gets its status;
  - `CLAUDE.md` gets a short "index order, never address order" rule that
    points at the gate.
- **Notebooks:** nbsmoke per D-8 (§9), memory-capped and serial, with
  `--src /Users/kmt/phasic` (the user's working copies, as in the scan) and
  `--baseline-env` set to the base worktree's interpreter. The scan is
  re-run on the final tree and any difference from §9 is reported.
- **Review:** one Opus implementation review of the whole phase, not
  alongside any test run. Fixes are committed.
- **Final CI:** after the last commit, the user dispatches `suite` on the
  exact tip (§6.4). It must be green.
- **Merge:** `refactor/p0b-determinism` into master with `--no-ff`, only on
  the user's word. `pixi run install-dev` in the main tree is the user's
  call, since their checkout has uncommitted edits. The user pushes. The
  `p0b-base` and `p0b-derisk` worktrees are then removed.

## 8. Gate plan

**Local, serial (OI-135 not built).**
- One heavy run at a time, nothing else heavy, and no reviewer running.
- Each full run takes 70-80 min with the machine awake (e.g. under
  `caffeinate -i`, the user's choice). runcap uses a monotonic clock;
  pytest-timeout does not (OI-137).

| Run | From | Command | Compared with |
|---|---|---|---|
| base baseline | `p0b-base` (base commit) | `bash scripts/gate/run_suite.sh --out /Users/kmt/phasic/.gate_base_p0b` | — |
| prototype | `p0b-derisk` | `... --out /Users/kmt/phasic/.gate_p0b_proto` | base (Batch 0.7) |
| final | plan worktree, Batch 2 tip (re-run if Batch 3 changes code or tests) | `... --out /Users/kmt/phasic/.gate_p0b_b2` | base |

Final comparison:

```
pixi run python scripts/gate/compare.py /Users/kmt/phasic/.gate_base_p0b /Users/kmt/phasic/.gate_p0b_b2 \
    --new-file tests/pytest/test_gate_r14_determinism.py tests/pytest/test_heap_perturb_selftest.py \
    --allow-change <node ids approved from the Batch 0.7 list>
```

- **`--allow-change`** lists only tests the user approved from the Batch 0.7
  list. It is expected to be near-empty after the re-recording, since the
  pins pass again. Outcome changes that `compare.py` prints as informational
  (e.g. an xfail turning into a pass) are listed in the findings too.
- **Reruns:** a test failing in the candidate only is rerun 3 times
  (`scripts/gate/rerun.sh`) before it is classified.
- **Provenance:** every run's `source.txt` is checked (commit, tree-diff
  hash, installed package hash); the candidate must carry the fixed
  library.
- **Numbers:** `compare.py` sees outcomes only. The numeric census (Batches
  0.4 and 2) is the gate for "no unlisted numeric change".

**CI** (user dispatches, §6):
- Batch 0.2b: the Linux positive control;
- Batch 0.8: `suite` + `rerun` on the prototype;
- Batch 2: `suite` on the code tip;
- Batch 3: `suite` on the exact merge tip, green;
- master's push run after the merge, green.

## 9. Affected notebooks (generated; never edited)

`pixi run python scripts/nbscan.py --src /Users/kmt/phasic --patterns
experiments/core_ssot/p0b_plan/nbscan_p0b.py`, run 2026-12-02 on the user's
working copies (uncommitted edits included). Cell numbers are positions in
the notebook's cell list (code and markdown), as nbscan prints them.
**Limitation:** B1 lists the cells that CALL `reward_transform`. Later
cells in the same notebook that use the transformed graph (`pdf`, `sample`,
`serialize`, printing) can change too.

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

**B4, moment-matching estimators** (`method_of_moments`,
`probability_matching`; amplified where the model is constant): 13 cells in
2 notebooks.
- `tutorial/_maybe_trash_method-of-moments.ipynb` [9, 28, 37, 43, 49, 53, 66, 74, 75]
- `tutorial/method-of-moments.ipynb` [8, 17, 29, 35]

**B3, moment-type read-outs** (last digits, CONSTANT graphs only; the scan
cannot tell constant from parameterized graphs, so it over-lists): 93 cells
in 23 notebooks.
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

Printed numbers in these cells may differ in the last digits. Notebooks
whose callbacks return duplicate targets (OI-138) may change by more; Batch
0 checks whether any do. Stored outputs are the user's to refresh.

## 10. Risks

- **The harness does not perturb enough on some platform**, so the gate
  passes trivially. Mitigated by positive controls on macOS AND Linux (the
  gate must fail on the base build; Batch 0.2, 0.2b and Batch 2) and by a
  self-test that compares against a no-op perturbation.
- **A gate case is probabilistic on the base build**: it might show one
  pattern by chance. Only its POSITIVE control is probabilistic; after the
  fix the assertion (one pattern) is deterministic. Batch 0.2 measures the
  base failure rate per seed.
- **An unexpected structural change** (tape length, edge set) would mean the
  merge relied on address order in a way §4.5 missed. The census checks both
  and stops the phase if they differ.
- **A bug in the fix that keeps the structure** (e.g. wrong `orig`): caught
  by the census magnitude bound (iii) and the accuracy check, not by
  attribution alone.
- **OI-138 graphs in users' models**: under D-9 (b) a model whose callback
  returns one target twice (non-adjacently) starts raising instead of
  computing, possibly wrongly. Batch 0 lists the known cases; the error
  message names the vertex and state.
- **Sentinel misuse**: an accidental dereference would read a zeroed static
  object silently. Mitigated by the never-dereferenced proof (§2.1), the
  `MallocScribble` run and ASan in phase 1.
- **Performance**: the key reads `v->index` on each merge comparison (a
  pointer chase). Measured in Batch 0.6, with a cached-key fallback and a
  user decision beyond it.
- **Amplified downstream changes** larger than expected (e.g. a fit test near
  its tolerance flips): D-1's attribution and magnitude rules plus the rerun
  policy apply. A statistically justified test fix needs the user's
  approval.
- **Linux**: new Linux-only last-ulp failures follow the D-3 rule. A
  Linux-specific qsort tie order that the old comparator hid should
  disappear, since the new comparator is a total order.
- **Serial gates** cost three 70-80 min runs plus census and benchmarks.
  There is no parallel shortcut until OI-135.
- **Master moves** during the phase: rebase, and retake the base baseline if
  `src/` or `tests/` changed.

## 11. Out of scope

- Cross-platform bit identity, D15, OI-128 and OI-132 (phase 1, per D-3 (a)).
- The parameterized builders, unless D-4 says otherwise.
- OI-138's fix if D-9 (a) is chosen; raising at construction time instead
  of the first read-out (phase 3) in either case.
- Retrofitting the harness into existing gates (phase 1, per D-6 (a)).
- Any change to the FFI, Python or C++ wrappers, or to the merge algorithm
  beyond §4.
- OpenMP/XLA non-determinism beyond the D-7 time box.
- The reward transform's `memcpy` observation (registered only).
- Notebook edits (the user's).

## 12. Review dispositions

### Round 1 (Opus, adversarial, v1 at `13725c8d`): CHANGES REQUIRED

1 blocker, 5 majors, 10 minors. Report:
`experiments/core_ssot/p0b_review1/REPORT.md`. The reviewer also confirmed
the site inventory, tape-length invariance, the sentinel mechanics, the
absence of other address-dependent orders, the ctypes counter's feasibility,
C11 validity, and the `compare.py` and workflow inputs.

| Finding | Disposition |
|---|---|
| B1 non-adjacent parallel edges wrong today; tie-break moves them | Verified from the probe logs. Registered OI-138. New §2.5, decision D-9 (recommended (a) + measured (b)/(c) proposal before Batch 2); census category; gate case asserts determinism only; D-5 refocused; §4.5, §9, §10 updated. Reported to the user up front. |
| M1 attribution without magnitude bound | Rule (iii) added (direct: max(base spread, 64 ulp); amplified: 2 × base spread); done-criterion 3 uses it. |
| M2 accuracy criterion fails by chance; mpmath cost | Criterion is now max(base max, 2 × base median); failure goes to the user; cap ~150 vertices or python-flint. |
| M3 vacuous self-test; no Linux positive control | Self-test compares against a no-op perturbation on a fixed, frees-free sequence; Batch 0.2b Linux positive control + dispatch §6.1. |
| M4 JIT routes and source mixing | §2.1 fact; JIT routes in the census, attributed by (i) only; `PHASIC_SOURCE_DIR` per side for every run. |
| M5 benchmark below master plan §4 | Coalescent 60k + 200k, two_island 20k, two-locus to the cap, FFI forward at 20k; time, tape length, peak RSS; expected RSS per size; stop + decision above 5%. |
| m1 discrete transform not index-ordered | Index-order check limited to the continuous transform. |
| m2 tape length not checkable in the gate | Moved to the census (de-risk accessor); parameterized byte identity via the named save route. |
| m3 SIZE_MAX sentinel not loud | Claim dropped; plain zeroed statics; backstops named. |
| m4 exact-commit CI vs Batch 3 commits | Final dispatch after Batch 3's last commit (§6.4). |
| m5 seeding of harness and gate | Harness uses its own RNGs; gate sample sites go into `reward_sample_sites.txt`. |
| m6 D-5 option (d) | Added and recommended. |
| m7 settle OI-128/132 with the counter; reclassification | Batch 0.3 uses the counter; §2.3 states the reclassification. |
| m8 citations | Corrected (:7432, :7802, :8198, :6631; `api/cpp/phasiccpp.h:1472-1485`; golden capture route and provenance; `test_gate_discretize_cpp.py`). |
| m9 notebook lists | B4 pattern added (13 cells, 2 notebooks); B1 limitation stated; nbsmoke `--src` matches the scan. |
| m10 operational gaps | Worktree/environment table, base-env command, `pyproject`/`pixi.lock` restore, explicit census waiver list. |

### User clarification (2026-12-02): at most one edge per target

The user stated that a vertex should have at most one edge to each other
vertex. Measured (`experiments/core_ssot/p0b_plan/probe_dup_edges.log`):
neither `add_edge` nor `Graph(callback)` checks; validation raises only for
ADJACENT duplicates because it checks the unsorted array instead of its
sorted copy; a non-adjacent duplicate passes (right by chance on an acyclic
graph, wrong inside a cycle). OI-138 reframed as a broken validation check;
D-9 now recommends (b) fixing the check (index-sorted, so every duplicate
raises), which also resolves D-5; summing duplicates (old (c)) is no longer
recommended because it contradicts the invariant.
