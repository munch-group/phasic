# Refactor phase 1: handoff after the Batch 1 gate (2026-12-18)

State for a fresh session started from a new clone of the GitHub repository.

## Where things are

- Branch `refactor/p1-inventory-gates` (contains `plan/p1-inventory-gates`).
  The head carrying this file is the handoff point.
- Sub-plan: `plans-and-findings/core-ssot-p1-inventory-gates-plan.md`
  (v10, signed off). §6 lays out the batches; §9 is the execution record.
  Read §9's "Batch 1 gate: PASSED" section first.
- Tracker: `OPEN-ITEMS.md` (OI-167 to OI-176 are this phase's findings).
- Batch 1 evidence: `plans-and-findings/p1-batch1-records/` (README there).
- Cluster gate tools: `scripts/gate/` and `scripts/gate/slurm/` on master
  equal the tools commit `c9d0f0e7` the plan names; `scripts/README.md`
  has the gate commands.

## Batch 1 outcome (signed off by the user 2026-12-18)

- Ten golden fixtures generated on the reference host (gen5, cluster
  genomedk), deterministic across nodes, OMP counts and allocations; the
  mutation check catches a changed value in each.
- D-4 tolerance bounds set from measured spreads (ubuntu-latest GCC 15,
  macOS arm64 Apple clang): elim 1.5e-12, mpfr 4e-14, libm 1e-13,
  fd 1.1e-4, s 1e-15 (`DEFAULT_CLASSES`, `tests/pytest/_golden_common.py`).
- Suite gate accepted with one listed failure (OI-176, a load-dependent
  timing test that fails on master too).
- D-9 corpus axes: 130 covered, 39 n/a, 71 accepted gaps, after the SCC
  and joint-with-rewards gaps were closed with new fixture groups.
- OI-128 closed by the D-7 conversion.
- Tools added: `scripts/fixtures/spread_local.sh` (spread on a local
  machine; macOS runners did not start in CI), `spread_summary.py`,
  `spread_tests.txt` (shared with `.github/workflows/golden-ab.yml`).

## Next

Batch 2 of the sub-plan (D15, orphan libraries), as §6 lays out, with the
test gate after it. Its prerequisites (the Batch 1 gate) are met.

## Not in git (kept outside the clone by the user)

- The stored setup-A gate base, expected at
  `~/phasic/.gate_a2_base_cd3ffe72/base` (master `cd3ffe72`; the plan's
  setup-A gates compare against it). If it is missing, run the gate with
  both sides in one submission (setup B), or regenerate the base as
  `scripts/README.md` describes.
- `.pixi/` environments: rebuilt with `pixi install` and
  `pixi run install-dev`, as a Slurm job, never in the session.

## Open follow-ups from Batch 1

- OI-176: make `test_scc_parallelism_smoke`'s warm-path test load-proof.
- The macOS leg of `golden-ab.yml` (capacity-limited GitHub runners); the
  laptop measurement stands in for it.
- `test/scale-control` is a never-merge positive control branch (scale
  tier), documented in `cluster-dev-environment-findings.md`.
