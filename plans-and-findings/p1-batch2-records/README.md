# Phase 1 Batch 2 records (D15 and D-1)

Evidence for §9 "Batch 2" of
[core-ssot-p1-inventory-gates-plan.md](../core-ssot-p1-inventory-gates-plan.md).
All jobs gen5, 1 CPU (the box's limit on 2026-12-18), worktree p1.

- `build-13966334.out`: before build (`d4fea05e`): `.text` hash, FMA count,
  installed top-level files (the 8 orphan entries).
- `build-13966372.out`: after build (`6019eb1f`, same directory): `.text`
  hash equal, FMA 0, no top-level entries.
- `valdiff_b2.txt`: the 10 generators re-run on `6019eb1f` (array
  13966380) against the committed Batch 1 reference files: values and meta
  byte-identical in every group; only `reference` (box image) and
  `provenance` differ.
- `checks-13966381.out`: tests touched by the change (49 passed); FMA
  listing of the x86 targets (`fma_after.json`, all 0); the Rcpp stubs at
  `-march=x86-64-v3`, pre-D15 examples (`stub_v3_a.json`) against the D15
  examples (`stub_v3_b.json`); the `phasic.c` control; the ASan script.
- `fixt-13966475.out`: `test_gate_golden_p2` on the new box image fails with
  "reference environment changed" (not a value change).
- `jobs/`: the job scripts (`valdiff_b2.py` compares the fixtures).
- `old-image/`: the same steps on the reference image (GCC 13.3), the
  record that counts: before/after builds (13967027, 13967028), the pre-D15
  benchmark tree (13967403), generator comparison (`valdiff_b2.txt`,
  IDENTICAL), checks (13967030).
- `bench/`: step 5, x86 benchmark pairs (2026-12-19, 2 CPUs, cn-1052):
  the split-form SVGD reruns per D-3 (arrays 13969827, 13969828, 13969833,
  13969834). `bench/first/`: the first submission (arrays 13969162-4); its
  forward families count, its SVGD files do not (wrong form). Compare with
  `scripts/bench/compare.py FILES [--split]`. Job script `jobs/bench.sh`.
- `ab-50473260458/`: step 4, the golden-ab `fma=report` run (both legs):
  FMA listings before/after, fingerprints, commits, spread summaries. The
  full outputs and per-value diffs stay in `~/phasic/.p1_artifacts/50473260458/`.
  `jobs/make_d15.py` writes `tests/pytest/data/ab_exceptions/d15.json` from
  them.
- `ab-50486744684/`: step 4, the enforced re-run (`change=d15`,
  `fma=enforce`, after_ref `325c4fda`): FMA listings, fingerprints, commits,
  spread summaries, and `ab_result.json` (failures, listed count).
- `gate_collect.txt`: the Batch 2 suite gate collected against the stored
  base (GATE PASS); `jobs/gate_args.txt` the submit options.
