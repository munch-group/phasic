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
