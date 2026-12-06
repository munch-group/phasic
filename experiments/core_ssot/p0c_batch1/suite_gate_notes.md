# Batch 1 local suite gate (macOS, PHASIC_SOURCE_DIR unset)

- Baseline: /Users/kmt/phasic/.gate_p0c_base (master d13ec650, clean tree).
- Candidate: /Users/kmt/phasic/.gate_p0c_b1, started on 442b25de.
- compare.py with the four new files declared --new-file and the
  comment-only expect_change_batch1.tsv (any outcome change of an existing
  test fails): GATE PASS. 3399 -> 3486 passed, 0 failed, 85 skipped,
  28 xfailed in both; 87 new tests. Full output: suite_compare_base_vs_b1.txt;
  per-file status: suite_status_b1.tsv.
- Provenance "changed since start: commit" (442b25de -> 2e877a58): two
  commits were made during the run. They touch only
  .github/workflows/native-tests.yml and files under this directory
  (git diff --stat 442b25de 2e877a58); no source file changed, and the
  installed package hash is sha256:e33a3e94ec4e25dd at start and end.
