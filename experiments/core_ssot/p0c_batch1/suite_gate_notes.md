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

# Linux (CI), per test against master run 47556603186

Shards merged with merge_shards.py (copied from the Batch 0 de-risk
branch), compared with the same compare.py arguments as above.

- Run 47643151139 (source 442b25de): GATE PASS, 0 outcome changes,
  3271 -> 3358 passed, 87 new (suite_compare_linux_base_vs_b1.txt). Its
  CTest job failed only because the new executables were not built
  (fixed in 2e877a58).
- Run 47650602917 (final tip e2b682b3): every job green. GATE PASS,
  0 outcome changes, same counts (suite_compare_linux_base_vs_b1_final.txt).
  CTest 10 of 10 passed on Linux: test_c, test_cpp, test_cpp_p0c_pins
  and the seven D-2 assignment cases.
- Test time: master 82.1 min; 96.6 min and 89.1 min in the two tip runs.
  The increase sits in the heavy SVGD/MCMC files, which Batch 1 does not
  touch, and is not seen locally (macOS 65.2 -> 64.3 min, the same files
  equal or faster); read as runner variance. The one test near the
  600 s timeout (test_exposure_shifts_posterior_inverse_to_alpha) was
  573 s on master, 575 s in the first tip run.
