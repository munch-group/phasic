# Batch 3 gate (serialize reader, D-9)

Candidate: 340e9e0a on refactor/p0c-core-fixes. Plan:
plans-and-findings/core-ssot-p0c-core-fixes-plan.md v8, sections 2.7 and
4.4, Batch 3 and gate plan row "Batch 3" (targeted: serialize and graph
cache). Decision D-9 option (a), signed off on 2026-12-06.

## Change (src/phasic/_graph_serialize.py)

- `_KNOWN_SERIALIZE_KEYS`: the 16 top-level keys serialize() writes. This is
  Batch 0.6's union over 12 graph kinds. The findings file says 13 kinds,
  but its log lists 12.
- from_serialized raises ValueError naming any other top-level key (for
  example `version`), saying the data may come from a newer phasic.
  - It runs after the existing missing-field check, so a dict with both
    problems keeps master's "missing required fields" message.
  - The nested weight_formula_tape is not checked key by key.
- Graph cache: unchanged code. Its existing except clause
  (graph_cache.py, load) wraps the ValueError in GraphCacheLoadError with
  ways out, so the entry is neither loaded nor silently rebuilt.
- Out of scope (plan section 4.4): deserialize_scc_synth (the SLURM
  work-unit reader) and GraphBuilder's JSON parser. The retired
  hierarchical_trace_cache builds its work units from serialize() output
  only (hierarchical_trace_cache.py:254-258, :334-338), so it is not
  affected.

## Tests and positive control (outside the suite, under runcap)

tests/pytest/test_serialize_unknown_keys.py has 25 tests:
- the key set;
- the producers' union;
- each of the 12 kinds accepted and re-serialized with equal arrays;
- a JSON round trip;
- unknown keys refused (version, another key, two keys, a non-string key,
  and a version key on every producer);
- the missing-field message kept;
- the nested tape not checked;
- a graph-cache entry planted with an unknown key under the current digest
  (review 6 N1), for `version` and another key: GraphCacheLoadError names
  the file, its cause is ValueError, the callback is not run and the file is
  kept; after the file is deleted, the rebuild is equal;
- an unplanted entry still hits.

Results:
- On the tip: 25 passed (tip_test_serialize_unknown_keys.log, run before
  one import moved inside a test; in the gate below: 25 passed).
- On master (p0c-base, d13ec650): 8 failed, 17 passed
  (positive_control_master_d13ec650.log).
  - The failures: seven DID NOT RAISE (four refusal cases, every-producer,
    and the two cache plants, so on master the planted entry loads
    silently), plus the ImportError for the new constant.
  - The 17 that pass show that master already accepts every producer's
    dict, so nothing that loaded before is refused now.

## Targeted gate (macOS, PHASIC_SOURCE_DIR unset)

- Files: the 49 test files that use serialize(), from_serialized, cache_key=
  or the graph cache (targeted_files.txt, from grep).
- Candidate: /Users/kmt/phasic/.gate_p0c_b3 (340e9e0a, clean, unchanged
  from start to end; installed package sha256:74b651597e89bc47).
- Baseline: /Users/kmt/phasic/.gate_p0c_base (master d13ec650), restricted
  to those files (compare.py --subset).
- Expected-change list: expect_change_local_targeted.tsv, the rows of
  ../p0c_batch2/expect_change_local.tsv in these files. There are none, so
  any outcome change fails the gate.
- Result: GATE PASS. No outcome change.
  - Passed: 847 -> 962, with 0 failed/error.
  - 13 skipped and 9 xfailed on both sides.
  - New tests: 115 (25 here, plus the Batch 1 files test_ffi_explicit_batch
    and test_p0c_native_fixes).
  - Test time: 6.2 -> 5.0 min.
- Records: suite_compare_base_vs_b3_targeted.txt,
  suite_status_b3_targeted.tsv.

## Verdict

The only new refusal is the one the plan approves (D-9 (a)). No other
outcome changed in the serialize and graph-cache tests. Batch 3 passes its
gate. The full local suite and Linux CI run on the final tip in Batch 4.
