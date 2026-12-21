# Refactor phase 1, Batch 3 records

- `cpp_probe-14246275.jsonl`: pmf_from_cpp against the Python-built model (probe, §4.11); script `jobs/cpp_probe.py`.
- `bench/cpp_two_deme-14246361.jsonl`: pmf_from_cpp baseline (`scripts/bench/cpp_latency.py`, job `jobs/cpp_baseline.sh`).
- `bench/codec_twolocus-<n>-<job>.jsonl`: codec latency baseline (`scripts/bench/codec_latency.py`, job `jobs/codec_baseline.sh`).
- `jobs/`: the job scripts (smoke and sizing runs included).

Tables and findings: plan §9, "Batch 3 step ...".
