# Refactor phase 1, Batch 1: committed records

Compact copies of the evidence cited in §9 of
`core-ssot-p1-inventory-gates-plan.md`, kept in git so nothing the plan
relies on lives only in the git-ignored `~/phasic/.jobs/` or
`~/phasic/.p1_artifacts/`.

- `gate_collect.txt`: the setup-A cluster suite gate on `44580520`
  (`gate_collect.sh` output; the one failure is OI-176).
- `expect_change.tsv`: the test ids declared retired before that gate
  (`compare.py --expect-change`).
- `spread/`: per-class spread summaries (`scripts/fixtures/spread_summary.py`)
  and runner fingerprints for the two ubuntu-latest A/B runs (GitHub run ids
  in the names) and the macOS laptop run (`spread_local.sh`). Note: the
  ubuntu FD figure is only the last FD group's (the per-group report fix came
  after those runs); see §9.
- `jobs/`: the Slurm job scripts used for the reference fixtures
  (`ref.sh`, array 0-9 over the registered generators), determinism
  (`det_array.sh`, `cmpdet.py`), the gate test files (`tests.sh`), the
  mutation check (`mut.sh`), the OI-176 reruns (`smoke.sh`), the trial and
  regeneration checks (`trial.sh`, `p3x.sh`, `regen_check2.sh`,
  `valdiff.py`) and the `spread_local.sh` test (`spreadtest.sh`). They
  hard-code paths under `/home/kmt/phasic`; adapt before reuse.
