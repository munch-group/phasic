#!/bin/bash
# §4.11 baseline: pmf_from_cpp, two-deme model, 5 cold processes per (size, kind).
#SBATCH -c 2 --mem 8G --time 01:30:00 -o /home/kmt/phasic/.jobs/p1/b3/cpp_baseline-%j.out
cd /home/kmt/phasic/.claude/worktrees/p1
P=.pixi/envs/default/bin/python
OUT=plans-and-findings/p1-batch3-records/bench/cpp_two_deme-$SLURM_JOB_ID.jsonl
for i in 0 1 2 3 4; do for s in 44 199 345; do for d in "" --discrete; do
$P scripts/gate/runcap.py --mb 7000 --timeout 1200 -- $P scripts/bench/cpp_latency.py --size $s $d --calls 5 --out $OUT --tag b3:$i
done; done; done
