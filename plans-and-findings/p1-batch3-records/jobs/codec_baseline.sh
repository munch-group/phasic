#!/bin/bash
# §4.10 baseline: codec latency, two-locus StateIndexer model.
# usage: sbatch codec_baseline.sh SIZE REPS TAG
#SBATCH -c 1 --mem 12G --time 02:00:00 -o /home/kmt/phasic/.jobs/p1/b3/codec_baseline-%j.out
cd /home/kmt/phasic/.claude/worktrees/p1
P=.pixi/envs/default/bin/python
OUT=plans-and-findings/p1-batch3-records/bench/codec_twolocus-$1-$SLURM_JOB_ID.jsonl
$P scripts/gate/runcap.py --mb 10000 --timeout 7000 -- $P scripts/bench/codec_latency.py --size $1 --reps $2 --out $OUT --tag $3
