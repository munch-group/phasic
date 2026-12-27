#!/bin/bash
#SBATCH -c 1 --mem 4G --time 00:30:00 -o /home/kmt/phasic/.jobs/p1/b3/codec_smoke-%j.out
cd /home/kmt/phasic/.claude/worktrees/p1
P=.pixi/envs/default/bin/python
$P scripts/gate/runcap.py --mb 3500 --timeout 1500 -- $P scripts/bench/codec_latency.py --size 5 --reps 2 --tag smoke
$P scripts/gate/runcap.py --mb 3500 --timeout 1500 -- $P scripts/bench/codec_latency.py --size 8 --reps 1 --tag smoke
