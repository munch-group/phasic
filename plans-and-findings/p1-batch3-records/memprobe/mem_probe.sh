#!/bin/bash
#SBATCH -c 1 --mem 8G --time 00:45:00 -o /home/kmt/phasic/.jobs/p1/b3/mem_probe-%j.out
cd /home/kmt/phasic/.claude/worktrees/p1
P=.pixi/envs/default/bin/python
S=plans-and-findings/p1-batch3-records/memprobe/mem_probe.py
for m in callback manual clone; do
$P scripts/gate/runcap.py --mb 7000 --timeout 900 -- $P $S $m 9 5
done
