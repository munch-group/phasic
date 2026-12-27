#!/bin/bash
#SBATCH -c 2 --mem 6G --time 01:00:00 -o /home/kmt/phasic/.jobs/p1/b3/cpp_probe-%j.out
cd /home/kmt/phasic/.claude/worktrees/p1
P=.pixi/envs/default/bin/python
$P scripts/gate/runcap.py --mb 5000 --timeout 3000 -- $P plans-and-findings/p1-batch3-records/jobs/cpp_probe.py 5 44
