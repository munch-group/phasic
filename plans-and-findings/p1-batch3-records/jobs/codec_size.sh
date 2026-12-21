#!/bin/bash
#SBATCH -c 1 --mem 24G --time 02:00:00 -o /home/kmt/phasic/.jobs/p1/b3/codec_size-%j.out
cd /home/kmt/phasic/.claude/worktrees/p1
P=.pixi/envs/default/bin/python
for n in 11 12; do
$P scripts/gate/runcap.py --mb 22000 --timeout 3000 -- $P -c "
import sys,time; sys.path.insert(0,'scripts/bench'); import codec_latency as C
t=time.perf_counter(); g=C.build_two_locus($n); print('n=$n vertices', g.vertices_length(), 'build_s', round(time.perf_counter()-t,1), flush=True)"
done
