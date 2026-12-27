#!/bin/bash
#SBATCH -J p1trial
#SBATCH -c 4
#SBATCH --mem 8G
#SBATCH --time 00:40:00
#SBATCH --constraint gen5
#SBATCH -o /home/kmt/phasic/.jobs/p1/b1/ref/trial-%j.out
unset PHASIC_SOURCE_DIR
export HOME=/tmp/home_$SLURM_JOB_ID; mkdir -p $HOME
W=/home/kmt/phasic/.claude/worktrees/p1; PY=$W/.pixi/envs/default/bin/python; RC=/home/kmt/phasic/scripts/gate/runcap.py
O=/home/kmt/phasic/.jobs/p1/b1/trial; mkdir -p $O
cd $W; echo "node=$(hostname)"
for spec in "_golden_elimination.py scc_extra" "_golden_p4.py joint joint_scc"; do
  set -- $spec; f=$1; shift
  t0=$(date +%s)
  $PY $RC --mb 7000 --timeout 1500 -- $PY -E -s tests/pytest/$f --out $O/${f%.py}.json --groups "$@" --perturb 0 2>&1 | tail -15
  echo "$f rc=$? wall_s=$(( $(date +%s) - t0 ))"
done
