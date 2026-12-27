#!/bin/sh
# task 0: mutation check of every fixture; task 1: full refusal matrix CLI.
#SBATCH -J p1mut
#SBATCH -c 2
#SBATCH --mem 8G
#SBATCH --time 01:00:00
#SBATCH --constraint gen5
#SBATCH -o /home/kmt/phasic/.jobs/p1/b1/tests/mut-%A_%a.out
set -u
unset PHASIC_SOURCE_DIR
W=/home/kmt/phasic/.claude/worktrees/p1; PY=$W/.pixi/envs/default/bin/python
cd $W
export HOME=/tmp/home_$SLURM_JOB_ID; mkdir -p $HOME
echo "task=$SLURM_ARRAY_TASK_ID node=$(hostname)"
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then
  $PY /home/kmt/phasic/scripts/gate/runcap.py --mb 7000 --timeout 3300 -- $PY -E -s scripts/fixtures/mutation_check.py 2>&1 | grep -E "^(PASS|FAIL)|Error|runcap" | tail -30
else
  $PY /home/kmt/phasic/scripts/gate/runcap.py --mb 7000 --timeout 3300 -- $PY -E -s scripts/fixtures/refusal_matrix.py --compare 2>&1 | tail -15
fi
