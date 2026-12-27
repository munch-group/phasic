#!/bin/sh
# Phase 1 Batch 2 step 3: re-run every registered generator on the D15 head
# (gen5), output outside the tree, for comparison with the committed
# Batch 1 reference fixtures.  usage: sbatch --array=0-9 gen.sh
#SBATCH -J p1b2gen
#SBATCH -c 2
#SBATCH --mem 8G
#SBATCH --time 01:00:00
#SBATCH --constraint gen5
#SBATCH -o /home/kmt/phasic/.jobs/p1/b2/old/gen/gen-%A_%a.out
set -u
unset PHASIC_SOURCE_DIR
export HOME=/tmp/home_$SLURM_JOB_ID; mkdir -p $HOME
W=/home/kmt/phasic/.claude/worktrees/p1; PY=$W/.pixi/envs/default/bin/python
cd $W
NAMES="golden_elimination routing_gate golden_p2 golden_p3 golden_p3_exceptions golden_p4 refusal_matrix api_pins fd_domain_steps_golden discretize_pins"
NAME=$(echo $NAMES | cut -d' ' -f$(( SLURM_ARRAY_TASK_ID + 1 )))
echo "task=$SLURM_ARRAY_TASK_ID name=$NAME node=$(hostname) cluster=${SLURM_CLUSTER_NAME:-?} head=$(git rev-parse --short HEAD) dirty=$(git status --short | wc -l)"
$PY -I scripts/fixtures/ab_check_install.py $W 2>&1 | tail -1
t0=$(date +%s)
$PY /home/kmt/phasic/scripts/gate/runcap.py --mb 7000 --timeout 3300 -- \
  $PY scripts/fixtures/golden.py $NAME --out /home/kmt/phasic/.jobs/p1/b2/old/gen/$NAME.json 2>&1 | tail -20
echo "rc=$? wall_s=$(( $(date +%s) - t0 ))"
