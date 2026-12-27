#!/bin/sh
# Reference fixtures on gen5, one array task per registered generator.
# usage: sbatch --array=0-9 ref.sh
#SBATCH -J p1ref
#SBATCH -c 4
#SBATCH --mem 8G
#SBATCH --time 02:00:00
#SBATCH --constraint gen5
#SBATCH -o /home/kmt/phasic/.jobs/p1/b1/ref/ref-%A_%a.out
set -u
unset PHASIC_SOURCE_DIR
W=/home/kmt/phasic/.claude/worktrees/p1; PY=$W/.pixi/envs/default/bin/python
cd $W
NAMES="golden_elimination routing_gate golden_p2 golden_p3 golden_p3_exceptions golden_p4 refusal_matrix api_pins fd_domain_steps_golden discretize_pins"
NAME=$(echo $NAMES | cut -d' ' -f$(( SLURM_ARRAY_TASK_ID + 1 )))
EXTRA=""
[ "$NAME" = api_pins ] && EXTRA="--write-pickles tests/pytest/data/pickles"
echo "task=$SLURM_ARRAY_TASK_ID name=$NAME node=$(hostname) cluster=${SLURM_CLUSTER_NAME:-?}"
$PY -I scripts/fixtures/ab_check_install.py $W 2>&1 | tail -1
t0=$(date +%s)
$PY /home/kmt/phasic/scripts/gate/runcap.py --mb 7000 --timeout 6900 -- \
  $PY scripts/fixtures/golden.py $NAME $EXTRA 2>&1 | tail -40
echo "rc=$? wall_s=$(( $(date +%s) - t0 ))"
if [ "$NAME" = api_pins ]; then
  $PY /home/kmt/phasic/scripts/gate/runcap.py --mb 4000 --timeout 600 -- \
    $PY -E -s tests/pytest/_golden_api_pins.py --cache-keys tests/pytest/data/graph_cache_keys.json 2>&1 | tail -5
fi
