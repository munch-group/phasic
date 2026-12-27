#!/bin/sh
# Determinism reruns, one array task per generator (no heap perturbation:
# the reference run did that). Compare each output with the reference
# fixture in tests/pytest/data/<name>.json.
# usage: sbatch -c N --array=0-9 --export=ALL,TAG=<tag>,OMPS="4 1" det_array.sh
#SBATCH -J p1det
#SBATCH --mem 8G
#SBATCH --time 02:00:00
#SBATCH --constraint gen5
#SBATCH -o /home/kmt/phasic/.jobs/p1/b1/det/detarr-%A_%a.out
set -u
unset PHASIC_SOURCE_DIR
W=/home/kmt/phasic/.claude/worktrees/p1; PY=$W/.pixi/envs/default/bin/python
O=/home/kmt/phasic/.jobs/p1/b1/det; mkdir -p $O
cd $W
NAMES="golden_elimination routing_gate golden_p2 golden_p3 golden_p3_exceptions golden_p4 refusal_matrix api_pins fd_domain_steps_golden discretize_pins"
NAME=$(echo $NAMES | cut -d' ' -f$(( SLURM_ARRAY_TASK_ID + 1 )))
echo "task=$SLURM_ARRAY_TASK_ID name=$NAME node=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?}"
for omp in $OMPS; do
  t0=$(date +%s)
  $PY /home/kmt/phasic/scripts/gate/runcap.py --mb 7000 --timeout 6900 -- \
    $PY scripts/fixtures/golden.py $NAME --omp $omp --perturb 0 --out $O/$NAME.$TAG.omp$omp.json 2>&1 | tail -4
  echo "omp=$omp rc=$? wall_s=$(( $(date +%s) - t0 ))"
done
