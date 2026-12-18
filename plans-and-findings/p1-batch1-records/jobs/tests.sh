#!/bin/sh
# One gate test file per array task, memory-capped; records time and peak RSS.
# usage: sbatch --array=0-12 tests.sh
#SBATCH -J p1test
#SBATCH -c 4
#SBATCH --mem 8G
#SBATCH --time 01:00:00
#SBATCH --constraint gen5
#SBATCH -o /home/kmt/phasic/.jobs/p1/b1/tests/t-%A_%a.out
set -u
unset PHASIC_SOURCE_DIR
W=/home/kmt/phasic/.claude/worktrees/p1; PY=$W/.pixi/envs/default/bin/python
cd $W
export HOME=/tmp/home_$SLURM_JOB_ID; mkdir -p $HOME
FILES="test_golden_common test_gate_golden_elimination test_gate_routing test_gate_golden_p2 test_gate_golden_p3 test_gate_golden_p3_exceptions test_gate_golden_p4 test_gate_refusal_matrix test_gate_api_pins test_gate_corpus_axes test_fd_domain_steps test_gate_discretize_pins test_gate_discretize_cpp"
F=$(echo $FILES | cut -d' ' -f$(( SLURM_ARRAY_TASK_ID + 1 )))
echo "file=$F node=$(hostname)"
t0=$(date +%s)
$PY /home/kmt/phasic/scripts/gate/runcap.py --mb 7000 --timeout 3300 -- \
  $PY -m pytest tests/pytest/$F.py -q -p no:cacheprovider --durations=5 2>&1 | tail -40
echo "wall_s=$(( $(date +%s) - t0 ))"
