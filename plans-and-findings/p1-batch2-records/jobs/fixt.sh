#!/bin/sh
#SBATCH -J p1b2fix
#SBATCH -c 1
#SBATCH --mem 6G
#SBATCH --time 00:30:00
#SBATCH --constraint gen5
#SBATCH -o /home/kmt/phasic/.jobs/p1/b2/fixt-%j.out
unset PHASIC_SOURCE_DIR
export HOME=/tmp/home_$SLURM_JOB_ID; mkdir -p $HOME
W=/home/kmt/phasic/.claude/worktrees/p1; PY=$W/.pixi/envs/default/bin/python
cd $W
$PY /home/kmt/phasic/scripts/gate/runcap.py --mb 5000 --timeout 1500 -- $PY -m pytest -p no:cacheprovider -q -x tests/pytest/test_gate_golden_p2.py 2>&1 | grep -E 'passed|failed|reference environment|Error' | head -8
