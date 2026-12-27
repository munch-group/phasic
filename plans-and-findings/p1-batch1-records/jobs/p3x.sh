#!/bin/sh
#SBATCH -J p1p3x
#SBATCH -c 4
#SBATCH --mem 8G
#SBATCH --time 00:40:00
#SBATCH --constraint gen5
#SBATCH -o /home/kmt/phasic/.jobs/p1/b1/ref/p3x-%j.out
set -u
unset PHASIC_SOURCE_DIR
export HOME=/tmp/home_$SLURM_JOB_ID; mkdir -p $HOME
W=/home/kmt/phasic/.claude/worktrees/p1; PY=$W/.pixi/envs/default/bin/python; RC=/home/kmt/phasic/scripts/gate/runcap.py
cd $W; echo "node=$(hostname)"
$PY $RC --mb 7000 --timeout 1800 -- $PY scripts/fixtures/golden.py golden_p3_exceptions 2>&1 | tail -5
git diff --stat -- tests/pytest/data/golden_p3_exceptions.json
git diff -U0 -- tests/pytest/data/golden_p3_exceptions.json | grep '^[-+] ' | head
$PY $RC --mb 7000 --timeout 1800 -- $PY -m pytest -p no:cacheprovider -q tests/pytest/test_gate_golden_p3_exceptions.py 2>&1 | tail -3
$PY $RC --mb 7000 --timeout 1800 -- $PY scripts/fixtures/mutation_check.py 2>&1 | grep -i "p3_exc\|summary\|caught\|FAIL" | head
