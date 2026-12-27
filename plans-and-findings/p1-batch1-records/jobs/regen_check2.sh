#!/bin/bash
#SBATCH -J p1rchk2
#SBATCH -c 4
#SBATCH --mem 8G
#SBATCH --time 01:30:00
#SBATCH --constraint gen5
#SBATCH -o /home/kmt/phasic/.jobs/p1/b1/ref/rchk2-%j.out
unset PHASIC_SOURCE_DIR
export HOME=/tmp/home_$SLURM_JOB_ID; mkdir -p $HOME
W=/home/kmt/phasic/.claude/worktrees/p1; PY=$W/.pixi/envs/default/bin/python; RC=/home/kmt/phasic/scripts/gate/runcap.py
cd $W; echo "node=$(hostname)"
$PY -I /home/kmt/phasic/.jobs/p1/b1/valdiff.py $W
$PY scripts/fixtures/corpus_axes.py | tail -2
$PY scripts/fixtures/corpus_axes.py --summary | tail -12
$PY $RC --mb 7000 --timeout 3000 -- $PY scripts/fixtures/mutation_check.py 2>&1 | grep -v '^PASS' | tail -5
$PY $RC --mb 7000 --timeout 3000 -- $PY scripts/fixtures/mutation_check.py 2>&1 | grep -c '^PASS'
for f in test_golden_common test_gate_corpus_axes test_gate_golden_elimination test_gate_golden_p4 test_gate_refusal_matrix; do
  echo "== $f"; $PY $RC --mb 7000 --timeout 1800 -- $PY -m pytest -p no:cacheprovider -q tests/pytest/$f.py 2>&1 | tail -2
done
