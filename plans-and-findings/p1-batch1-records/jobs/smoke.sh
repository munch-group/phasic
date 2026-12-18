#!/bin/sh
#SBATCH -J p1smoke
#SBATCH -c 2
#SBATCH --mem 4G
#SBATCH --time 00:30:00
#SBATCH --constraint gen5
#SBATCH -o /home/kmt/phasic/.jobs/p1/b1/tests/smoke-%j.out
set -u
unset PHASIC_SOURCE_DIR
export HOME=/tmp/home_$SLURM_JOB_ID; mkdir -p $HOME
echo "node=$(hostname) affinity=$(nproc)"
for TREE in /home/kmt/phasic/.claude/worktrees/p1 /home/kmt/phasic; do
  PY=$TREE/.pixi/envs/default/bin/python; cd $TREE
  N=10; [ "$TREE" = /home/kmt/phasic ] && N=3
  for i in $(seq $N); do
    r=$($PY /home/kmt/phasic/scripts/gate/runcap.py --mb 3000 --timeout 600 -- $PY -m pytest tests/pytest/test_scc_parallelism_smoke.py -q -p no:cacheprovider -k warm_path 2>&1)
    echo "$TREE run$i: $(echo "$r" | grep -E '[0-9]+ (passed|failed)' | tail -1) $(echo "$r" | grep -o 'ratio [0-9.]*' | head -1)"
  done
done
