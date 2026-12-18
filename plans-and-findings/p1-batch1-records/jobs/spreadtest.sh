#!/bin/bash
#SBATCH -J p1spr
#SBATCH -c 4
#SBATCH --mem 8G
#SBATCH --time 00:40:00
#SBATCH -o /home/kmt/phasic/.jobs/p1/b1/tests/spread-%j.out
export HOME=/tmp/home_$SLURM_JOB_ID; mkdir -p $HOME; export PATH=/home/kmt/.pixi/bin:$PATH
W=/home/kmt/phasic/.claude/worktrees/p1; O=/home/kmt/phasic/.jobs/p1/b1/spread_out_$SLURM_JOB_ID
echo "node=$(hostname)"
bash $W/scripts/fixtures/spread_local.sh --ref $(git -C $W rev-parse HEAD) --out $O --tree $W --remote none \
  --mb 7000 --timeout 1800 --tests /home/kmt/phasic/.jobs/p1/b1/spread_small.txt
echo "script rc=$?"; ls $O; (cd $O && shasum -a 256 -c --quiet SHA256SUMS && echo sums ok)
