#!/bin/sh
# Phase 1 Batch 2 step 5: D15 benchmark pairs, before (p1-pre, d4fea05e) vs
# after (p1, D15 head), interleaved in one job (§4.9, D-3).
# usage: sbatch --array=... --mem M --export=ALL,SPECS="<line>;<line>;..." bench.sh
#   each spec line: "MODEL SIZE N REPS MB"; array task i takes line i (0-based)
#   for split pairs the same line is repeated K times.
#SBATCH -J p1b2bench
#SBATCH -c 2
#SBATCH --time 02:00:00
#SBATCH --constraint gen5
#SBATCH -o /home/kmt/phasic/.jobs/p1/b2/bench/bench-%A_%a.out
set -u
unset PHASIC_SOURCE_DIR
export HOME=/tmp/home_$SLURM_JOB_ID; mkdir -p $HOME
A=/home/kmt/phasic/.claude/worktrees/p1-pre; B=/home/kmt/phasic/.claude/worktrees/p1
PY=$B/.pixi/envs/default/bin/python
set -- $(echo "$SPECS" | cut -d';' -f$(( SLURM_ARRAY_TASK_ID + 1 )))
MODEL=$1; SIZE=$2; N=$3; REPS=$4; MB=$5
case "$SIZE" in *x*) S="[$(echo $SIZE | tr x ,)]";; *) S=$SIZE;; esac
O=/home/kmt/phasic/.jobs/p1/b2/bench/$MODEL-$SIZE-$SLURM_ARRAY_JOB_ID-$SLURM_ARRAY_TASK_ID.jsonl
echo "model=$MODEL size=$S n=$N reps=$REPS node=$(hostname) a=$(git -C $A rev-parse --short HEAD) b=$(git -C $B rev-parse --short HEAD) $(date -u +%H:%M:%S)"
t0=$(date +%s)
$PY $B/scripts/bench/bench.py pair --a $A --b $B --model $MODEL --size "$S" --n $N --reps $REPS --out $O --tag d15 --mb $MB --timeout 6600 2>&1 | grep -E "failed|Error|Traceback" | head
echo "wall_s=$(( $(date +%s) - t0 )) out=$O lines=$(wc -l < $O)"
