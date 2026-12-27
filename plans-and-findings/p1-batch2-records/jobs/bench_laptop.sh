#!/usr/bin/env bash
# Batch 2 step 5, arm64: the D15 benchmark pairs on the user's laptop, the
# same families, sizes and forms as the x86 run (§9 "Batch 2 step 5").
#
#   bench_laptop.sh BEFORE_TREE AFTER_TREE OUTDIR [FAMILY ...]
#
# BEFORE_TREE: a checkout at d4fea05e, AFTER_TREE: the branch head (D15),
# each with its own environment built (pixi install; pixi run install-dev).
# FAMILY: any of coal43 coal50 island twolocus jp66 jp77 sj66 epoch formula
# sj77 (default: all, in that order; sj77 needs ~13 GB and runs ~1.5-2 h a
# job x 5 jobs, formula ~70 min x 3). Runs one pair at a time; quit the
# heavy apps first. Re-running skips pairs whose output exists.
# Forward families: one pair, N=5. SVGD families: the split form (D-3):
# K separate pairs, each its own file; compare with --split.
set -euo pipefail
[ $# -ge 3 ] || { sed -n '2,15p' "$0"; exit 2; }
A=$(cd "$1" && pwd); B=$(cd "$2" && pwd); OUT=$3; shift 3
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
PY=$B/.pixi/envs/default/bin/python
for t in "$A" "$B"; do [ -x "$t/.pixi/envs/default/bin/python" ] || { echo "no environment in $t"; exit 2; }; done
echo "before $(git -C "$A" rev-parse --short HEAD)  after $(git -C "$B" rev-parse --short HEAD)"
unset PHASIC_SOURCE_DIR

# name model size n reps mb K
SPECS="coal43 coal 43 5 3 12000 1
coal50 coal 50 5 3 12000 1
island island_c 20 5 3 12000 1
twolocus twolocus_c 10 5 3 12000 1
jp66 jointprob [6,6] 5 3 12000 1
jp77 jointprob [7,7] 5 3 12000 1
sj66 svgd_joint [6,6] 3 3 12000 3
epoch svgd_epoch [4,3] 3 3 12000 3
formula svgd_formula 10 3 1 12000 3
sj77 svgd_joint [7,7] 2 2 16000 5"
WANT=" ${*:-coal43 coal50 island twolocus jp66 jp77 sj66 epoch formula sj77} "

while read -r name model size n reps mb k; do
    case "$WANT" in *" $name "*) ;; *) continue;; esac
    for j in $(seq 0 $((k - 1))); do
        o="$OUT/$name-$j.jsonl"
        [ -s "$o" ] && { echo "skip $o (exists)"; continue; }
        echo "== $name job $j/$k: $model $size n=$n reps=$reps  $(date +%H:%M:%S)"
        "$PY" "$B/scripts/bench/bench.py" pair --a "$A" --b "$B" --model "$model" --size "$size" \
            --n "$n" --reps "$reps" --out "$o.part" --tag d15-arm64 --mb "$mb" --timeout 7200
        mv "$o.part" "$o"
    done
done <<< "$SPECS"

echo "== results (B/A: >1 means after is slower)"
for name in coal43 coal50 island twolocus jp66 jp77; do
    [ -s "$OUT/$name-0.jsonl" ] && "$PY" "$B/scripts/bench/compare.py" "$OUT/$name-0.jsonl" | tail -1
done
for name in sj66 epoch formula sj77; do
    ls "$OUT/$name"-*.jsonl >/dev/null 2>&1 && "$PY" "$B/scripts/bench/compare.py" "$OUT/$name"-*.jsonl --split | tail -1
done
