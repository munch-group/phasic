#!/bin/bash
# usage: gate_collect.sh GATE [-- compare.py options ...]
#
# Collects a gate submitted by gate_submit.sh (cluster plan §4.4, §6 Batch 2):
# 1. refuses while any of the gate's arrays is pending or running (exit 3), or
#    when squeue cannot say (exit 3);
# 2. checks every shard: a done-marker GATE/done/SIDE-I with rc=0 and
#    GATE/suite-SIDE-shardI/DONE. For each one missing it prints the Slurm
#    state (sacct) and the job's walls-job-log, and exits 1 after the list;
# 3. prints each task's state, elapsed time and peak memory (sacct);
# 4. merges each side into GATE/SIDE (merge_shards.py --prefix suite-SIDE-
#    --shards N; a merge folder from an earlier collect is replaced);
# 5. with two sides, runs compare.py GATE/<first side> GATE/<second side>
#    [compare.py options] and exits with its code.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
GATE="${1:-}"; [ $# -gt 0 ] && shift
[ "${1:-}" = "--" ] && shift
[ -n "$GATE" ] && [ -f "$GATE/gate.tsv" ] || { echo "gate_collect.sh: usage: gate_collect.sh GATE [-- compare options]; no GATE/gate.tsv" >&2; exit 2; }
GATE="$(cd "$GATE" && pwd)"
T="$GATE/gate.tsv"
if grep -q '^failed	' "$T"; then
  echo "gate_collect.sh: this gate was not fully submitted:" >&2; grep '^failed	' "$T" >&2; exit 2
fi
N="$(awk -F'\t' '$1=="shards"{print $2}' "$T")"
SIDES=($(awk -F'\t' '$1=="side"{print $2}' "$T"))
declare -A ID
while IFS=$'\t' read -r k n id; do [ "$k" = job ] && ID[$n]=$id; done < "$T"
for s in "${SIDES[@]}"; do [ -n "${ID[$s]:-}" ] || { echo "gate_collect.sh: no job id for side $s in gate.tsv" >&2; exit 2; }; done

# 1. live jobs
q="$(squeue -h -o '%F')"; qrc=$?
if [ $qrc -ne 0 ]; then echo "gate_collect.sh: squeue failed (exit $qrc); cannot tell whether the gate has ended" >&2; exit 3; fi
live=()
for s in "${SIDES[@]}"; do printf '%s\n' "$q" | grep -qx "${ID[$s]}" && live+=("$s:${ID[$s]}"); done
if [ ${#live[@]} -gt 0 ]; then echo "gate_collect.sh: still pending or running: ${live[*]}" >&2; exit 3; fi

# 2. every shard finished
bad=0
for s in "${SIDES[@]}"; do
  for i in $(seq 1 "$N"); do
    m="$GATE/done/$s-$i"; d="$GATE/suite-$s-shard$i/DONE"
    if [ -f "$m" ] && grep -q '^rc=0 ' "$m" && [ -f "$d" ]; then continue; fi
    bad=1
    echo "== MISSING: side $s shard $i (task ${ID[$s]}_$i): marker $( [ -f "$m" ] && cat "$m" || echo none ), DONE $( [ -f "$d" ] && echo yes || echo no )"
    sacct -n -P -X -j "${ID[$s]}_$i" -o JobID,State,ExitCode,Elapsed 2>&1 | sed 's/^/   sacct: /'
    walls-job-log "${ID[$s]}_$i" 2>&1 | tail -20 | sed 's/^/   log: /'
  done
done
[ $bad = 0 ] || { echo "gate_collect.sh: shards missing; nothing merged" >&2; exit 1; }

# 3. resources
for s in "${SIDES[@]}"; do
  echo "== side $s (array ${ID[$s]}): JobID|State|Elapsed|MaxRSS"
  sacct -n -P -j "${ID[$s]}" -o JobID,State,Elapsed,MaxRSS 2>&1 | grep -E '\.batch\||^[0-9]+_[0-9]+\|' | sed 's/^/   /'
done

# 4. merge
for s in "${SIDES[@]}"; do
  out="$GATE/$s"
  if [ -e "$out" ]; then
    if [ -f "$out/DONE" ] && grep -q '^merged from' "$out/DONE"; then rm -rf "$out"
    else echo "gate_collect.sh: $out exists and is not a merge folder; refusing to replace it" >&2; exit 2; fi
  fi
  python3 "$HERE/../merge_shards.py" "$GATE" "$out" --prefix "suite-$s-" --shards "$N" || exit 1
done

# 5. compare
if [ ${#SIDES[@]} -eq 2 ]; then
  python3 "$HERE/../compare.py" "$GATE/${SIDES[0]}" "$GATE/${SIDES[1]}" "$@"
  exit $?
fi
echo "gate_collect.sh: ${#SIDES[@]} side(s); merged, no comparison"
