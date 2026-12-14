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
#    --shards N, N the side's own shard count, plus 1 for a gate with --wide,
#    whose extra shard N+1 is its own job "jobwide", plus S for a gate with S
#    --scale specs, whose shards N+W+1..N+W+S are their own jobs "jobscale";
#    a merge folder from an earlier collect is replaced);
# 5. with two or more sides, runs compare.py GATE/<first side> GATE/<side>
#    [compare.py options] for every other side, and exits 0 only if each
#    comparison does (otherwise with the first non-zero code). Without
#    options compare.py's default rule applies, which accepts failed->passed
#    and skipped->passed; for an identity gate (same commit on every side)
#    pass "-- --expect-change EMPTY" (an empty file): any change then fails.
#    A gate submitted with --base SIDE_DIR (setup A) is instead compared side
#    by side with that stored base, after gate_match.py finds the settings
#    equal again (exit 2 when not), with one side or more.
#    After each comparison, resources.py reports per-file peak memory and
#    time changes (report only: it never changes the exit code).
# Before merging it refuses (exit 2) when a scale shard's file ran no tests (all
# skipped or none collected), and when a shard lists untracked test files
# (run_suite.sh does not run them, so the side would pass without them).
# Merging and comparing use the gate's own copy of the tools (GATE/tools, made
# by gate_submit.sh), so a gate is judged by the tools that ran it. A gate
# from before that copy uses the scripts beside this one, with a warning when
# they are not from the tools checkout in gate.tsv.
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
declare -A ID NS
# a side's own shard count is column 5 of its side line (gates from before it: the shards line)
# (awk -F'\t', not read: read with IFS=tab merges the empty commit field of a tree outside git)
while read -r n ns; do NS[$n]=${ns:-$N}; done < <(awk -F'\t' '$1=="side"{print $2, $5}' "$T")
declare -A IDW TOT
while IFS=$'\t' read -r k n id; do [ "$k" = job ] && ID[$n]=$id; [ "$k" = jobwide ] && IDW[$n]=$id; done < "$T"
for s in "${SIDES[@]}"; do [ -n "${ID[$s]:-}" ] || { echo "gate_collect.sh: no job id for side $s in gate.tsv" >&2; exit 2; }; done
# with --wide every side has an extra shard N+1 (its own job, "jobwide")
WIDE_ON=0; grep -q '^wide	' "$T" && WIDE_ON=1
# with --scale every side has S extra shards N+W+1..N+W+S (one job each, "jobscale")
SC="$(awk -F'\t' '$1=="scale"' "$T" | wc -l)"
declare -A IDS_SC
while IFS=$'\t' read -r n j id; do IDS_SC[$n,$j]=$id; done < <(awk -F'\t' '$1=="jobscale"{print $2 "\t" $3 "\t" $4}' "$T")
for s in "${SIDES[@]}"; do
  TOT[$s]=$(( NS[$s] + WIDE_ON + SC ))
  [ $WIDE_ON = 0 ] || [ -n "${IDW[$s]:-}" ] || { echo "gate_collect.sh: no wide job id for side $s in gate.tsv" >&2; exit 2; }
  for j in $(seq 1 "$SC"); do
    [ -n "${IDS_SC[$s,$j]:-}" ] || { echo "gate_collect.sh: no scale job $j id for side $s in gate.tsv" >&2; exit 2; }
  done
done
taskid() {  # side, shard -> the Slurm task id
  if [ "$2" -gt $(( NS[$1] + WIDE_ON )) ]; then echo "${IDS_SC[$1,$(( $2 - NS[$1] - WIDE_ON ))]}_$2"
  elif [ $WIDE_ON = 1 ] && [ "$2" -gt "${NS[$1]}" ]; then echo "${IDW[$1]}_$2"; else echo "${ID[$1]}_$2"; fi
}
extra_ids() {  # side -> its wide and scale job ids, comma-separated (empty without)
  local o="${IDW[$1]:-}" j
  for j in $(seq 1 "$SC"); do o="${o:+$o,}${IDS_SC[$1,$j]}"; done
  printf '%s' "$o"
}

# 1. live jobs
q="$(squeue -h -o '%F')"; qrc=$?
if [ $qrc -ne 0 ]; then echo "gate_collect.sh: squeue failed (exit $qrc); cannot tell whether the gate has ended" >&2; exit 3; fi
live=()
for s in "${SIDES[@]}"; do
  printf '%s\n' "$q" | grep -qx "${ID[$s]}" && live+=("$s:${ID[$s]}")
  [ -n "${IDW[$s]:-}" ] && printf '%s\n' "$q" | grep -qx "${IDW[$s]}" && live+=("$s-wide:${IDW[$s]}")
  for j in $(seq 1 "$SC"); do
    printf '%s\n' "$q" | grep -qx "${IDS_SC[$s,$j]}" && live+=("$s-scale$j:${IDS_SC[$s,$j]}")
  done
done
if [ ${#live[@]} -gt 0 ]; then echo "gate_collect.sh: still pending or running: ${live[*]}" >&2; exit 3; fi

# 2. every shard finished
bad=0
for s in "${SIDES[@]}"; do
  for i in $(seq 1 "${TOT[$s]}"); do
    m="$GATE/done/$s-$i"; d="$GATE/suite-$s-shard$i/DONE"
    if [ -f "$m" ] && grep -q '^rc=0 ' "$m" && [ -f "$d" ]; then continue; fi
    bad=1
    echo "== MISSING: side $s shard $i (task $(taskid "$s" "$i")): marker $( [ -f "$m" ] && cat "$m" || echo none ), DONE $( [ -f "$d" ] && echo yes || echo no )"
    sacct -n -P -X -j "$(taskid "$s" "$i")" -o JobID,State,ExitCode,Elapsed 2>&1 | sed 's/^/   sacct: /'
    walls-job-log "$(taskid "$s" "$i")" 2>&1 | tail -20 | sed 's/^/   log: /'
  done
done
[ $bad = 0 ] || { echo "gate_collect.sh: shards missing; nothing merged" >&2; exit 1; }

# a scale shard must have run its tests: a file whose tests all skipped (PHASIC_SCALE_TESTS
# lost, a skip condition changed) would compare equal on both sides and pass unnoticed
noscale=0
for s in "${SIDES[@]}"; do
  for i in $(seq $(( NS[$s] + WIDE_ON + 1 )) "${TOT[$s]}"); do
    while IFS=$'\t' read -r f rc summ; do
      [ -z "$f" ] && continue
      if printf '%s' "$summ" | grep -qE 'passed|failed|xfailed|xpassed|error'; then continue; fi
      [ "$rc" = 0 ] || [ "$rc" = 5 ] || continue      # a crash: compare.py reports it
      noscale=1; echo "== SCALE FILE RAN NO TESTS: side $s shard $i: $f ($summ)"
    done < "$GATE/suite-$s-shard$i/status.tsv"
  done
done
[ $noscale = 0 ] || { echo "gate_collect.sh: scale files ran no tests (all skipped: is PHASIC_SCALE_TESTS=1 set in the scale jobs?); nothing merged" >&2; exit 2; }

# untracked test files: not run by run_suite.sh, so not in the results
unt=0
for s in "${SIDES[@]}"; do
  for i in $(seq 1 "${TOT[$s]}"); do
    u="$GATE/suite-$s-shard$i/untracked.txt"
    if [ -s "$u" ]; then unt=1; echo "== UNTRACKED test files in side $s (shard $i), not run:"; sed 's/^/   /' "$u"; fi
  done
done
[ $unt = 0 ] || { echo "gate_collect.sh: untracked test files were not run; commit them (or remove them) and run the gate again" >&2; exit 2; }
SNAP="$(awk -F'\t' '$1=="snapshot"{print $2}' "$T")"
if [ -n "$SNAP" ]; then
  G="$SNAP/scripts/gate"
  [ -f "$G/merge_shards.py" ] && [ -f "$G/compare.py" ] \
    || { echo "gate_collect.sh: the gate's copy of the tools $SNAP lacks merge_shards.py or compare.py" >&2; exit 2; }
  echo "== tools: the gate's copy $SNAP (commit $(cat "$SNAP/COMMIT" 2>/dev/null))"
else
  G="$HERE/.."
  TOOLS_TSV="$(awk -F'\t' '$1=="tools"{print $2}' "$T")"
  TOOLS_HERE="$(cd "$HERE/../../.." && pwd)"
  if [ -n "$TOOLS_TSV" ] && [ "$TOOLS_TSV" != "$TOOLS_HERE" ]; then
    echo "gate_collect.sh: WARNING: the gate was submitted with tools $TOOLS_TSV; merging and comparing with $TOOLS_HERE" >&2
  fi
fi

# 3. resources
for s in "${SIDES[@]}"; do
  x="$(extra_ids "$s")"
  xs="$x"; [ -n "${IDW[$s]:-}" ] && xs="${xs#${IDW[$s]}}" && xs="${xs#,}"
  echo "== side $s (array ${ID[$s]}${IDW[$s]:+, wide ${IDW[$s]}}${xs:+, scale $xs}): JobID|State|Elapsed|MaxRSS"
  sacct -n -P -j "${ID[$s]}${x:+,$x}" -o JobID,State,Elapsed,MaxRSS 2>&1 | grep -E '\.batch\||^[0-9]+_[0-9]+\|' | sed 's/^/   /'
done

# 4. merge
for s in "${SIDES[@]}"; do
  out="$GATE/$s"
  if [ -e "$out" ]; then
    if [ -f "$out/DONE" ] && grep -q '^merged from' "$out/DONE"; then rm -rf "$out"
    else echo "gate_collect.sh: $out exists and is not a merge folder; refusing to replace it" >&2; exit 2; fi
  fi
  python3 "$G/merge_shards.py" "$GATE" "$out" --prefix "suite-$s-" --shards "${TOT[$s]}" || exit 1
done

# 5. compare (resources: report only; a tools copy without resources.py says so)
resources() {
  if [ -f "$G/resources.py" ]; then python3 "$G/resources.py" "$1" "$2" || echo "(resources.py failed; report only)"
  else echo "(no resources.py in the tools; no resource report)"; fi
}
BASE="$(awk -F'\t' '$1=="base"{print $2}' "$T")"
if [ -n "$BASE" ]; then
  [ -f "$G/slurm/gate_match.py" ] || { echo "gate_collect.sh: the tools copy has no slurm/gate_match.py" >&2; exit 2; }
  for s in "${SIDES[@]}"; do
    echo "== settings of side $s against the base $BASE"
    python3 "$G/slurm/gate_match.py" "$BASE" "$GATE" "$s" \
      || { echo "gate_collect.sh: side $s does not match the base $BASE; not compared" >&2; exit 2; }
  done
  worst=0
  for s in "${SIDES[@]}"; do
    echo "##### compare stored base $BASE vs $s (candidate)"
    [ $# -gt 0 ] || echo "(compare.py default rule: failed->passed and skipped->passed are accepted)"
    python3 "$G/compare.py" "$BASE" "$GATE/$s" "$@"; rc=$?
    echo "##### base vs $s: compare exit $rc"
    resources "$BASE" "$GATE/$s"
    [ $worst -ne 0 ] || worst=$rc
  done
  exit $worst
fi
if [ ${#SIDES[@]} -ge 2 ]; then
  worst=0
  for s in "${SIDES[@]:1}"; do
    echo "##### compare ${SIDES[0]} (baseline) vs $s (candidate)"
    [ $# -gt 0 ] || echo "(compare.py default rule: failed->passed and skipped->passed are accepted)"
    python3 "$G/compare.py" "$GATE/${SIDES[0]}" "$GATE/$s" "$@"; rc=$?
    echo "##### ${SIDES[0]} vs $s: compare exit $rc"
    resources "$GATE/${SIDES[0]}" "$GATE/$s"
    [ $worst -ne 0 ] || worst=$rc
  done
  exit $worst
fi
echo "gate_collect.sh: ${#SIDES[@]} side(s); merged, no comparison"
