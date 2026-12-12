#!/bin/bash
# usage: gate_submit.sh --gate DIR --side NAME=TREE [--side NAME=TREE ...] --shards N
#                       [--cpus C] [--mem M] [--time T] [--tools DIR] [-- run_suite.sh options ...]
#
# Submits a cluster gate (cluster plan §4.4, §6 Batch 2): one job array of N
# shards per side, each task running slurm/shard_job.sh. Run by the session;
# it returns once the arrays are submitted. Collect with gate_collect.sh.
#
# - DIR must not exist yet and must not lie inside a linked git worktree (the
#   results would be deleted with it, as run_suite.sh refuses too). Give the
#   main checkout's .gate_<tag>.
# - TREE: a checkout with its own built pixi environment. NAME: [a-z0-9]+.
# - Before submitting anything, walls-limits must show at least sides x N
#   jobs_left and sides submissions_left (all-or-nothing as far as walls
#   0.4.1 allows: if a later side is still refused, the arrays already
#   submitted are cancelled and the exit code is non-zero).
# - Every array: --export=NONE, --output DIR/logs/NAME-%a.out.
# - DIR/gate.tsv records the tools, shards, sizes, sides (tree, commit) and
#   job ids; gate_collect.sh reads it.
# - Defaults: 2 CPUs, 12G, 01:30:00 a shard; tools = the checkout holding this script.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
TOOLS="$(cd "$HERE/../../.." && pwd)"
GATE=""; N=""; CPUS=2; MEM=12G; TIME=01:30:00
NAMES=(); TREES=(); PASS=()
die() { echo "gate_submit.sh: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --gate) GATE="$2"; shift 2;;
    --side) NAMES+=("${2%%=*}"); TREES+=("${2#*=}"); [ "${2#*=}" != "$2" ] || die "--side takes NAME=TREE"; shift 2;;
    --shards) N="$2"; shift 2;;
    --cpus) CPUS="$2"; shift 2;;
    --mem) MEM="$2"; shift 2;;
    --time) TIME="$2"; shift 2;;
    --tools) TOOLS="$(cd "$2" && pwd)" || die "no tools dir $2"; shift 2;;
    --) shift; PASS=("$@"); break;;
    *) die "unknown option $1";;
  esac
done
[ -n "$GATE" ] || die "--gate DIR is required"
[ ${#NAMES[@]} -ge 1 ] || die "at least one --side NAME=TREE is required"
case "$N" in ''|*[!0-9]*|0) die "--shards N (a positive number) is required";; esac
case "$GATE" in /*) ;; *) GATE="$(pwd)/$GATE";; esac
[ -e "$GATE" ] && die "$GATE exists; a gate folder is used once"
[ -f "$TOOLS/scripts/gate/slurm/shard_job.sh" ] || die "no scripts/gate/slurm/shard_job.sh under tools $TOOLS"

# sides: names unique and simple, trees absolute with a built environment
for k in "${!NAMES[@]}"; do
  n="${NAMES[$k]}"; t="${TREES[$k]}"
  case "$n" in ''|*[!a-z0-9]*) die "side name '$n' must be [a-z0-9]+";; esac
  for j in "${!NAMES[@]}"; do [ "$j" -lt "$k" ] && [ "${NAMES[$j]}" = "$n" ] && die "side '$n' given twice"; done
  [ -d "$t" ] || die "side $n: no tree $t"
  t="$(cd "$t" && pwd)"; TREES[$k]="$t"
  [ -x "$t/.pixi/envs/default/bin/python" ] || die "side $n: $t has no built pixi environment"
done

# refuse a gate folder inside a linked worktree (as run_suite.sh does for --out)
GREAL="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$GATE")"
while IFS= read -r wt; do
  [ -z "$wt" ] && continue
  WREAL="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$wt")"
  case "$GREAL/" in "$WREAL"/*) die "refusing a gate folder inside the linked worktree $wt";; esac
done <<< "$(git -C "$TOOLS" worktree list --porcelain | awk '/^worktree /{n++; if (n>1) print substr($0,10)}')"

# limits, before anything is created or submitted
S=${#NAMES[@]}; NEED=$((S * N))
if command -v walls-limits >/dev/null 2>&1; then
  LIM="$(walls-limits)"; lrc=$?
  jl="$(printf '%s\n' "$LIM" | sed -n 's/^jobs_left=//p')"
  sl="$(printf '%s\n' "$LIM" | sed -n 's/^submissions_left=//p')"
  ma="$(printf '%s\n' "$LIM" | sed -n 's/^max_array=//p')"
  [ -n "$jl" ] && [ -n "$sl" ] || die "walls-limits gave no counts (exit $lrc); nothing submitted"
  [ "$jl" -ge "$NEED" ] || die "needs $NEED jobs, walls-limits shows jobs_left=$jl; nothing submitted"
  [ "$sl" -ge "$S" ] || die "needs $S submissions, walls-limits shows submissions_left=$sl; nothing submitted"
  [ -z "$ma" ] || [ "$N" -le "$ma" ] || die "$N shards is more than max_array=$ma; nothing submitted"
else
  echo "gate_submit.sh: walls-limits not found; submitting without the limits check" >&2
fi

mkdir -p "$GATE/logs" || die "cannot create $GATE"
{
  printf 'tools\t%s\t%s\n' "$TOOLS" "$(git -C "$TOOLS" rev-parse HEAD 2>/dev/null)"
  printf 'shards\t%s\n' "$N"
  printf 'sizes\tcpus=%s mem=%s time=%s\n' "$CPUS" "$MEM" "$TIME"
  printf 'run_suite\t%s\n' "${PASS[*]:-}"
  printf 'submitted\t%s\n' "$(date -u +%FT%TZ)"
  for k in "${!NAMES[@]}"; do
    printf 'side\t%s\t%s\t%s\n' "${NAMES[$k]}" "${TREES[$k]}" "$(git -C "${TREES[$k]}" rev-parse HEAD 2>/dev/null)"
  done
} > "$GATE/gate.tsv"

IDS=()
for k in "${!NAMES[@]}"; do
  n="${NAMES[$k]}"
  out="$(sbatch --parsable --array="1-$N" --export=NONE -J "gate-$n" \
         --cpus-per-task="$CPUS" --mem="$MEM" --time="$TIME" --output="$GATE/logs/$n-%a.out" \
         "$TOOLS/scripts/gate/slurm/shard_job.sh" "$TOOLS" "${TREES[$k]}" "$GATE" "$n" "$N" ${PASS[@]+"${PASS[@]}"})"
  rc=$?
  id="${out%%;*}"
  if [ $rc -ne 0 ] || ! printf '%s' "$id" | grep -qE '^[0-9]+$'; then
    echo "gate_submit.sh: side $n was not submitted (sbatch exit $rc)" >&2
    if [ ${#IDS[@]} -gt 0 ]; then
      echo "gate_submit.sh: cancelling the arrays already submitted: ${IDS[*]}" >&2
      scancel "${IDS[@]}"
    fi
    printf 'failed\t%s\tsbatch exit %s\n' "$n" "$rc" >> "$GATE/gate.tsv"
    exit $([ $rc -ne 0 ] && echo $rc || echo 1)
  fi
  IDS+=("$id")
  printf 'job\t%s\t%s\n' "$n" "$id" >> "$GATE/gate.tsv"
  printf '%s %s\n' "$n" "$id"
done
