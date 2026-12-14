#!/bin/bash
# usage (as an array job): shard_job.sh TOOLS TREE GATE SIDE N [--wide|--scale] [run_suite.sh options ...]
#
# One shard of one side of a cluster gate (cluster plan §4.4, §6 Batch 2),
# submitted by gate_submit.sh as task I of an array --array=1-N. It runs
#   TOOLS/scripts/gate/run_suite.sh --tree TREE --shard I/N
#       --durations TOOLS/scripts/gate/durations.json --out GATE/suite-SIDE-shardI
# with the job environment of §4.4, then writes the done-marker
# GATE/done/SIDE-I holding run_suite.sh's exit code. A shard without a
# done-marker did not finish (see walls-job-log for the reason).
#
# --wide (cluster plan §6 Batch 3 item 4a): the side's extra shard, task N+1
# (gate_submit.sh submits it as --array=N+1-N+1 with more CPUs). It runs
#   run_suite.sh --tree TREE --out GATE/suite-SIDE-shard<N+1> [options]
# with no --shard and no --durations: the options carry --files with the files
# the N normal shards leave out (--exclude). Its done-marker is GATE/done/SIDE-<N+1>.
#
# --scale (cluster plan §6 Batch 4): one of the side's scale jobs, a task
# after N (gate_submit.sh numbers them N+W+j). Like --wide, but it exports
# PHASIC_SCALE_TESTS=1 (the scale test files skip without it) and requires
# only that the task lies after N. Its done-marker is GATE/done/SIDE-<task>.
#
# Job environment (§4.4): TREE's pixi env bin first on PATH; HOME a fresh
# folder /tmp/home-JOB.XXXXXX made by mktemp and removed at exit (several tasks
# can share a node, so a fixed /tmp/home would let them share and wipe each
# other's ~/.phasic_cache); TMPDIR left as the box's; PHASIC_SOURCE_DIR and
# PHASIC_CACHE_DIR unset; PIXI_FROZEN and PIXI_NO_INSTALL set (pixi run uses
# the environment as built); every SLURM_* variable unset except
# SLURM_CPUS_PER_TASK (so tests take the same branches as in CI).
# PHASIC_CACHE_DIR is NOT set, unlike plan §4.4 first said: tests that
# monkeypatch HOME or wipe ~/.phasic_cache expect the default location, and
# 19 of them failed with it set (Batch 2 round 1, 2026-12-12).
set -u
if [ $# -lt 5 ]; then
  echo "usage: shard_job.sh TOOLS TREE GATE SIDE N [run_suite.sh options ...]" >&2; exit 2
fi
TOOLS=$1 TREE=$2 GATE=$3 SIDE=$4 N=$5; shift 5
WIDE=0; SCALE=0
case "${1:-}" in --wide) WIDE=1; shift;; --scale) SCALE=1; shift;; esac
I=${SLURM_ARRAY_TASK_ID:-}
case "$I" in ''|*[!0-9]*) echo "shard_job.sh: not an array task (SLURM_ARRAY_TASK_ID='$I')" >&2; exit 2;; esac
JOB="${SLURM_ARRAY_JOB_ID:-?}_$I"
if [ $SCALE = 1 ]; then
  [ "$I" -gt "$N" ] || { echo "shard_job.sh: a scale job must be a task after $N, not $I" >&2; exit 2; }
  export PHASIC_SCALE_TESTS=1
elif [ $WIDE = 1 ]; then
  [ "$I" -eq $((N + 1)) ] || { echo "shard_job.sh: the wide shard must be task $((N + 1)), not $I" >&2; exit 2; }
else
  [ "$I" -ge 1 ] && [ "$I" -le "$N" ] || { echo "shard_job.sh: task $I outside 1..$N" >&2; exit 2; }
fi

export PATH="$TREE/.pixi/envs/default/bin:$PATH"
HOME=$(mktemp -d "/tmp/home-$JOB.XXXXXX") || { echo "shard_job.sh: cannot make a HOME under /tmp" >&2; exit 2; }
export HOME
trap 'rm -rf "$HOME"' EXIT
unset PHASIC_SOURCE_DIR PHASIC_CACHE_DIR
# run_suite.sh calls 'pixi run' for every file: use the environment exactly as built,
# never update the lock file or install (several tasks share one tree)
export PIXI_FROZEN=true PIXI_NO_INSTALL=true
for v in $(env | sed -n 's/^\(SLURM_[A-Za-z0-9_]*\)=.*/\1/p'); do
  [ "$v" = SLURM_CPUS_PER_TASK ] || unset "$v"
done

OUT="$GATE/suite-$SIDE-shard$I"
echo "== shard_job $SIDE $I/$N$( [ $WIDE = 1 ] && echo ' (wide)')$( [ $SCALE = 1 ] && echo ' (scale)') job $JOB on $(hostname) cpus ${SLURM_CPUS_PER_TASK:-?} start $(date -u +%FT%TZ)"
# TOOLS is the gate's copy of scripts/gate (gate_submit.sh), not a checkout: its commit is in TOOLS/COMMIT
TC="$(cat "$TOOLS/COMMIT" 2>/dev/null || git -C "$TOOLS" rev-parse HEAD 2>/dev/null)"
echo "== tree $TREE ($(git -C "$TREE" rev-parse --short HEAD 2>/dev/null)) tools $TOOLS (${TC:0:8})"
if [ $WIDE = 1 ] || [ $SCALE = 1 ]; then
  bash "$TOOLS/scripts/gate/run_suite.sh" --tree "$TREE" --out "$OUT" "$@"
else
  bash "$TOOLS/scripts/gate/run_suite.sh" --tree "$TREE" --shard "$I/$N" \
    --durations "$TOOLS/scripts/gate/durations.json" --out "$OUT" "$@"
fi
rc=$?
mkdir -p "$GATE/done"
printf 'rc=%s job=%s host=%s end=%s\n' "$rc" "$JOB" "$(hostname)" "$(date -u +%FT%TZ)" > "$GATE/done/$SIDE-$I"
echo "== shard_job $SIDE $I/$N rc=$rc end $(date -u +%FT%TZ)"
[ -f "$OUT/status.tsv" ] && cut -f2 "$OUT/status.tsv" | sort | uniq -c | sed 's/^/== exit codes: /'
exit $rc
