#!/bin/bash
# usage: gate_submit.sh --gate DIR --side NAME=TREE[@N] [--side ...] --shards N
#                       [--cpus C] [--mem M] [--time T] [--tools DIR] [--test-only]
#                       [--durations FILE] [--constraint FEATURE] [--base SIDE_DIR]
#                       [--wide FILE ... [--wide-cpus C]] [--scale C:MEM:MB:FILE[,FILE...] ...]
#                       [-- run_suite.sh options ...]
#
# Submits a cluster gate (cluster plan §4.4, §6 Batch 2): one job array per
# side, each task running slurm/shard_job.sh, all sides in ONE walls group
# (sbatch --group, walls >= 0.4.3): walls submits every array held and
# releases them together, or none runs. Run by the session; it returns once
# the group is submitted. Collect with gate_collect.sh.
#
# - DIR must not exist yet and must not lie inside a linked git worktree (the
#   results would be deleted with it, as run_suite.sh refuses too). Give the
#   main checkout's .gate_<tag>.
# - TREE: a checkout with its own built pixi environment. NAME: [a-z0-9]+.
#   @N gives that side its own shard count (for example serial=TREE@2);
#   otherwise --shards N.
# - The counts (jobs_left, submissions_left, per-job limits) are checked by
#   walls for the whole group at once; its refusal is passed on with its exit
#   code (75 later, 76 tomorrow, 77 never, 74 unknown), DIR keeps gate.tsv
#   with a "failed" line, and gate_collect.sh refuses such a gate.
# - --test-only: walls and Slurm check the group (sbatch --test-only --group);
#   nothing is created or submitted; exits with sbatch's code.
# - Options after -- go to run_suite.sh; --tree, --shard, --out, --durations
#   and --list are refused there (the job sets them).
# - --durations FILE: the per-file durations the shards are balanced by
#   (default: shard_job.sh's TOOLS/scripts/gate/durations.json, CI's times).
#   FILE must exist; it is made absolute, appended to every job's run_suite.sh
#   options as "--durations FILE" (run_suite.sh takes the last value, so it
#   replaces the job's default) and recorded in gate.tsv. For the cluster:
#   TOOLS/scripts/gate/slurm/durations_cluster.json. The file is copied to
#   DIR/durations.json and the jobs read that copy.
# - --constraint FEATURE: every array gets sbatch --constraint=FEATURE (for
#   example gen5: one CPU model, EPYC 9654, so runs at different times
#   compare on equal hardware); recorded in gate.tsv. FEATURE: [A-Za-z0-9_&|]+.
# - --base SIDE_DIR (setup A, plan §6 Batch 3 item 6): compare every side of
#   this gate with a stored, collected base side (OLDGATE/SIDE, merged by
#   gate_collect.sh) instead of with each other. Before submitting,
#   slurm/gate_match.py (from this gate's copy of the tools) must find every
#   side's settings equal to the base's: tools content, sizes, run_suite.sh
#   options, durations, constraint (required), shard count and the tree's
#   pixi.lock hash; otherwise nothing is submitted and the folder is removed.
#   Recorded in gate.tsv as "base\tSIDE_DIR"; gate_collect.sh checks again.
#   When the base does not match (master moved, lock changed, new tools), run
#   both sides in one gate (setup B).
# - --wide FILE (repeatable; plan §6 Batch 3 item 4a): test files that need
#   more CPUs (tests that skip below 4 OpenMP threads). Every side gets one
#   extra shard, task N+1 of its own one-task array (--array=N+1-N+1,
#   --cpus-per-task=C, default 4, same mem, time and constraint), that runs
#   only these files (shard_job.sh --wide ... --files FILE ...; --split
#   options are not passed to it); the side's N normal shards get --exclude
#   FILE. gate.tsv records "wide\tC\tFILE ..." and each side's "jobwide" id;
#   gate_collect.sh merges N+1 shards. Refused with --files after -- and for a
#   file also given to --split. Jobs per side: N+1.
# - --scale C:MEM:MB:FILE[,FILE...] (repeatable; plan §6 Batch 4, D-4): scale
#   test files, which skip unless PHASIC_SCALE_TESTS=1. Each spec is one extra
#   one-task job per side, after the normal (and wide) shards: task
#   N+W+j for the j-th spec (W = 1 with --wide, else 0), C CPUs, --mem=MEM,
#   same time and constraint, -J gate-SIDE-scaleJ. It runs only these files
#   (shard_job.sh --scale, which exports PHASIC_SCALE_TESTS=1), with the
#   run_suite.sh options minus --split and with --mb MB (run_suite.sh's
#   per-file cap, appended so it replaces an --mb given after --). The normal
#   shards get --exclude for every scale file. A scale file given twice, also
#   given to --wide or --split, or a bad spec is refused, as are --files and
#   --exclude after --, as are a per-file cap MB above the job's MEM and file
#   names other than [A-Za-z0-9_./-]+. gate.tsv records "scale\tJ\tC\tMEM\tMB\tFILE ..." and each
#   side's "jobscale\tSIDE\tJ\tID"; gate_collect.sh merges N+W+S shards.
# - Side names done and logs are refused (folders of the gate).
# - Every array: --export=NONE, --output DIR/logs/NAME-%a.out. The group file
#   is kept as DIR/group.txt.
# - DIR/gate.tsv records the tools, default shards, sizes, sides (tree,
#   commit, shards, sha256 of the tree's pixi.lock or "none") and job ids;
#   gate_collect.sh reads it.
# - The jobs run a copy of the tools, never the tools checkout itself: bash
#   reads a script while it runs it, so editing run_suite.sh under a running
#   job breaks or silently changes that job (Batch 3 scaling run, 2026-12-13).
#   The copy is scripts/gate at the tools checkout's HEAD commit (git archive),
#   put in DIR/tools with the commit in DIR/tools/COMMIT and gate.tsv
#   ("snapshot" line); gate_collect.sh merges and compares with that copy too.
#   Uncommitted changes or untracked files under the checkout's scripts/gate
#   are refused, so a gate never runs other tools than the commit it names.
#   --test-only creates nothing, so its group lines name the checkout's
#   shard_job.sh (sbatch reads the script).
# - Defaults: 2 CPUs, 12G, 01:30:00 a shard; tools = the checkout holding this script.
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
TOOLS="$(cd "$HERE/../../.." && pwd)"
GATE=""; N=""; CPUS=2; MEM=12G; TIME=01:30:00; TEST=0; DURS=""; CONS=""; BASE=""; WCPUS=4
NAMES=(); TREES=(); SH=(); PASS=(); WIDE=(); SCALES=(); SCF=()
die() { echo "gate_submit.sh: $*" >&2; exit 2; }
while [ $# -gt 0 ]; do
  case "$1" in
    --gate) GATE="$2"; shift 2;;
    --side) [ "${2#*=}" != "$2" ] || die "--side takes NAME=TREE[@N]"
            v="${2#*=}"; NAMES+=("${2%%=*}")
            if [[ "$v" =~ ^(.+)@([0-9]+)$ ]]; then TREES+=("${BASH_REMATCH[1]}"); SH+=("${BASH_REMATCH[2]}")
            else TREES+=("$v"); SH+=(""); fi
            shift 2;;
    --test-only) TEST=1; shift;;
    --shards) N="$2"; shift 2;;
    --cpus) CPUS="$2"; shift 2;;
    --mem) MEM="$2"; shift 2;;
    --time) TIME="$2"; shift 2;;
    --tools) TOOLS="$(cd "$2" && pwd)" || die "no tools dir $2"; shift 2;;
    --constraint) CONS="$2"; shift 2
                  case "$CONS" in ''|*[!A-Za-z0-9_\&\|]*) die "--constraint '$CONS' must be [A-Za-z0-9_&|]+";; esac;;
    --durations) [ -f "$2" ] || die "--durations: no file $2"
                 DURS="$(cd "$(dirname "$2")" && pwd)/$(basename "$2")"; shift 2;;
    --base) [ -d "$2" ] || die "--base: no folder $2"
            BASE="$(cd "$2" && pwd)"; shift 2;;
    --wide) [ -n "${2:-}" ] || die "--wide takes a test file"; WIDE+=("$2"); shift 2;;
    --scale) [ -n "${2:-}" ] || die "--scale takes C:MEM:MB:FILE[,FILE...]"; SCALES+=("$2"); shift 2;;
    --wide-cpus) WCPUS="$2"; shift 2
                 case "$WCPUS" in ''|*[!0-9]*|0) die "--wide-cpus '$WCPUS' must be a positive number";; esac;;
    --) shift; PASS=("$@"); break;;
    *) die "unknown option $1";;
  esac
done
# run_suite.sh options the job sets itself: run_suite.sh takes the last value of a repeated
# option, so one of these after -- would silently override the job's own (--tree X would
# make every side test X while gate.tsv names different trees)
for o in ${PASS[@]+"${PASS[@]}"}; do
  case "$o" in --tree|--tree=*|--shard|--shard=*|--out|--out=*|--durations|--durations=*|--list)
    die "run_suite.sh option $o is set by the job itself and cannot be passed after --";; esac
done
# --wide: the files must not be split, and a --files subset would leave the wide shard's
# files undefined
if [ ${#WIDE[@]} -gt 0 ]; then
  for o in ${PASS[@]+"${PASS[@]}"}; do
    case "$o" in --files|--files=*|--exclude|--exclude=*) die "--wide cannot be combined with run_suite.sh option $o";; esac
  done
  for k in "${!WIDE[@]}"; do
    for j in "${!WIDE[@]}"; do [ "$j" -lt "$k" ] && [ "${WIDE[$j]}" = "${WIDE[$k]}" ] && die "--wide ${WIDE[$k]} given twice"; done
    for i in "${!PASS[@]}"; do
      [ "${PASS[$i]}" = --split ] && [ "${PASS[$((i + 1))]:-}" != "${PASS[$((i + 1))]#${WIDE[$k]}=}" ] \
        && die "--wide ${WIDE[$k]} is also given to --split"
    done
  done
fi
# --scale: specs well formed; every scale file once, not wide, not split
SC_C=(); SC_M=(); SC_MB=(); SC_F=()
for sp in ${SCALES[@]+"${SCALES[@]}"}; do
  [[ "$sp" =~ ^([1-9][0-9]*):([1-9][0-9]*[MG]):([1-9][0-9]*):([^:]+)$ ]] \
    || die "--scale '$sp' must be C:MEM:MB:FILE[,FILE...] (MEM like 8G, MB a number)"
  SC_C+=("${BASH_REMATCH[1]}"); SC_M+=("${BASH_REMATCH[2]}"); SC_MB+=("${BASH_REMATCH[3]}")
  fl="${BASH_REMATCH[4]}"; SC_F+=("${fl//,/ }")
  case ",$fl," in *,,*) die "--scale '$sp': empty file name";; esac
  # runcap's per-file cap must fit in the job's memory, or the cgroup kills the job first
  m="${SC_M[${#SC_M[@]}-1]}"; v="${m%[MG]}"; [ "${m: -1}" = G ] && v=$((v * 1024))
  [ "${SC_MB[${#SC_MB[@]}-1]}" -le "$v" ] || die "--scale '$sp': the per-file cap ${SC_MB[${#SC_MB[@]}-1]} MB exceeds the job's memory $m"
  IFS=, read -r -a fs <<< "$fl"
  for f in "${fs[@]}"; do
    [ -n "$f" ] || die "--scale '$sp': empty file name"
    [[ "$f" =~ ^[A-Za-z0-9_./-]+$ ]] || die "--scale file '$f': only letters, digits and _ . / - are allowed"
    for g in ${SCF[@]+"${SCF[@]}"}; do [ "$g" = "$f" ] && die "--scale file $f given twice"; done
    for g in ${WIDE[@]+"${WIDE[@]}"}; do [ "$g" = "$f" ] && die "--scale file $f is also given to --wide"; done
    for i in "${!PASS[@]}"; do
      [ "${PASS[$i]}" = --split ] && [ "${PASS[$((i + 1))]:-}" != "${PASS[$((i + 1))]#$f=}" ] \
        && die "--scale file $f is also given to --split"
    done
    SCF+=("$f")
  done
done
if [ ${#SCALES[@]} -gt 0 ]; then
  for o in ${PASS[@]+"${PASS[@]}"}; do
    case "$o" in --files|--files=*|--exclude|--exclude=*) die "--scale cannot be combined with run_suite.sh option $o";; esac
  done
fi
# the wide shard's run_suite.sh options: PASS without --split F=K
WPASS=(); skip=0
for o in ${PASS[@]+"${PASS[@]}"}; do
  if [ $skip = 1 ]; then skip=0; continue; fi
  [ "$o" = --split ] && { skip=1; continue; }
  WPASS+=("$o")
done
[ -n "$GATE" ] || die "--gate DIR is required"
[ ${#NAMES[@]} -ge 1 ] || die "at least one --side NAME=TREE is required"
case "$N" in ''|*[!0-9]*|0) die "--shards N (a positive number) is required";; esac
case "$GATE" in /*) ;; *) GATE="$(pwd)/$GATE";; esac
[ -e "$GATE" ] && die "$GATE exists; a gate folder is used once"
[ -f "$TOOLS/scripts/gate/slurm/shard_job.sh" ] || die "no scripts/gate/slurm/shard_job.sh under tools $TOOLS"
# the jobs read the gate's own copy of the durations file
[ -n "$DURS" ] && PASS+=(--durations "$GATE/durations.json")
# the tools the jobs run: scripts/gate as committed at the tools checkout's HEAD
TCOMMIT="$(git -C "$TOOLS" rev-parse --verify -q HEAD)" || die "tools $TOOLS is not a git checkout with a commit"
dirty="$(git -C "$TOOLS" status --porcelain --untracked-files=all -- scripts/gate)" \
  || die "git status failed in tools $TOOLS"
[ -z "$dirty" ] || die "uncommitted changes under $TOOLS/scripts/gate (the jobs run the committed tools; commit first):
$dirty"

# sides: names unique and simple, trees absolute with a built environment
for k in "${!NAMES[@]}"; do
  n="${NAMES[$k]}"; t="${TREES[$k]}"
  case "$n" in ''|*[!a-z0-9]*) die "side name '$n' must be [a-z0-9]+";; esac
  case "$n" in done|logs) die "side name '$n' is a folder of the gate itself";; esac
  for j in "${!NAMES[@]}"; do [ "$j" -lt "$k" ] && [ "${NAMES[$j]}" = "$n" ] && die "side '$n' given twice"; done
  [ -d "$t" ] || die "side $n: no tree $t"
  t="$(cd "$t" && pwd)"; TREES[$k]="$t"
  [ -x "$t/.pixi/envs/default/bin/python" ] || die "side $n: $t has no built pixi environment"
  [ -n "${SH[$k]}" ] || SH[$k]="$N"
  case "${SH[$k]}" in *[!0-9]*|0) die "side $n: shard count '${SH[$k]}' must be a positive number";; esac
done

# refuse a gate folder inside a linked worktree (as run_suite.sh does for --out)
GREAL="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$GATE")"
while IFS= read -r wt; do
  [ -z "$wt" ] && continue
  WREAL="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$wt")"
  case "$GREAL/" in "$WREAL"/*) die "refusing a gate folder inside the linked worktree $wt";; esac
done <<< "$(git -C "$TOOLS" worktree list --porcelain | awk '/^worktree /{n++; if (n>1) print substr($0,10)}')"

# the group file: one sbatch line per side (and with --wide a second line per side, right
# after it), words quoted for walls' shlex split
EXCL=(); for f in ${WIDE[@]+"${WIDE[@]}"} ${SCF[@]+"${SCF[@]}"}; do EXCL+=(--exclude "$f"); done
WON=0; [ ${#WIDE[@]} -gt 0 ] && WON=1
group_lines() {  # $1 = folder named in --output, $2 = the tools the jobs run
  for k in "${!NAMES[@]}"; do
    python3 -c 'import shlex,sys; print(" ".join(map(shlex.quote, sys.argv[1:])))' \
      --array="1-${SH[$k]}" --export=NONE -J "gate-${NAMES[$k]}" \
      --cpus-per-task="$CPUS" --mem="$MEM" --time="$TIME" ${CONS:+--constraint="$CONS"} --output="$1/logs/${NAMES[$k]}-%a.out" \
      "$2/scripts/gate/slurm/shard_job.sh" "$2" "${TREES[$k]}" "$1" "${NAMES[$k]}" "${SH[$k]}" \
      ${PASS[@]+"${PASS[@]}"} ${EXCL[@]+"${EXCL[@]}"} || return 1
    if [ ${#WIDE[@]} -gt 0 ]; then
      w=$((SH[$k] + 1))
      python3 -c 'import shlex,sys; print(" ".join(map(shlex.quote, sys.argv[1:])))' \
        --array="$w-$w" --export=NONE -J "gate-${NAMES[$k]}-wide" \
        --cpus-per-task="$WCPUS" --mem="$MEM" --time="$TIME" ${CONS:+--constraint="$CONS"} --output="$1/logs/${NAMES[$k]}-%a.out" \
        "$2/scripts/gate/slurm/shard_job.sh" "$2" "${TREES[$k]}" "$1" "${NAMES[$k]}" "${SH[$k]}" --wide \
        ${WPASS[@]+"${WPASS[@]}"} --files "${WIDE[@]}" || return 1
    fi
    for j in "${!SCALES[@]}"; do
      w=$((SH[$k] + WON + j + 1))
      python3 -c 'import shlex,sys; print(" ".join(map(shlex.quote, sys.argv[1:])))' \
        --array="$w-$w" --export=NONE -J "gate-${NAMES[$k]}-scale$((j + 1))" \
        --cpus-per-task="${SC_C[$j]}" --mem="${SC_M[$j]}" --time="$TIME" ${CONS:+--constraint="$CONS"} --output="$1/logs/${NAMES[$k]}-%a.out" \
        "$2/scripts/gate/slurm/shard_job.sh" "$2" "${TREES[$k]}" "$1" "${NAMES[$k]}" "${SH[$k]}" --scale \
        ${WPASS[@]+"${WPASS[@]}"} --mb "${SC_MB[$j]}" --files ${SC_F[$j]} || return 1
    done
  done
}

if [ -n "$BASE" ]; then
  [ -f "$BASE/DONE" ] && grep -q '^merged from' "$BASE/DONE" \
    || die "--base $BASE is not a collected side (no DONE 'merged from'); collect that gate first"
fi

if [ $TEST = 1 ]; then
  tmp="$(mktemp -d)" || die "cannot make a temporary folder"
  trap 'rm -rf "$tmp"' EXIT
  group_lines "$GATE" "$TOOLS" > "$tmp/group.txt" || die "cannot write the group file"
  sbatch --test-only --group "$tmp/group.txt"
  exit $?
fi

mkdir -p "$GATE/logs" "$GATE/tools" || die "cannot create $GATE"
# nothing is submitted yet: on a failed copy remove the folder just made
undo() { echo "gate_submit.sh: $*" >&2; rm -rf "$GATE"; exit 2; }
git -C "$TOOLS" archive --format=tar "$TCOMMIT" scripts/gate | tar -x -C "$GATE/tools" \
  || undo "cannot copy scripts/gate at $TCOMMIT into $GATE/tools"
[ -f "$GATE/tools/scripts/gate/slurm/shard_job.sh" ] || undo "commit $TCOMMIT of $TOOLS has no scripts/gate/slurm/shard_job.sh"
printf '%s\n' "$TCOMMIT" > "$GATE/tools/COMMIT" || undo "cannot write $GATE/tools/COMMIT"
if [ -n "$DURS" ]; then cp "$DURS" "$GATE/durations.json" || undo "cannot copy $DURS"; fi
group_lines "$GATE" "$GATE/tools" > "$GATE/group.txt" || undo "cannot write $GATE/group.txt"
{
  printf 'tools\t%s\t%s\n' "$TOOLS" "$TCOMMIT"
  printf 'snapshot\t%s\t%s\n' "$GATE/tools" "$TCOMMIT"
  printf 'shards\t%s\n' "$N"
  printf 'sizes\tcpus=%s mem=%s time=%s\n' "$CPUS" "$MEM" "$TIME"
  printf 'run_suite\t%s\n' "${PASS[*]:-}"
  [ -n "$DURS" ] && printf 'durations\t%s\t%s\n' "$GATE/durations.json" "$DURS"
  [ -n "$CONS" ] && printf 'constraint\t%s\n' "$CONS"
  [ ${#WIDE[@]} -gt 0 ] && printf 'wide\t%s\t%s\n' "$WCPUS" "${WIDE[*]}"
  for j in "${!SCALES[@]}"; do printf 'scale\t%s\t%s\t%s\t%s\t%s\n' "$((j + 1))" "${SC_C[$j]}" "${SC_M[$j]}" "${SC_MB[$j]}" "${SC_F[$j]}"; done
  printf 'submitted\t%s\n' "$(date -u +%FT%TZ)"
  [ -n "$BASE" ] && printf 'base\t%s\n' "$BASE"
  for k in "${!NAMES[@]}"; do
    lock=none; [ -f "${TREES[$k]}/pixi.lock" ] && lock="$(sha256sum < "${TREES[$k]}/pixi.lock" | cut -d' ' -f1)"
    printf 'side\t%s\t%s\t%s\t%s\t%s\n' "${NAMES[$k]}" "${TREES[$k]}" "$(git -C "${TREES[$k]}" rev-parse HEAD 2>/dev/null)" "${SH[$k]}" "$lock"
  done
} > "$GATE/gate.tsv"

# setup A: every side must match the stored base before anything is submitted
if [ -n "$BASE" ]; then
  for k in "${!NAMES[@]}"; do
    echo "== settings of side ${NAMES[$k]} against the base $BASE"
    python3 "$GATE/tools/scripts/gate/slurm/gate_match.py" "$BASE" "$GATE" "${NAMES[$k]}" \
      || undo "side ${NAMES[$k]} does not match the base; nothing submitted"
  done
fi

out="$(sbatch --group "$GATE/group.txt" --parsable)"; rc=$?
if [ $rc -ne 0 ]; then
  echo "gate_submit.sh: the group was not submitted (sbatch exit $rc; walls' message above)" >&2
  printf 'failed\tgroup\tsbatch exit %s\n' "$rc" >> "$GATE/gate.tsv"
  exit $rc
fi
IDS=($(printf '%s\n' "$out" | sed 's/;.*//' | grep -E '^[0-9]+$'))
PER=$((1 + WON + ${#SCALES[@]}))
if [ ${#IDS[@]} -ne $((PER * ${#NAMES[@]})) ]; then
  echo "gate_submit.sh: sbatch exit 0 but ${#IDS[@]} job id(s) for ${#NAMES[@]} side(s) of $PER line(s); its output:" >&2
  printf '%s\n' "$out" >&2
  # the jobs may exist: keep what sbatch said, so they can be found and cancelled
  printf 'failed\tgroup\tunreadable ids: %s\n' "$(printf '%s' "$out" | tr '\n\t' '  ')" >> "$GATE/gate.tsv"
  exit 1
fi
for k in "${!NAMES[@]}"; do
  printf 'job\t%s\t%s\n' "${NAMES[$k]}" "${IDS[$((PER * k))]}" >> "$GATE/gate.tsv"
  printf '%s %s\n' "${NAMES[$k]}" "${IDS[$((PER * k))]}"
  if [ $WON = 1 ]; then
    printf 'jobwide\t%s\t%s\n' "${NAMES[$k]}" "${IDS[$((PER * k + 1))]}" >> "$GATE/gate.tsv"
    printf '%s-wide %s\n' "${NAMES[$k]}" "${IDS[$((PER * k + 1))]}"
  fi
  for j in "${!SCALES[@]}"; do
    printf 'jobscale\t%s\t%s\t%s\n' "${NAMES[$k]}" "$((j + 1))" "${IDS[$((PER * k + 1 + WON + j))]}" >> "$GATE/gate.tsv"
    printf '%s-scale%s %s\n' "${NAMES[$k]}" "$((j + 1))" "${IDS[$((PER * k + 1 + WON + j))]}"
  done
done
