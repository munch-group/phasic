#!/bin/bash
# usage: run_suite.sh --out DIR [--tree DIR] [--mb N] [--file-timeout S]
#                     [--shard I/N] [--durations FILE] [--marker EXPR]
#                     [--split F=K ...] [--exclude F ...] [--list] [--files F ...]
#
# Phase 0a gate runner (plans-and-findings/core-ssot-p0a-prerequisites-plan.md
# §2.1, §11.2), the versioned successor of .git/claude-scratch/gate2.sh: one
# memory-capped pytest process per test file; per file a junit xml, a log and a
# status line "file<TAB>exit<TAB>last summary line"; DONE when finished.
# Compare two runs with compare.py.
#
# - --out is required and must not lie inside a LINKED git worktree (results
#   there are deleted with the worktree). An existing --out is replaced only if
#   it carries this tool's marker file (.run_suite_out). Nothing is created
#   before that refusal.
# - $OUT/source.txt records the tested commit, branch, tree diff and installed
#   package at the start and the end (provenance.py); rerun.sh appends.
# - --split F=K (repeatable; cluster plan D-7) runs file F as K pytest
#   processes, part i keeping part i of K of its tests by test id
#   (pytest_split/gate_split.py, balanced by test_durations.json). Each part
#   is a status row "F#part<i>of<K>" with its own xml, log and
#   <name>.split.json report; merge_shards.py joins them into one row of F,
#   and compare.py refuses folders that still hold parts.
# - --exclude F (repeatable) leaves test file F out of the run (suite_files.py).
# - Runs under macOS bash 3.2; JSON and sharding are done in suite_files.py.
# - LC_ALL=C only for the text tools; the pytest runs keep the caller's locale
#   (as gate2.sh did).
HERE="$(cd "$(dirname "$0")" && pwd)"
TREE="$(cd "$HERE/../.." && pwd)"
OUT=""; MB=8000; FTO=3000; SHARD=""; DUR=""; MARK="not slow"; LIST=0
FILES=(); SPLITS=(); EXCL=()
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift 2;;
    --tree) TREE="$(cd "$2" && pwd)"; shift 2;;
    --mb) MB="$2"; shift 2;;
    --file-timeout) FTO="$2"; shift 2;;
    --shard) SHARD="$2"; shift 2;;
    --durations) DUR="$2"; shift 2;;
    --marker) MARK="$2"; shift 2;;
    --split) SPLITS+=(--split "$2"); shift 2;;
    --exclude) EXCL+=(--exclude "$2"); shift 2;;
    --list) LIST=1; shift;;
    --files) shift; while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do FILES+=("$1"); shift; done;;
    *) echo "run_suite.sh: unknown option $1" >&2; exit 2;;
  esac
done

ARGS=(--tree "$TREE" --file-timeout "$FTO" --timeouts "$HERE/file_timeouts.txt")
[ -n "$SHARD" ] && ARGS+=(--shard "$SHARD")
[ -n "$DUR" ] && ARGS+=(--durations "$DUR")
[ ${#SPLITS[@]} -gt 0 ] && ARGS+=("${SPLITS[@]}")
[ ${#EXCL[@]} -gt 0 ] && ARGS+=("${EXCL[@]}")
[ ${#FILES[@]} -gt 0 ] && ARGS+=(--files "${FILES[@]}")
PLAN="$(python3 "$HERE/suite_files.py" "${ARGS[@]}")" || exit 2
if [ "$LIST" = 1 ]; then printf '%s\n' "$PLAN"; exit 0; fi

[ -n "$OUT" ] || { echo "run_suite.sh: --out DIR is required" >&2; exit 2; }
# nothing is created before the linked-worktree refusal below (OI-137 (2))
OUTREAL="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$OUT")"
# refuse a path inside a LINKED worktree (every worktree but the first = main)
LINKED="$(git -C "$TREE" worktree list --porcelain | LC_ALL=C awk '/^worktree /{n++; if (n>1) print substr($0,10)}')"
while IFS= read -r wt; do
  [ -z "$wt" ] && continue
  WTREAL="$(python3 -c 'import os,sys; print(os.path.realpath(sys.argv[1]))' "$wt")"
  case "$OUTREAL/" in "$WTREAL"/*)
    echo "run_suite.sh: refusing --out inside the linked worktree $wt (results would be deleted with it)" >&2
    exit 2;;
  esac
done <<< "$LINKED"
mkdir -p "$(dirname "$OUT")"
if [ -e "$OUT" ]; then
  if [ -f "$OUT/.run_suite_out" ]; then rm -rf "$OUT"
  else echo "run_suite.sh: $OUT exists and is not a run_suite.sh output (no marker); refusing to delete it" >&2; exit 2
  fi
fi
mkdir -p "$OUT"; : > "$OUT/.run_suite_out"; : > "$OUT/status.tsv"
# provenance (OI-137 (8)): commit, branch, tree diff, installed package; again at the end
python3 "$HERE/provenance.py" --tree "$TREE" --label start > "$OUT/source.txt" \
  || echo "provenance: start record failed" >> "$OUT/source.txt"
python3 "$HERE/suite_files.py" --tree "$TREE" 2>&1 >/dev/null | grep '^untracked: ' > "$OUT/untracked.txt"
if [ -s "$OUT/untracked.txt" ]; then
  echo "run_suite.sh: WARNING: untracked test files are not run:" >&2; cat "$OUT/untracked.txt" >&2
fi

cd "$TREE" || exit 1
printf '%s\n' "$PLAN" | while IFS="$(printf '\t')" read -r f to part; do
  [ -z "$f" ] && continue
  if [ -z "$part" ]; then
    key="$f"; n=$(echo "$f" | LC_ALL=C tr '/' '_')
    python3 "$HERE/runcap.py" --mb "$MB" --timeout "$to" -- \
      pixi run python -m pytest "$f" -m "$MARK" -p no:cacheprovider -q -rA \
      --junitxml="$OUT/$n.xml" --durations=5 < /dev/null > "$OUT/$n.log" 2>&1
    rc=$?
  else
    key="$f#part${part%/*}of${part#*/}"; n=$(echo "$key" | LC_ALL=C tr '/' '_')
    PYTHONPATH="$HERE/pytest_split${PYTHONPATH:+:$PYTHONPATH}" PHASIC_GATE_SPLIT="$part" \
    PHASIC_GATE_SPLIT_DURATIONS="$HERE/test_durations.json" PHASIC_GATE_SPLIT_REPORT="$OUT/$n.split.json" \
    python3 "$HERE/runcap.py" --mb "$MB" --timeout "$to" -- \
      pixi run python -m pytest "$f" -m "$MARK" -p no:cacheprovider -p gate_split -q -rA \
      --junitxml="$OUT/$n.xml" --durations=5 < /dev/null > "$OUT/$n.log" 2>&1
    rc=$?
  fi
  s=$(LC_ALL=C tr '\r' '\n' < "$OUT/$n.log" | LC_ALL=C grep -aE "^(=+ )?[0-9]+ (passed|failed|skipped|error|deselected|xfailed|xpassed)|no tests ran|KILLED" | tail -1)
  printf '%s\t%s\t%s\n' "$key" "$rc" "$s" >> "$OUT/status.tsv"
done
python3 "$HERE/provenance.py" --tree "$TREE" --label end --against "$OUT/source.txt" >> "$OUT/source.txt" \
  || echo "provenance: end record failed" >> "$OUT/source.txt"
echo DONE > "$OUT/DONE"
