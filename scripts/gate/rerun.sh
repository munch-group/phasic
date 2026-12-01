#!/bin/bash
# usage: rerun.sh --out DIR [--mb N] [--file-timeout S] [--marker EXPR] FILE [FILE ...]
#
# Rerun specific test files INTO an existing run_suite.sh output directory
# (no wipe): replaces their xml/log and their status.tsv lines. Versioned
# successor of .git/claude-scratch/gate_rerun.sh (phase 0a, plan §2.1). The
# directory must carry run_suite.sh's marker (.run_suite_out). Per-file
# timeouts from file_timeouts.txt apply, as in run_suite.sh. Appends a
# provenance record ("record: rerun", provenance.py) to $OUT/source.txt.
HERE="$(cd "$(dirname "$0")" && pwd)"
TREE="$(cd "$HERE/../.." && pwd)"
OUT=""; MB=8000; FTO=3000; MARK="not slow"; FILES=()
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift 2;;
    --mb) MB="$2"; shift 2;;
    --file-timeout) FTO="$2"; shift 2;;
    --marker) MARK="$2"; shift 2;;
    --*) echo "rerun.sh: unknown option $1" >&2; exit 2;;
    *) FILES+=("$1"); shift;;
  esac
done
[ -n "$OUT" ] || { echo "rerun.sh: --out DIR is required" >&2; exit 2; }
[ -f "$OUT/.run_suite_out" ] || { echo "rerun.sh: $OUT is not a run_suite.sh output (no marker)" >&2; exit 2; }
[ ${#FILES[@]} -gt 0 ] || { echo "rerun.sh: no test files given" >&2; exit 2; }
PLAN="$(python3 "$HERE/suite_files.py" --tree "$TREE" --file-timeout "$FTO" \
        --timeouts "$HERE/file_timeouts.txt" --files "${FILES[@]}")" || exit 2
cd "$TREE" || exit 1
# provenance (OI-137 (8)): what this rerun tested, appended to the run's record
python3 "$HERE/provenance.py" --tree "$TREE" --label rerun --against "$OUT/source.txt" \
  --files "${FILES[@]}" >> "$OUT/source.txt" || echo "provenance: rerun record failed" >> "$OUT/source.txt"
printf '%s\n' "$PLAN" | while IFS="$(printf '\t')" read -r f to; do
  [ -z "$f" ] && continue
  n=$(echo "$f" | LC_ALL=C tr '/' '_')
  rm -f "$OUT/$n.xml"
  python3 "$HERE/runcap.py" --mb "$MB" --timeout "$to" -- \
    pixi run python -m pytest "$f" -m "$MARK" -p no:cacheprovider -q -rA \
    --junitxml="$OUT/$n.xml" --durations=5 < /dev/null > "$OUT/$n.log" 2>&1
  rc=$?
  s=$(LC_ALL=C tr '\r' '\n' < "$OUT/$n.log" | LC_ALL=C grep -aE "^(=+ )?[0-9]+ (passed|failed|skipped|error|deselected|xfailed|xpassed)|no tests ran|KILLED" | tail -1)
  # fixed-string match on the first field (OI-137 (3): grep -v treated the path
  # as a regex); ENVIRON, not -v, because awk -v interprets backslash escapes
  F="$f" LC_ALL=C awk -F'\t' '$1 != ENVIRON["F"]' "$OUT/status.tsv" > "$OUT/status.tmp"; mv "$OUT/status.tmp" "$OUT/status.tsv"
  printf '%s\t%s\t%s\n' "$f" "$rc" "$s" >> "$OUT/status.tsv"
done
