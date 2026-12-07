#!/bin/bash
# usage: run_dedicated_cells.sh WORKTREE OUT_LOG [skip-posinf]
# Each cell of probe_dedicated_cells.py in its own process, with WORKTREE's
# interpreter by absolute path, under scripts/gate/runcap.py; PHASIC_SOURCE_DIR
# unset (no cell compiles). +inf has no base cell (it exhausts memory there):
# pass skip-posinf for the base.
set -u
WT="$1"; LOG="$2"; SKIP="${3:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
PY="$WT/.pixi/envs/default/bin/python"
unset PHASIC_SOURCE_DIR
CELLS="direct_valid direct_invalid_row direct_negative_reward continuous_misuse mv_valid mv_invalid_row mv_negative mv_nan mv_intmax_plus mv_posinf ffi1d_invalid_row ffi1d_negative ffi1d_nan ffi1d_intmax_plus pybind_invalid_row pybind_negative pybind_nan pybind_intmax_plus"
: > "$LOG"
echo "worktree $WT; phasic $("$PY" -c 'import phasic; print(phasic.__file__)' 2>/dev/null)" >> "$LOG"
for c in $CELLS; do
  if [ "$c" = mv_posinf ] && [ "$SKIP" = skip-posinf ]; then
    echo "CELL $c SKIPPED (exhausts memory on this tree)" >> "$LOG"; continue
  fi
  out="$(/Users/kmt/phasic/.pixi/envs/default/bin/python "$REPO/scripts/gate/runcap.py" --mb 3000 --timeout 300 -- "$PY" "$HERE/probe_dedicated_cells.py" "$c" 2>&1)"
  rc=$?
  line="$(printf '%s\n' "$out" | grep -m1 "^CELL $c ")"
  if [ -z "$line" ]; then
    line="CELL $c CRASH exit $rc: $(printf '%s\n' "$out" | grep -v '^\[runcap\]' | tail -2 | tr '\n' ' ' | cut -c1-160)"
  fi
  echo "$line" >> "$LOG"
done
cat "$LOG"
