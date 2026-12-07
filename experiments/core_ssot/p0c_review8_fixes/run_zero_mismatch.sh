#!/bin/bash
# usage: run_zero_mismatch.sh WORKTREE OUTLOG [CASES...] -- one case per process
WT=$1; OUT=$2; shift 2
P=/Users/kmt/phasic/.claude/worktrees/p0c-core-fixes/experiments/core_ssot/p0c_review8_fixes/probe_zero_and_mismatch_batches.py
cd "$WT"
CASES=${*:-$(env -u PHASIC_SOURCE_DIR pixi run python "$P" --list 2>/dev/null | tail -1)}
: > "$OUT"
for c in $CASES; do
  r=$(env -u PHASIC_SOURCE_DIR pixi run python /Users/kmt/phasic/.claude/worktrees/p0c-core-fixes/scripts/gate/runcap.py --mb 4000 -- python "$P" "$c" 2>&1 | grep -E "^$c:|\[runcap\] exit" | tr '\n' ' ')
  echo "$c => $r" >> "$OUT"
done
