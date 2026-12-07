#!/bin/bash
# Review 6: compile the JIT C sources (installed tree of the derisk worktree)
# with several explicit C dialects, syntax-only, to see whether the JIT's
# "compiler default dialect" (D-5 (a)) is robust to compilers whose default
# differs (GCC 15 defaults to gnu23; GCC < 5 to gnu90). Apple clang only here.
ROOT=$(/Users/kmt/phasic/.claude/worktrees/p0c-derisk/.pixi/envs/default/bin/python -c "import phasic, pathlib; print(phasic._jit_source_root())")
echo "root: $ROOT"
cc --version | head -1
for std in c11 gnu11 gnu17 gnu2x c2x gnu89; do
  ok=0; fail=0
  for f in src/c/phasic.c src/c/phasic_hash.c src/c/phasic_log.c src/c/scc_synthetic.c src/c/scc_compose.c; do
    out=$(cc -std=$std -fsyntax-only -I$ROOT -I$ROOT/api/c -I$ROOT/src/c $ROOT/$f 2>&1)
    rc=$?
    nerr=$(echo "$out" | grep -c " error:")
    nwarn=$(echo "$out" | grep -c " warning:")
    echo "  std=$std $f rc=$rc errors=$nerr warnings=$nwarn"
    if [ $rc -ne 0 ]; then echo "$out" | grep " error:" | head -5 | sed 's/^/      /'; fi
  done
done
