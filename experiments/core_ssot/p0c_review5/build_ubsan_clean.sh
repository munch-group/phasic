#!/bin/bash
# Build probe_ubsan_clean against the worktree's (== d13ec650) sources with
# ASan + UBSan, then run each case in its own process.
set -e
cd "$(dirname "$0")"
T=../../..
OBJ=obj; rm -rf $OBJ; mkdir -p $OBJ
INC="-I$T -I$T/api/cpp -I$T/api/c -I$T/src/cpp -I$T/src/c"
SAN="-fsanitize=address,undefined"
for f in phasic phasic_hash phasic_log scc_synthetic scc_compose; do
  cc -O0 -g $SAN -fPIC -c $T/src/c/$f.c -o $OBJ/$f.o $INC 2>/dev/null
done
c++ -O0 -g $SAN -std=c++17 -c $T/src/cpp/phasiccpp.cpp -o $OBJ/phasiccpp.o $INC 2>/dev/null
c++ -O0 -g $SAN -std=c++17 -c $T/api/cpp/scc_graph.cpp -o $OBJ/scc_graph.o $INC 2>/dev/null
c++ -O0 -g $SAN -std=c++17 -c probe_ubsan_clean.cpp -o $OBJ/probe.o $INC 2>/dev/null
c++ $SAN $OBJ/*.o -o probe_ubsan_clean
echo BUILD OK
set +e
for c in clean prev edge_upd; do
  echo "=== case $c"
  ./probe_ubsan_clean $c 2>&1 | grep -E "reached|done|moments|pdf|rt V|edges|V=|weight|ASSERT|runtime error|ERROR: AddressSanitizer|SUMMARY" | head -12
  echo "exit ${PIPESTATUS[0]}"
done
rm -rf $OBJ probe_ubsan_clean probe_ubsan_clean.dSYM
