#!/bin/bash
# Build probe_vertex_assign against the patched copy in ./tree (plan D-2 (a)), with ASan.
set -e
cd "$(dirname "$0")"
T=tree
OBJ=obj; rm -rf $OBJ; mkdir -p $OBJ
INC="-I$T -I$T/api/cpp -I$T/api/c -I$T/src/cpp -I$T/src/c"
for f in phasic phasic_hash phasic_log scc_synthetic scc_compose; do
  cc -O0 -g -fsanitize=address -fPIC -std=gnu11 -c $T/src/c/$f.c -o $OBJ/$f.o $INC
done
c++ -O0 -g -fsanitize=address -std=c++17 -c $T/src/cpp/phasiccpp.cpp -o $OBJ/phasiccpp.o $INC
c++ -O0 -g -fsanitize=address -std=c++17 -c $T/api/cpp/scc_graph.cpp -o $OBJ/scc_graph.o $INC
c++ -O0 -g -fsanitize=address -std=c++17 -c probe_vertex_assign.cpp -o $OBJ/probe.o $INC
c++ -fsanitize=address $OBJ/*.o -o probe_vertex_assign
echo BUILD OK
