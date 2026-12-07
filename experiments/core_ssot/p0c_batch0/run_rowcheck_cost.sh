#!/bin/bash
# usage: run_rowcheck_cost.sh SOURCE_TREE BUILD_DIR [N] [REPS]; derived from run_factorial_cpp.sh: SOURCE_TREE BUILD_DIR -- builds probe_rowcheck_cost.cpp
# against SOURCE_TREE's C/C++ sources (-O2, no OpenMP/MPFR) and runs it.
set -eu
T="$(cd "$1" && pwd)"; B="$2"; mkdir -p "$B/obj"
HERE="$(cd "$(dirname "$0")" && pwd)"
INC="-I$T -I$T/api/cpp -I$T/api/c -I$T/src/cpp -I$T/src/c"
for f in phasic phasic_hash phasic_log scc_synthetic scc_compose; do
  cc -O2 -fPIC -c "$T/src/c/$f.c" -o "$B/obj/$f.o" $INC 2>/dev/null
done
c++ -O2 -std=c++17 -c "$T/src/cpp/phasiccpp.cpp" -o "$B/obj/phasiccpp.o" $INC 2>/dev/null
c++ -O2 -std=c++17 -c "$T/api/cpp/scc_graph.cpp" -o "$B/obj/scc_graph.o" $INC 2>/dev/null
c++ -O2 -std=c++17 -c "$HERE/probe_rowcheck_cost.cpp" -o "$B/obj/probe.o" $INC
c++ "$B"/obj/*.o -o "$B/probe_rowcheck_cost"
"$B/probe_rowcheck_cost" "${3:-60000}" "${4:-31}"
