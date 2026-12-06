#!/bin/bash
# usage: run_cpp_direct_cells.sh SOURCE_TREE BUILD_DIR -- builds
# probe_cpp_direct_cells.cpp against SOURCE_TREE's C/C++ sources (-O2, no
# OpenMP/MPFR, as run_factorial_cpp.sh) and runs each cell in its own process
# under scripts/gate/runcap.py (3000 MB, 120 s).
set -u
T="$(cd "$1" && pwd)"; B="$2"; mkdir -p "$B/obj"
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../.." && pwd)"
INC="-I$T -I$T/api/cpp -I$T/api/c -I$T/src/cpp -I$T/src/c"
for f in phasic phasic_hash phasic_log scc_synthetic scc_compose; do
  cc -O2 -fPIC -c "$T/src/c/$f.c" -o "$B/obj/$f.o" $INC 2>/dev/null || { echo "BUILD_FAIL $f.c"; exit 3; }
done
c++ -O2 -std=c++17 -c "$T/src/cpp/phasiccpp.cpp" -o "$B/obj/phasiccpp.o" $INC 2>/dev/null || { echo "BUILD_FAIL phasiccpp"; exit 3; }
c++ -O2 -std=c++17 -c "$T/api/cpp/scc_graph.cpp" -o "$B/obj/scc_graph.o" $INC 2>/dev/null || { echo "BUILD_FAIL scc_graph"; exit 3; }
c++ -O2 -std=c++17 -c "$HERE/probe_cpp_direct_cells.cpp" -o "$B/obj/probe.o" $INC || { echo "BUILD_FAIL probe"; exit 3; }
c++ "$B"/obj/*.o -o "$B/probe_cpp_direct_cells" || { echo "LINK_FAIL"; exit 3; }
for c in valid invalid_row negative; do
  out="$(python3 "$REPO/scripts/gate/runcap.py" --mb 3000 --timeout 120 -- "$B/probe_cpp_direct_cells" "$c" 2>&1)"
  rc=$?
  line="$(printf '%s\n' "$out" | grep -m1 "^CELL ")"
  [ -z "$line" ] && line="CELL cpp_$c CRASH exit $rc: $(printf '%s\n' "$out" | grep -v '^\[runcap\]' | tail -2 | tr '\n' ' ' | cut -c1-160)"
  echo "$line"
done
