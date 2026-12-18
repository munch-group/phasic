#!/bin/bash
# Phase 0c (OI-118, decision D-2): standalone ASan + UBSan build of the C++
# API from a given source tree, then each assignment case of
# cpp_api_cases.cpp in its OWN process (ASan aborts at its first report).
#
# usage: build_cpp_api_asan.sh SOURCE_TREE pass|fail [BUILD_DIR]
#   pass: every case must pass (exit 0, "CASE_OK", no ASan/UBSan report)
#   fail: every case must fail (positive control on the unfixed base): an
#         ASan/UBSan report, a failed assertion or an abnormal exit
# Prints one line per case: "<case> PASS" or "<case> FAIL (<reason>)", then
# "EXPECTATION MET" (exit 0) or "EXPECTATION NOT MET" (exit 1).
# No OpenMP, no MPFR (scc_compose.c guards OpenMP behind PHASIC_HAVE_OPENMP).
# Run it under scripts/gate/runcap.py.
set -u
T="$(cd "${1:?SOURCE_TREE}" && pwd)"
EXPECT="${2:?pass|fail}"
[ "$EXPECT" = pass ] || [ "$EXPECT" = fail ] || { echo "second argument must be pass or fail"; exit 2; }
HERE="$(cd "$(dirname "$0")" && pwd)"
B="${3:-$(mktemp -d -t p0c_asan)}"
mkdir -p "$B/obj"
INC="-I$T -I$T/api/cpp -I$T/api/c -I$T/src/cpp -I$T/src/c"
SAN="-fsanitize=address,undefined -fno-omit-frame-pointer"
echo "source tree: $T ($(git -C "$T" rev-parse --short HEAD 2>/dev/null || echo no-git))"
echo "build dir:   $B"
build() {
  for f in phasic phasic_hash phasic_log scc_synthetic scc_compose; do
    cc -O0 -g -ffp-contract=off $SAN -fPIC -c "$T/src/c/$f.c" -o "$B/obj/$f.o" $INC || return 1
  done
  c++ -O0 -g -ffp-contract=off $SAN -std=c++17 -c "$T/src/cpp/phasiccpp.cpp" -o "$B/obj/phasiccpp.o" $INC || return 1
  c++ -O0 -g -ffp-contract=off $SAN -std=c++17 -c "$T/api/cpp/scc_graph.cpp" -o "$B/obj/scc_graph.o" $INC || return 1
  c++ -O0 -g -ffp-contract=off $SAN -std=c++17 -c "$HERE/cpp_api_cases.cpp" -o "$B/obj/cases.o" $INC || return 1
  c++ $SAN "$B"/obj/*.o -o "$B/cpp_api_cases" || return 1
}
if ! build > "$B/build.log" 2>&1; then
  echo "BUILD FAILED (see $B/build.log)"; tail -20 "$B/build.log"; exit 2
fi
echo "BUILD OK"
CASES="prev_assign cross_vertex cross_edge cross_pedge edge_update vec_erase vec_sort"
met=1
export ASAN_OPTIONS="detect_leaks=0:abort_on_error=0"
export UBSAN_OPTIONS="print_stacktrace=1"
for c in $CASES; do
  out="$("$B/cpp_api_cases" "$c" 2>&1)"; rc=$?
  printf '%s\n' "$out" > "$B/case_$c.log"
  reason=""
  if printf '%s' "$out" | grep -q "ERROR: AddressSanitizer"; then
    reason="ASan: $(printf '%s' "$out" | grep -m1 "ERROR: AddressSanitizer" | sed 's/.*AddressSanitizer: //' | cut -c1-60)"
  elif printf '%s' "$out" | grep -q "runtime error:"; then
    reason="UBSan: $(printf '%s' "$out" | grep -m1 "runtime error:" | sed 's/.*runtime error: //' | cut -c1-60)"
  elif printf '%s' "$out" | grep -q "ASSERT FAIL"; then
    reason="$(printf '%s' "$out" | grep -m1 "ASSERT FAIL" | cut -c1-90)"
  elif [ $rc -ne 0 ] || ! printf '%s' "$out" | grep -q "CASE_OK $c"; then
    reason="abnormal exit $rc"
  fi
  if [ -z "$reason" ]; then
    echo "$c PASS"; [ "$EXPECT" = pass ] || met=0
  else
    echo "$c FAIL ($reason)"; [ "$EXPECT" = fail ] || met=0
  fi
done
if [ $met = 1 ]; then echo "EXPECTATION MET (every case: $EXPECT)"; exit 0; fi
echo "EXPECTATION NOT MET (every case should: $EXPECT)"; exit 1
