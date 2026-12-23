#!/bin/bash
# Run a sanitizer job's tests and check the reports (refactor phase 1,
# §4.12). usage: run.sh asan|tsan TREE OUTDIR [--mb MB]
# TREE's environment must hold the sanitized build (build.sh). The sanitizer
# runtime is preloaded into the interpreter; every report goes to
# OUTDIR/logs; pytest runs through run_pytest.py (golden launcher: canonical
# XLA flags, one CPU, OMP_NUM_THREADS set) under runcap with --no-rlimit
# (ASan's shadow memory exceeds any RLIMIT_DATA) and its RSS watchdog.
# Then the positive control (positive_control.c, OI-180): a small library
# built with the job's flags, run in the same launcher and preload, whose
# reports (OUTDIR/control) must all be written and parsed.
# Exit: 0 only if pytest passed, every report is a known finding AND the
# control was reported.
set -u
MODE="${1:?asan|tsan}"; T="$(cd "${2:?TREE}" && pwd)"; OUT="${3:?OUTDIR}"; MB=6000
[ "${4:-}" = "--mb" ] && MB="${5:?MB}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="$T/.pixi/envs/default/bin/python"
mkdir -p "$OUT/logs" "$OUT/control"; rm -f "$OUT"/logs/* "$OUT"/control/* "$OUT/libsanctl.so"
P=tests/pytest
case "$MODE" in
  asan)
    # builders, elimination, FFI handlers, serialize, thread-local teardown
    FILES="$P/test_gate_persistent_graph_reuse.py $P/test_ffi_stale_graph_cache.py
           $P/test_gate_elimination_bit_identity.py $P/test_parallel_elimination_weight_modes.py
           $P/test_hierar_elimination_env.py $P/test_ffi.py $P/test_ffi_explicit_batch.py
           $P/test_gate_ffi_vs_pybind.py $P/test_ffi_vmap_broadcast.py
           $P/test_gate_serialize_roundtrip.py $P/test_serialize_constant_roundtrip.py
           $P/test_from_serialized_find_vertex.py $P/test_thread_local_teardown.py"
    OMP=2; EXTRA=()
    PRE="$(cc -print-file-name=libasan.so):$(cc -print-file-name=libubsan.so)"
    CTL_CC=(cc -fsanitize=address,undefined -fsanitize-recover=all)
    setlogs() {
      export ASAN_OPTIONS="detect_leaks=0:halt_on_error=0:abort_on_error=0:symbolize=1:log_path=$1/asan"
      export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=0:symbolize=1:log_path=$1/ubsan"
    }
    ;;
  tsan)
    # one batched FFI test file and the SCC parallelism smoke test; the
    # cpu/wall timing test is meaningless on one CPU under TSan (OI-176)
    FILES="$P/test_ffi_explicit_batch.py $P/test_scc_parallelism_smoke.py"
    OMP=4; EXTRA=(-k "not test_cpu_time_exceeds_wall_time")
    PRE=""
    for n in libclang_rt.tsan.so libclang_rt.tsan-x86_64.so; do
      f="$(clang -print-file-name=$n)"; [ -f "$f" ] && { PRE="$f"; break; }
    done
    [ -n "$PRE" ] || { echo "no shared TSan runtime found for clang"; exit 2; }
    ARCHER="$(ls /usr/lib/llvm-*/lib/libarcher.so 2>/dev/null | head -1)"
    [ -n "$ARCHER" ] || { echo "libarcher.so not found (libomp-dev)"; exit 2; }
    export OMP_TOOL_LIBRARIES="$ARCHER" ARCHER_OPTIONS="verbose=1"
    CTL_CC=(clang -fsanitize=thread -shared-libsan -fopenmp)
    setlogs() {
      export TSAN_OPTIONS="halt_on_error=0:ignore_noninstrumented_modules=1:second_deadlock_stack=1:log_path=$1/tsan"
    }
    ;;
  *) echo "mode must be asan or tsan"; exit 2 ;;
esac
echo "preload: $PRE"
setlogs "$OUT/logs"
cd "$T"
"$PY" "$T/scripts/gate/runcap.py" --no-rlimit --mb "$MB" --timeout 3600 -- \
  env LD_PRELOAD="$PRE" "$PY" "$HERE/run_pytest.py" --omp "$OMP" -- \
  -p no:cacheprovider -q -s -o addopts="" --timeout=1200 "${EXTRA[@]}" $FILES 2>&1 | tee "$OUT/pytest.log"
prc=${PIPESTATUS[0]}
echo "pytest/runcap exit: $prc"
grep -m1 "^SANITIZER_LIBS" "$OUT/pytest.log" || echo "NOTE: no SANITIZER_LIBS line"
if [ "$MODE" = tsan ]; then
  # D-10: the run counts only if LLVM libomp ran and Archer was loaded into it
  libs="$(grep -m1 "^SANITIZER_LIBS" "$OUT/pytest.log")"
  case "$libs" in *libomp*) ;; *) echo "D-10: LLVM libomp was not loaded"; prc=1 ;; esac
  case "$libs" in *libarcher*) ;; *) echo "D-10: Archer (libarcher) was not loaded"; prc=1 ;; esac
  case "$libs" in *libgomp*) echo "D-10: libgomp was loaded as well (two OpenMP runtimes)";; esac
fi
# -s above: pytest must not capture fd 2, because UBSan beside GCC's ASan
# ignores log_path and reports on stderr (found by the positive control,
# 2026-12-23); the captured stderr is scanned with the log files
"$PY" -I "$HERE/check_reports.py" --job "$MODE" --stderr "$OUT/pytest.log" "$OUT/logs" "$HERE/known_findings.txt"
crc=$?
# positive control: built with the job's sanitizer flags, run like the tests
echo "== positive control ($MODE)"
CTL="$OUT/libsanctl.so"
"${CTL_CC[@]}" -O1 -g -fno-omit-frame-pointer -shared -fPIC -o "$CTL" "$HERE/positive_control.c"
brc=$?
if [ $brc -eq 0 ]; then
  setlogs "$OUT/control"
  env LD_PRELOAD="$PRE" "$PY" "$HERE/positive_control.py" --omp "$OMP" --job "$MODE" "$CTL" \
    2>&1 | tee "$OUT/control.log"
  echo "control run exit: ${PIPESTATUS[0]} (a sanitizer may end it; the reports decide)"
  "$PY" -I "$HERE/check_reports.py" --job "$MODE" --expect-control --stderr "$OUT/control.log" "$OUT/control"
  krc=$?
else
  echo "control build failed"; krc=1
fi
[ $prc -eq 0 ] && [ $crc -eq 0 ] && [ $krc -eq 0 ] && { echo "SANITIZER JOB PASS ($MODE)"; exit 0; }
echo "SANITIZER JOB FAIL ($MODE): pytest $prc, reports $crc, control $krc"; exit 1
