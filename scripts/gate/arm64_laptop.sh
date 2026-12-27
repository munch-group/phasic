#!/usr/bin/env bash
# The arm64 gate on an Apple-silicon Mac (refactor phase 1, D-5 as amended
# 2026-12-23: a green run of this script on the user's laptop counts as the
# arm64 gate, as does a green arm64-gates.yml run on GitHub). The steps are
# arm64-gates.yml's, in its order:
#
#   1 build      pixi install; pixi run install-dev
#   2 fingerprint  toolchain, OpenMP, MPFR, XLA FFI (scripts/fixtures/ab_fingerprint.py)
#   3 equivalence  pytest -m equivalence
#   4 gate-files   pytest tests/pytest/test_gate_*.py
#   5 jit-cpp      JIT source rule, pmf_from_cpp, cppimport modules, API fingerprint
#   6 ctest        native CTest; every test but test_c passes, test_c fails (OI-141)
#
# usage: arm64_laptop.sh TREE OUTDIR [--mb MB] [--allow-dirty]
#
# TREE: a checkout of the branch to gate (its own pixi environment is built
# or updated here). It must be clean (git status empty) unless --allow-dirty;
# the commit and any diff are recorded. OUTDIR: a new or empty folder; copy it
# into the box as ~/phasic/.p1_artifacts/laptop-arm64-<commit>/.
# --mb: runcap's RSS cap per step (default 8000; macOS has no RLIMIT_DATA,
# so the watchdog is the only cap). Run one heavy job at a time on the laptop:
# quit the heavy apps first. Takes about 20-40 minutes.
#
# Every step runs even when an earlier test step fails (the build must pass).
# OUTDIR/summary.txt lists each step with its exit code and seconds; its last
# line is "ARM64 GATE PASS" or "ARM64 GATE FAIL". The script exits 0 or 1
# accordingly.
set -uo pipefail
[ $# -ge 2 ] || { sed -n '2,30p' "$0"; exit 2; }
T=$(cd "$1" && pwd) || exit 2
OUT=$2; shift 2
MB=8000; DIRTY=0
while [ $# -gt 0 ]; do
    case "$1" in
        --mb) MB=$2; shift 2 ;;
        --allow-dirty) DIRTY=1; shift ;;
        *) echo "unknown option $1"; exit 2 ;;
    esac
done
[ "$(uname -s)" = Darwin ] && [ "$(uname -m)" = arm64 ] || { echo "not an arm64 Mac ($(uname -sm))"; exit 2; }
mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
[ -z "$(ls -A "$OUT")" ] || { echo "$OUT is not empty"; exit 2; }
unset PHASIC_SOURCE_DIR
cd "$T"
if [ -n "$(git status --porcelain)" ]; then
    [ $DIRTY = 1 ] || { git status --short | head; echo "the tree is not clean (--allow-dirty records the diff)"; exit 2; }
    git diff HEAD > "$OUT/tree.diff"; git status --porcelain > "$OUT/tree.status"
fi
{
    echo "commit $(git rev-parse HEAD)"
    echo "branch $(git rev-parse --abbrev-ref HEAD)"
    echo "start $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "host $(sw_vers -productName) $(sw_vers -productVersion) $(uname -m) $(sysctl -n machdep.cpu.brand_string 2>/dev/null)"
    echo "mb $MB"
    echo "dirty $DIRTY"
} > "$OUT/meta.txt"
cat "$OUT/meta.txt"

RC="pixi run python scripts/gate/runcap.py --mb $MB --timeout 3600 --"
: > "$OUT/summary.txt"
FAIL=0
step() {  # step NAME CMD...  (runs CMD with bash -c, logs to OUT/NAME.log)
    local name=$1; shift
    local t0=$SECONDS
    echo "== $name  $(date +%H:%M:%S)"
    bash -c "$*" > "$OUT/$name.log" 2>&1
    local rc=$?
    local dt=$((SECONDS - t0))
    tail -3 "$OUT/$name.log"
    local verdict=PASS; [ $rc -eq 0 ] || { verdict=FAIL; FAIL=1; }
    printf '%-12s %s  exit %d  %ds\n' "$name" "$verdict" "$rc" "$dt" | tee -a "$OUT/summary.txt"
    return $rc
}

step build "pixi install --locked && pixi run install-dev" || {
    echo "ARM64 GATE FAIL (build)" | tee -a "$OUT/summary.txt"; exit 1; }
step fingerprint ".pixi/envs/default/bin/python -I scripts/fixtures/ab_fingerprint.py > '$OUT/fingerprint.json'"
# each pytest step must also have tested something: junit_check.py fails a
# step whose file ran no test or whose module had every test skipped
JC=".pixi/envs/default/bin/python -I scripts/gate/junit_check.py"
step equivalence "$RC python -m pytest tests/pytest -m equivalence -v --junitxml='$OUT/equivalence.xml' \
    && $JC '$OUT/equivalence.xml'"
step gate-files "$RC python -m pytest \$(ls tests/pytest/test_gate_*.py) -v --junitxml='$OUT/gate-files.xml' \
    && $JC '$OUT/gate-files.xml'"
step jit-cpp "$RC python -m pytest tests/pytest/test_jit_source_rule.py tests/pytest/test_pmf_from_cpp_values.py \
    tests/pytest/test_cpp_from_callback.py tests/pytest/test_cpp_add_epoch_lossless.py \
    tests/pytest/test_cpp_api_assignment.py tests/pytest/test_g5_api_fingerprint.py -v --junitxml='$OUT/jit-cpp.xml' \
    && $JC '$OUT/jit-cpp.xml'"
CT=$(mktemp -d "${TMPDIR:-/tmp}/phasic-ctest.XXXXXX")   # outside the tree, removed at exit
trap 'rm -rf "$CT"' EXIT
step ctest "set -e
    pixi run cmake -S . -B '$CT' -DPHASIC_BUILD_TESTS=ON
    pixi run cmake --build '$CT' --target test_c test_cpp test_cpp_p0c_pins test_cpp_api_cases -j 4
    pixi run ctest --test-dir '$CT' --output-on-failure --no-tests=error -E '^test_c\$'
    if pixi run ctest --test-dir '$CT' -R '^test_c\$' > '$OUT/ctest_c.log' 2>&1; then
        cat '$OUT/ctest_c.log'; echo 'test_c passed: OI-141 may be fixed; update this script and arm64-gates.yml'; exit 1
    fi
    grep -q '(Failed)' '$OUT/ctest_c.log' || { cat '$OUT/ctest_c.log'; echo 'test_c did not fail by assertion (OI-141 expects Failed)'; exit 1; }
    rm -rf '$CT'"

echo "end $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$OUT/meta.txt"
if [ $FAIL -eq 0 ]; then echo "ARM64 GATE PASS" | tee -a "$OUT/summary.txt"; exit 0; fi
echo "ARM64 GATE FAIL" | tee -a "$OUT/summary.txt"; exit 1
