#!/bin/bash
# Build and install a sanitized phasic into TREE's pixi environment
# (refactor phase 1, §4.12). usage: build.sh asan|tsan TREE
#   asan: system cc/c++ (GCC), PHASIC_SANITIZE=address,undefined
#   tsan: clang/clang++ (with libomp for OpenMP, so Archer can annotate it),
#         PHASIC_SANITIZE=thread
# Symbols and debug info are kept (install.strip=false, CMAKE_STRIP a no-op)
# so reports carry function names. Run under scripts/gate/runcap.py.
set -eu
MODE="${1:?asan|tsan}"; T="$(cd "${2:?TREE}" && pwd)"
case "$MODE" in
  asan) SAN="address,undefined" ;;
  tsan) SAN="thread"; export CC=clang CXX=clang++ ;;
  *) echo "mode must be asan or tsan"; exit 2 ;;
esac
RUN="pixi run --manifest-path $T/pyproject.toml"
PY="$T/.pixi/envs/default/bin/python"
export XLA_FFI_INCLUDE_DIR="$("$PY" -c 'from jax import ffi; print(ffi.include_dir())')"
cd "$T"
$RUN python -m pip install --no-build-isolation --no-deps --force-reinstall \
  --config-settings=install.strip=false \
  --config-settings=cmake.define.CMAKE_STRIP="$(command -v true)" \
  --config-settings=cmake.define.PHASIC_SANITIZE="$SAN" \
  -v . 2>&1 | grep -E "phasic: building with|error|Error|Successfully installed" || true
EXT="$("$PY" -c 'import importlib.util as u; print(u.find_spec("phasic.phasic_pybind").origin)' 2>/dev/null || true)"
[ -n "$EXT" ] || EXT="$(ls "$T"/.pixi/envs/default/lib/python3*/site-packages/phasic/phasic_pybind*.so | head -1)"
echo "extension: $EXT"
echo "linked runtimes:"; ldd "$EXT" | grep -E "omp|asan|ubsan|tsan|clang_rt" || echo "  (no OpenMP or sanitizer runtime in ldd)"
case "$MODE" in
  asan) ldd "$EXT" | grep -E "libasan|libubsan" || { echo "extension does not link libasan/libubsan"; exit 1; } ;;
  tsan) nm -D "$EXT" | grep -q "__tsan_" || { echo "extension has no TSan instrumentation"; exit 1; }
        # D-10: Archer only annotates LLVM's libomp; a libgomp build gives TSan
        # no OpenMP synchronisation and floods or hides reports
        ldd "$EXT" | grep -q "libomp" || { echo "extension does not link LLVM libomp (D-10)"; exit 1; } ;;
esac
echo "BUILD OK ($MODE)"
