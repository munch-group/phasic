#!/bin/bash
# Build and install a sanitized phasic into TREE's pixi environment
# (refactor phase 1, §4.12). usage: build.sh asan|tsan TREE
#   asan: system cc/c++ (GCC), PHASIC_SANITIZE=address,undefined
#   tsan: clang/clang++ (with libomp for OpenMP, so Archer can annotate it),
#         PHASIC_SANITIZE=thread
# Symbols and debug info are kept (install.strip=false, CMAKE_STRIP a no-op)
# so reports carry function names. Run under scripts/gate/runcap.py.
set -euo pipefail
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
BLOG="$(mktemp)"
$RUN python -m pip install --no-build-isolation --no-deps --force-reinstall \
  --config-settings=install.strip=false \
  --config-settings=cmake.define.CMAKE_STRIP="$(command -v true)" \
  --config-settings=cmake.define.PHASIC_SANITIZE="$SAN" \
  -v . > "$BLOG" 2>&1 \
  || { tail -40 "$BLOG"; echo "pip install failed"; exit 1; }
grep -E "phasic: building with|Successfully installed" "$BLOG" || true
# the installed Python sources must be this tree's, so a stale sanitized
# install cannot pass (found without importing phasic: a sanitized
# extension needs the preloaded runtime)
"$PY" - "$T" <<'PYEOF' || { echo "installed phasic is not this tree's"; exit 1; }
import hashlib, importlib.util, os, sys
inst = os.path.dirname(importlib.util.find_spec("phasic").origin)
src = os.path.join(sys.argv[1], "src", "phasic")
bad = []
for d, _, fs in os.walk(src):
    for f in fs:
        if f.endswith(".py"):
            rel = os.path.relpath(os.path.join(d, f), src)
            a = os.path.join(src, rel); b = os.path.join(inst, rel)
            h = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest() if os.path.exists(p) else None
            if h(a) != h(b):
                bad.append(rel)
print(f"install check: {inst}: " + ("OK" if not bad else f"{len(bad)} file(s) differ, e.g. {bad[:3]}"))
sys.exit(1 if bad else 0)
PYEOF
EXT="$("$PY" -c 'import importlib.util as u; print(u.find_spec("phasic.phasic_pybind").origin)' 2>/dev/null || true)"
[ -n "$EXT" ] || EXT="$(ls "$T"/.pixi/envs/default/lib/python3*/site-packages/phasic/phasic_pybind*.so | head -1)"
echo "extension: $EXT"
echo "linked runtimes:"; ldd "$EXT" | grep -E "omp|asan|ubsan|tsan|clang_rt" || echo "  (no OpenMP or sanitizer runtime in ldd)"
case "$MODE" in
  asan) ldd "$EXT" | grep -E "libasan|libubsan" || { echo "extension does not link libasan/libubsan"; exit 1; } ;;
  # no grep -q in these pipelines: under pipefail its early exit kills the
  # writer with SIGPIPE (exit 141) and the check fails on a good build
  tsan) nm -D "$EXT" | grep "__tsan_" > /dev/null || { echo "extension has no TSan instrumentation"; exit 1; }
        # D-10: Archer only annotates LLVM's libomp; a libgomp build gives TSan
        # no OpenMP synchronisation and floods or hides reports
        ldd "$EXT" | grep "libomp" > /dev/null || { echo "extension does not link LLVM libomp (D-10)"; exit 1; } ;;
esac
echo "BUILD OK ($MODE)"
