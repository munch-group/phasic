#!/bin/bash
# Phase 0c Batch 0.4 (v): editable install in a scratch clone. The extension-
# anchored JIT source rule must find the installed tree although Python loads
# from the clone's src/phasic (scikit-build-core's default "redirect" mode).
# usage: run_editable_check.sh WORKTREE SCRATCH_DIR
#   - clones WORKTREE's HEAD into SCRATCH_DIR/clone (git clone --no-hardlinks)
#   - makes SCRATCH_DIR/venv with --system-site-packages on WORKTREE's pixi
#     interpreter (inherits jax, pybind11, scikit-build-core; the WORKTREE
#     environment itself is not modified)
#   - pip install -e the clone (no build isolation, no deps, XLA FFI headers)
#   - runs probe_editable.py with the venv's python, PHASIC_SOURCE_DIR unset
set -u
WT="$(cd "$1" && pwd)"; S="$2"
HERE="$(cd "$(dirname "$0")" && pwd)"
unset PHASIC_SOURCE_DIR
rm -rf "$S/clone" "$S/venv"; mkdir -p "$S"
git clone -q --no-hardlinks "$WT" "$S/clone" || { echo "CLONE_FAIL"; exit 3; }
"$WT/.pixi/envs/default/bin/python" -m venv --system-site-packages "$S/venv" || { echo "VENV_FAIL"; exit 3; }
PY="$S/venv/bin/python"
export XLA_FFI_INCLUDE_DIR="$("$PY" -c 'from jax import ffi; print(ffi.include_dir())')"
export PATH="$WT/.pixi/envs/default/bin:$PATH"   # cmake, compilers' wrappers, mpfr from the pixi env
export CMAKE_PREFIX_PATH="$WT/.pixi/envs/default"
(cd "$S/clone" && "$PY" -m pip install -q --no-build-isolation --no-deps -e .) > "$S/pip.log" 2>&1 \
  || { echo "EDITABLE_INSTALL_FAIL (see $S/pip.log)"; tail -20 "$S/pip.log"; exit 4; }
echo "EDITABLE_INSTALL_OK"
"$PY" "$HERE/probe_editable.py" "$S/clone"
