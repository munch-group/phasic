#!/usr/bin/env python3
"""Build the extra FMA-check targets (refactor phase 1, §4.1 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

usage: python -I fma_targets.py TREE OUTDIR

Run with the interpreter whose installed phasic is under test. Writes into
OUTDIR (created):
  extension/  copies of the installed phasic_pybind*.so and any lib*.so
              next to it
  jit/        the pmf_from_cpp library of a one-parameter model, copied out
              of the per-process artifact directory BEFORE this process
              exits (that directory is private to the process)
  cppimport/  the compiled test module tests/pytest/_cpp_from_callback_fixture.cpp
              of TREE, built via cppimport in a scratch copy
  rcpp_stub/  one shared library per Rcpp example of TREE (RCPP_EXAMPLES; D-2
              (a)): a stub translation unit made of the example's own lines
              up to and including its #include of phasic.c, with the Rcpp and
              GSL includes dropped and the phasic paths pointed at TREE (no R
              on the runner), compiled as C++ with -O2 -g (R's usual level)
              plus $FMA_STUB_FLAGS. The pragmas of the example come along, so
              on the D15 head the stub must hold no FMA at a phasic source
              line, and on the pre-D15 head it shows what R's build would get.
and prints one line per target. Exit 1 if a target could not be built
(each failure is printed; nothing is skipped silently).
"""
import glob
import os
import shutil
import sys
import tempfile

CPP_MODEL = r'''
#include "phasiccpp.h"
phasic::Graph build_model(const double* theta, int n_params) {
    phasic::Graph g(1);
    auto s = g.starting_vertex();
    auto a = g.find_or_create_vertex({1});
    auto b = g.find_or_create_vertex({2});
    s.add_edge(a, 1.0);
    a.add_edge(b, theta[0] * 0.5 + 1.25);
    return g;
}
'''


def main():
    tree, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    fails = 0
    import phasic
    pkg = os.path.dirname(phasic.__file__)
    d = os.path.join(out, "extension")
    os.makedirs(d, exist_ok=True)
    for f in glob.glob(os.path.join(pkg, "phasic_pybind*.so")) + glob.glob(os.path.join(pkg, "*.dylib")):
        shutil.copy2(f, d)
        print("extension", os.path.basename(f))
    if not os.listdir(d):
        print("FAIL extension: no phasic_pybind*.so under", pkg); fails += 1

    # JIT library
    d = os.path.join(out, "jit")
    os.makedirs(d, exist_ok=True)
    try:
        import numpy as np
        from phasic import Graph
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "fma_target_model.cpp")
            with open(p, "w") as f:
                f.write(CPP_MODEL)
            model = Graph.pmf_from_cpp(p)
            np.asarray(model(np.array([2.0]), np.array([0.5, 1.0])))
        art = phasic._secure_artifact_dir()
        libs = [f for f in glob.glob(os.path.join(art, "**", "*"), recursive=True)
                if f.endswith((".so", ".dylib"))]
        for f in libs:
            shutil.copy2(f, d)
            print("jit", os.path.basename(f))
        if not libs:
            print("FAIL jit: no library in", art); fails += 1
    except Exception as e:  # noqa: BLE001 - reported, counted
        print("FAIL jit:", type(e).__name__, e); fails += 1

    # cppimport module
    d = os.path.join(out, "cppimport")
    os.makedirs(d, exist_ok=True)
    src = os.path.join(tree, "tests", "pytest", "_cpp_from_callback_fixture.cpp")
    try:
        import cppimport
        # as tests/pytest/test_cpp_from_callback.py: promote the extension's
        # symbols (the TLS ptd_err) to the global scope before loading
        if hasattr(os, "RTLD_GLOBAL"):
            import ctypes
            pb = glob.glob(os.path.join(pkg, "phasic_pybind*.so"))
            if pb:
                ctypes.CDLL(pb[0], mode=os.RTLD_NOW | os.RTLD_GLOBAL)
        with tempfile.TemporaryDirectory() as tmp:
            dst = os.path.join(tmp, "_cpp_from_callback_fixture.cpp")
            shutil.copy2(src, dst)
            cppimport.imp_from_filepath(dst, "_cpp_from_callback_fixture")
            built = [f for f in glob.glob(os.path.join(tmp, "*")) if f.endswith((".so", ".dylib"))]
            for f in built:
                shutil.copy2(f, d)
                print("cppimport", os.path.basename(f))
            if not built:
                print("FAIL cppimport: nothing built"); fails += 1
    except Exception as e:  # noqa: BLE001
        print("FAIL cppimport:", type(e).__name__, e); fails += 1

    # Rcpp examples (D-2 (a))
    d = os.path.join(out, "rcpp_stub")
    os.makedirs(d, exist_ok=True)
    for rel in RCPP_EXAMPLES:
        try:
            f = build_rcpp_stub(tree, rel, d)
            print("rcpp_stub", os.path.basename(f))
        except Exception as e:  # noqa: BLE001
            print("FAIL rcpp_stub", rel, type(e).__name__, str(e)[-2000:]); fails += 1
    return 1 if fails else 0


RCPP_EXAMPLES = (
    "docs/pages/popgen/coalescent_with_freqbins.cpp",
    "docs/pages/popgen/coalescent_with_selection.cpp",
    "docs/pages/popgen/laplace_transform.cpp",
)
_PHASIC_C_INCLUDE = '#include "./../../../phasic/src/c/phasic.c"'


def rcpp_stub_source(tree, rel):
    """The stub translation unit for one Rcpp example (see the module doc)."""
    with open(os.path.join(tree, rel), newline="") as fh:
        lines = fh.read().replace("\r\n", "\n").split("\n")
    out = []
    for line in lines:
        t = line.strip()
        if t.startswith("#include") and any(k in t for k in ("Rcpp", "gsl/", "<gsl")):
            continue
        line = line.replace('"./../../../phasic/', '"' + tree + "/")
        line = line.replace("<phasic/include/cpp/phasiccpp.h>", '"' + tree + '/api/cpp/phasiccpp.h"')
        out.append(line)
        if t == _PHASIC_C_INCLUDE:
            return "\n".join(out) + "\n"
    raise ValueError(f"{rel}: no line {_PHASIC_C_INCLUDE}")


def build_rcpp_stub(tree, rel, outdir, cxx=None, flags=None):
    import subprocess
    cxx = cxx or os.environ.get("CXX") or "c++"
    flags = flags if flags is not None else os.environ.get("FMA_STUB_FLAGS", "").split()
    name = os.path.splitext(os.path.basename(rel))[0]
    src = os.path.join(outdir, f"stub_{name}.cpp")
    lib = os.path.join(outdir, f"stub_{name}.so")
    with open(src, "w") as fh:
        fh.write(rcpp_stub_source(tree, rel))
    inc = [f"-I{tree}", f"-I{tree}/api/c", f"-I{tree}/api/cpp", f"-I{tree}/src/c", f"-I{tree}/src/cpp"]
    link = ["-Wl,-undefined,dynamic_lookup"] if sys.platform == "darwin" else []
    cmd = [cxx, "-std=c++17", "-O2", "-g", "-fPIC", "-shared", "-w"] + flags + inc + [src, "-o", lib] + link
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(" ".join(cmd) + "\n" + r.stderr)
    return lib


if __name__ == "__main__":
    sys.exit(main())
