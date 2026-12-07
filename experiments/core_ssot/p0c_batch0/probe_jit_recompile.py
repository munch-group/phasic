"""Phase 0c Batch 0.4 (iv): moments_from_graph and pmf_from_cpp recompile
after a changed copy of the JIT tree, in one process. Copies the installed
phasic/include/jit to a temp directory, points PHASIC_SOURCE_DIR at it, and
evaluates the golden cells `cpp` (pmf_from_cpp) and `mfg`
(moments_from_graph) three times: (1) first build, (2) unchanged tree, fresh
models (the libraries must be REUSED: no new .so), (3) after appending a
comment to the copy's src/c/phasic.c (a NEW library per caller, values
bitwise equal). usage: probe_jit_recompile.py WORKTREE"""
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.join(sys.argv[1], "tests", "pytest"))
import numpy as np  # noqa: E402
import phasic  # noqa: E402
from phasic import phasic_pybind as ext  # noqa: E402

src = os.path.join(os.path.dirname(ext.__file__), "include", "jit")
tree = os.path.join(tempfile.mkdtemp(prefix="p0c_jit_"), "jit")
shutil.copytree(src, tree)
os.environ["PHASIC_SOURCE_DIR"] = tree
import _fd_golden_cells as C  # noqa: E402

art = phasic._secure_artifact_dir()
TH = np.asarray([1.0, 0.5])


def libs():
    return {f for f in os.listdir(art) if f.endswith(".so")}


MODEL = os.path.join(tempfile.mkdtemp(prefix="p0c_model_"), "fd_golden_model.cpp")
with open(MODEL, "w") as fh:
    fh.write(C.CPP_SRC)


def evaluate():
    # pmf_from_cpp from ONE fixed model path: the key includes the user
    # file's path (its relative #includes resolve from there), and
    # C.build("cpp") writes a fresh temp path per call.
    import jax.numpy as jnp
    m = phasic.Graph.pmf_from_cpp(MODEL)
    out = {"cpp": np.asarray(m(TH, jnp.asarray(C.TIMES))).tobytes()}
    out["mfg"] = np.asarray(C.build("mfg")(TH)).tobytes()
    return out


s0 = libs()
v1 = evaluate(); s1 = libs()
print("step1 new libs:", sorted(s1 - s0), flush=True)
v2 = evaluate(); s2 = libs()
print("step2 (unchanged) new libs:", sorted(s2 - s1), "values equal:", v1 == v2, flush=True)
with open(os.path.join(tree, "src", "c", "phasic.c"), "ab") as fh:
    fh.write(b"\n/* p0c 0.4 (iv) probe: comment-only change */\n")
v3 = evaluate(); s3 = libs()
new3 = sorted(s3 - s2)
print("step3 (changed copy) new libs:", new3, "values bitwise equal:", v1 == v3, flush=True)
ok = (len(s1 - s0) == 2 and not (s2 - s1) and v1 == v2
      and any(n.startswith("user_model_") for n in new3)
      and any(n.startswith("moments_") for n in new3) and v1 == v3)
print("RECOMPILE_OK" if ok else "RECOMPILE_UNEXPECTED")
