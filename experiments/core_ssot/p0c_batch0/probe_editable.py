"""Phase 0c Batch 0.4 (v): under an editable install, where do phasic's
Python files, the extension and the JIT source root resolve, and does a JIT
caller compile? usage: probe_editable.py CLONE_DIR"""
import os
import sys

clone = os.path.realpath(sys.argv[1])
import numpy as np  # noqa: E402
import phasic  # noqa: E402
from phasic import phasic_pybind as ext  # noqa: E402

root = phasic._jit_source_root()
print("phasic.__file__     :", phasic.__file__)
print("phasic_pybind file  :", ext.__file__)
print("JIT source root     :", root)
print("python from clone   :", os.path.realpath(phasic.__file__).startswith(clone + os.sep))
print("root exists, 15 files:", root.is_dir(),
      sum(1 for _ in root.rglob("*") if _.is_file()) if root.is_dir() else 0)
sys.path.insert(0, os.path.join(clone, "tests", "pytest"))
import _fd_golden_cells as C  # noqa: E402
out = np.asarray(C.build("mfg")(np.asarray([1.0, 0.5])))
print("moments_from_graph JIT ok:", out.ravel().tolist())
print("EDITABLE_OK")
