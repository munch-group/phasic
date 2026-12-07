"""Phase 0c Batch 0.5 (G5): import cpp_state_spaces (a read-only copy in
SCRATCH, copied only if absent so its build persists between runs) and the
two cppimport test fixtures (in place in tests/pytest), and report per module
whether cppimport REBUILT it (the .so changed) or REUSED it.
usage: probe_g5_rebuild.py WORKTREE SCRATCH_DIR"""
import glob
import os
import shutil
import sys

wt, scratch = sys.argv[1], sys.argv[2]
os.makedirs(scratch, exist_ok=True)
docs_copy = os.path.join(scratch, "cpp_state_spaces.cpp")
if not os.path.exists(docs_copy):
    shutil.copy(os.path.join(wt, "docs", "pages", "tutorial", "cpp_state_spaces.cpp"), scratch)

import phasic  # noqa: E402
import cppimport  # noqa: E402

fp = open(os.path.join(os.path.dirname(phasic.__file__), "include", "cpp", "phasiccpp.cpp"),
          "rb").read().rstrip(b"\n").rsplit(b"\n", 1)[-1].decode()
print("installed", fp)

MODS = [(scratch, "cpp_state_spaces"),
        (os.path.join(wt, "tests", "pytest"), "_cpp_add_epoch_fixture"),
        (os.path.join(wt, "tests", "pytest"), "_cpp_from_callback_fixture")]


def so_state(d, name):
    fs = glob.glob(os.path.join(d, name + ".*.so"))
    return {f: (os.stat(f).st_mtime_ns, os.stat(f).st_ino) for f in fs}


for d, name in MODS:
    sys.path.insert(0, d)
    before = so_state(d, name)
    cppimport.imp(name)
    after = so_state(d, name)
    print(f"{name}: {'REUSED' if before and before == after else 'REBUILT'}", flush=True)
    sys.path.remove(d)
