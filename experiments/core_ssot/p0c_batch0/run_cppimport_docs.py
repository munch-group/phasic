"""Phase 0c Batch 0.2/0.5: rebuild the two docs cppimport modules
(docs/pages/tutorial/cpp_state_spaces.cpp, cpp_callback_construction.cpp)
against the INSTALLED phasic headers/phasiccpp.cpp, from read-only copies in
a scratch directory (any *.so / .rendered.* stale artifacts are not copied),
and call each module's model once. The docs tree itself is never touched.
usage: run_cppimport_docs.py WORKTREE SCRATCH_DIR"""
import importlib
import os
import shutil
import sys

wt, scratch = sys.argv[1], sys.argv[2]
os.makedirs(scratch, exist_ok=True)
for f in os.listdir(scratch):
    p = os.path.join(scratch, f)
    if os.path.isfile(p):
        os.remove(p)
for name in ("cpp_state_spaces", "cpp_callback_construction"):
    shutil.copy(os.path.join(wt, "docs", "pages", "tutorial", name + ".cpp"), scratch)

import phasic  # noqa: E402,F401  (loads phasic_pybind first; ptd_* resolve from it)
import cppimport  # noqa: E402

sys.path.insert(0, scratch)
ok = True
for name in ("cpp_state_spaces", "cpp_callback_construction"):
    try:
        mod = cppimport.imp(name)
        g = mod.coalescent(4)
        n = g.vertices_length() if hasattr(g, "vertices_length") else None
        print(f"{name}: BUILT_AND_RAN coalescent(4) -> {type(g).__name__} vertices={n}")
        if hasattr(mod, "expectation"):
            try:
                print(f"{name}: expectation -> {mod.expectation(g) if callable(mod.expectation) else '?'}")
            except TypeError as e:
                print(f"{name}: expectation signature differs ({e}); build/coalescent call suffices")
    except Exception as e:  # noqa: BLE001
        ok = False
        print(f"{name}: FAIL {type(e).__name__}: {str(e)[:2000]}")
print("ALL_OK" if ok else "SOME_FAILED")
