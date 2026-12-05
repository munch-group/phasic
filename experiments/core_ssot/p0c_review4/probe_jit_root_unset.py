"""Review 4: where does today's JIT look for sources when PHASIC_SOURCE_DIR is unset
(the state 0.3 (ii) prescribes for the D-6-only prototype run)?"""
import os
os.environ.pop("PHASIC_SOURCE_DIR", None)
import phasic
root = phasic._get_package_dir()
print("phasic.__file__ =", phasic.__file__)
print("_get_package_dir() =", root)
print("src/cpp/phasiccpp.cpp exists:", (root / "src" / "cpp" / "phasiccpp.cpp").exists())
try:
    phasic._compile_wrapper_library("int x;", "review4_probe")
    print("compile: ok")
except Exception as e:
    print("compile:", type(e).__name__, str(e).splitlines()[0])
