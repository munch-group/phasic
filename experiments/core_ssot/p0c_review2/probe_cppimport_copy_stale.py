"""Review 2 probe: a cppimport module copied (with its cached .so) to another
directory, as nbsmoke does (copytree of the notebook's directory), validates its
checksum against the ABSOLUTE dependency paths recorded in the .so trailer at
build time (the main checkout's env), not against the importing env's installed
phasiccpp.cpp. So a G5 fingerprint change in ANOTHER env (a worktree's tip env)
does not trigger a rebuild there. Read-only on the main checkout: the copy goes
to a temp dir that is deleted; nothing is built or loaded."""
import os, shutil, tempfile
import cppimport
from cppimport.importer import setup_module_data, is_build_needed
from cppimport.checksum import _load_checksum_trailer

SRC = "/Users/kmt/phasic/docs/pages/tutorial"
tmp = tempfile.mkdtemp(prefix="p0c_r2_")
try:
    for n in ("cpp_state_spaces.cpp", "cpp_state_spaces.cpython-313-darwin.so"):
        shutil.copy2(os.path.join(SRC, n), tmp)
    md = setup_module_data("cpp_state_spaces", os.path.join(tmp, "cpp_state_spaces.cpp"))
    deps, ck = _load_checksum_trailer(md)
    print("copy ext_path:", md["ext_path"])
    print("trailer deps (checked instead of the importing env):", deps)
    print("is_build_needed for the COPY:", is_build_needed(md))
    print("release_mode:", cppimport.settings["release_mode"],
          "force_rebuild:", cppimport.settings["force_rebuild"])
finally:
    shutil.rmtree(tmp)
