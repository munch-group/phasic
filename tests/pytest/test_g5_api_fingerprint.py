"""Refactor phase 0c, G5: cppimport modules see header changes.

cppimport's checksum covers a module's listed SOURCES, not the headers they
include. The installed ``phasiccpp.cpp`` (listed as a source by every
phasic cppimport module) therefore ends with one fingerprint line over the
installed headers (cmake/phasic_api_fingerprint.cmake): a header change
changes that file, and the module rebuilds on its next import.

- static check: the installed ``phasiccpp.cpp`` is the source file, a
  newline if it lacked one, then the fingerprint line, whose hash matches
  the installed headers;
- rebuild test (plan section 7, Batch 1, review 6 m3): copy the installed
  tree to tmp_path, regenerate ``phasiccpp.cpp`` there with the build's own
  CMake script (byte-identical to the install), build a minimal cppimport
  module on the copy, edit a header and regenerate: the next import
  rebuilds, the one after reuses.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import phasic

REPO = Path(__file__).resolve().parents[2]
INSTALLED = Path(phasic.__file__).resolve().parent / "include"

# (repository path the fingerprint names, installed path) in hashing order;
# keep equal to _phasic_fp_files in CMakeLists.txt
HASHED = [
    ("api/c/phasic.h", "c/phasic.h"),
    ("api/c/phasic_hash.h", "c/phasic_hash.h"),
    ("src/c/phasic_log.h", "c/phasic_log.h"),
    ("api/cpp/phasiccpp.h", "cpp/phasiccpp.h"),
    ("api/cpp/scc_graph.h", "cpp/scc_graph.h"),
    ("api/cpp/user_model.h", "cpp/user_model.h"),
    ("api/cpp/scc_graph.cpp", "cpp/scc_graph.cpp"),
]
FP_RE = re.compile(rb"// phasic-api-fingerprint: sha256=([0-9a-f]{64}) validators=([01])\n\Z")


def _split_installed():
    data = (INSTALLED / "cpp" / "phasiccpp.cpp").read_bytes()
    body, sep, last = data.rstrip(b"\n").rpartition(b"\n")
    m = FP_RE.search(data)
    assert m, f"installed phasiccpp.cpp does not end with a fingerprint line: {last[-120:]!r}"
    return data, body + sep, m.group(1).decode(), m.group(2).decode()


def _fingerprint(root, mapping):
    acc = "".join(f"{rel} {hashlib.sha256((root / path).read_bytes()).hexdigest()}\n"
                  for rel, path in mapping)
    return hashlib.sha256(acc.encode()).hexdigest()


def test_installed_phasiccpp_is_source_plus_fingerprint():
    data, body, fp, _validators = _split_installed()
    src = (REPO / "src" / "cpp" / "phasiccpp.cpp").read_bytes()
    expected_body = src if src.endswith(b"\n") else src + b"\n"
    assert body == expected_body, "installed phasiccpp.cpp differs from the source"
    assert fp == _fingerprint(INSTALLED, HASHED), "fingerprint does not match the installed headers"
    # and the installed headers are the repository's files
    for rel, inst in HASHED:
        assert (INSTALLED / inst).read_bytes() == (REPO / rel).read_bytes(), rel


_MODULE = textwrap.dedent("""\
    // cppimport
    #include <pybind11/pybind11.h>
    #include "phasiccpp.h"

    PYBIND11_MODULE(g5mod, m) {
        m.def("nv", []() { phasic::Graph g(1); g.find_or_create_vertex({1}); return g.vertices_length(); });
    }
    /*
    <%
    import sys
    cfg["include_dirs"] += [@INC_C@, @INC_CPP@]
    cfg["sources"] += [@SOURCE@]
    cfg["extra_compile_args"] += ["-std=c++17", "-ffp-contract=off"]
    if sys.platform == "darwin":
        cfg["extra_link_args"] += ["-Wl,-undefined,dynamic_lookup", "-Wl,-w"]
    setup_pybind11(cfg)
    %>
    */
    """)

_IMPORT = textwrap.dedent("""\
    import ctypes, glob, os, sys
    import phasic
    if hasattr(os, "RTLD_GLOBAL"):  # ptd_err (TLS) must bind from phasic_pybind
        pb = glob.glob(os.path.join(os.path.dirname(phasic.__file__), "phasic_pybind*.so"))
        ctypes.CDLL(pb[0], mode=os.RTLD_NOW | os.RTLD_GLOBAL)
    import cppimport
    mod = cppimport.imp_from_filepath(sys.argv[1], "g5mod")
    print("NV", mod.nv())
    """)


def _so_state(d):
    fs = sorted(d.glob("g5mod.*.so"))
    return {str(f): (f.stat().st_mtime_ns, f.stat().st_ino) for f in fs}


def test_header_change_rebuilds_cppimport_module_once(tmp_path):
    pytest.importorskip("cppimport")
    cmake = shutil.which("cmake")
    if cmake is None:
        pytest.skip("cmake not on PATH (needed to run the build's fingerprint script)")
    installed, _body, _fp, validators = _split_installed()

    # repository layout (what the CMake script hashes) and installed layout
    # (what the module compiles against), both copied from the install
    root, inc = tmp_path / "root", tmp_path / "inc"
    for rel, inst in HASHED:
        for dest in (root / rel, inc / inst):
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(INSTALLED / inst, dest)
    src = root / "src" / "cpp" / "phasiccpp.cpp"
    src.parent.mkdir(parents=True, exist_ok=True)
    src.write_bytes(_body)  # the installed body: source plus its final newline
    out = inc / "cpp" / "phasiccpp.cpp"

    def regenerate():
        r = subprocess.run(
            [cmake, f"-DSRC={src}", f"-DOUT={out}", f"-DROOT={root}",
             "-DHASHED=" + "|".join(rel for rel, _ in HASHED), f"-DVALIDATORS={validators}",
             "-P", str(REPO / "cmake" / "phasic_api_fingerprint.cmake")],
            capture_output=True, text=True, timeout=120)
        assert r.returncode == 0, r.stdout + r.stderr
        return out.read_bytes()

    assert regenerate() == installed, "the CMake script does not reproduce the install"

    mod_dir = tmp_path / "mod"
    mod_dir.mkdir()
    mod_src = mod_dir / "g5mod.cpp"
    mod_src.write_text(_MODULE.replace("@INC_C@", repr(str(inc / "c")))
                       .replace("@INC_CPP@", repr(str(inc / "cpp")))
                       .replace("@SOURCE@", repr(str(out))))

    def import_module():
        r = subprocess.run([sys.executable, "-c", _IMPORT, str(mod_src)],
                           capture_output=True, text=True, timeout=600, cwd=str(mod_dir))
        assert r.returncode == 0 and "NV 2" in r.stdout, r.stdout[-2000:] + r.stderr[-4000:]
        return _so_state(mod_dir)

    first = import_module()
    assert first, "no module built"
    assert import_module() == first, "an unchanged install rebuilt the module"

    # a header-only change: edit the installed-layout header the module
    # compiles against and the repository-layout copy the script hashes
    for p in (root / "api" / "cpp" / "phasiccpp.h", inc / "cpp" / "phasiccpp.h"):
        p.write_bytes(p.read_bytes() + b"\n// G5 test: a header-only change\n")
    # control: without the fingerprint cppimport does not see the header
    # change at all (the G5 defect), so the stale module is reused
    assert import_module() == first, "cppimport saw a header change by itself"

    regenerated = regenerate()
    assert regenerated != installed
    assert regenerated[:len(_body)] == _body  # only the fingerprint line moved

    rebuilt = import_module()
    assert rebuilt != first, "a header change did not rebuild the module"
    assert import_module() == rebuilt, "the module rebuilt twice for one header change"
