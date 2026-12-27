"""The installed file tree (refactor phase 1, D-1 (a)+(c); plan
plans-and-findings/core-ssot-p1-inventory-gates-plan.md §4.2).

The standalone libraries libphasic/libphasiccpp and their two headers are
installed only with -DPHASIC_INSTALL_C_LIBS=ON. A normal install
(`pixi run install-dev`, a wheel) holds no top-level lib/liblibphasic* or
include/phasic*.h, while the source copies the package does use stay
complete: phasic/include/{c,cpp} (cppimport modules, D20) and
phasic/include/jit (the JIT source set).

Reads the CMakeLists.txt of the checkout the tests run from, so it is
meaningful only when the installed package was built from that checkout
(as in the suite gate).
"""
import importlib.metadata
import pathlib
import re

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
CMAKE = ROOT / "CMakeLists.txt"


def _installed_files():
    files = importlib.metadata.files("phasic")
    assert files, "importlib.metadata.files('phasic') is empty: no RECORD"
    return [str(f).replace("\\", "/") for f in files]


def _cmake_include_installs():
    """{destination: [file basenames]} for every install(FILES ... DESTINATION
    phasic/include/...) call in CMakeLists.txt; the generated phasiccpp.cpp
    (${_phasic_fp_out}) counts as phasiccpp.cpp."""
    text = CMAKE.read_text()
    out = {}
    for m in re.finditer(r"install\(FILES\s+([^()]*?)\s+DESTINATION\s+(phasic/include/[^\s()]+)\s*\)", text, re.S):
        names = []
        for tok in m.group(1).split():
            if tok == "${_phasic_fp_out}":
                names.append("phasiccpp.cpp")
            else:
                assert "$" not in tok, f"unexpected variable in an include install: {tok}"
                names.append(tok.rsplit("/", 1)[-1])
        out.setdefault(m.group(2), []).extend(names)
    return out


def test_no_orphan_c_libraries_or_headers():
    orphans = [f for f in _installed_files()
               if re.fullmatch(r"lib(64)?/liblibphasic\S*", f)
               or re.fullmatch(r"include/phasic\S*\.h", f)]
    assert orphans == [], f"installed without PHASIC_INSTALL_C_LIBS: {orphans}"


def test_nothing_installed_outside_the_package():
    outside = [f for f in _installed_files()
               if not f.startswith(("phasic/", "phasic-"))]
    assert outside == [], outside


def test_cmake_lists_the_three_include_trees():
    dests = _cmake_include_installs()
    for sub in ("c", "cpp", "jit"):
        assert any(d == f"phasic/include/{sub}" or d.startswith(f"phasic/include/{sub}/") for d in dests), \
            (sub, sorted(dests))


@pytest.mark.parametrize("sub", ["c", "cpp", "jit"])
def test_include_tree_complete(sub):
    files = set(_installed_files())
    expected = sorted(f"{d}/{n}" for d, names in _cmake_include_installs().items()
                      if d == f"phasic/include/{sub}" or d.startswith(f"phasic/include/{sub}/")
                      for n in names)
    assert expected
    missing = [f for f in expected if f not in files]
    assert missing == [], f"not in the installed RECORD: {missing}"
    import phasic
    site = pathlib.Path(phasic.__file__).resolve().parents[1]
    absent = [f for f in expected if not (site / f).is_file()]
    assert absent == [], f"recorded but not on disk: {absent}"


def test_jit_tree_equals_the_jit_source_set():
    import phasic
    root = phasic._jit_source_root()
    have = sorted(str(p.relative_to(root)).replace("\\", "/")
                  for p in root.rglob("*") if p.is_file())
    assert have == sorted(phasic._JIT_SOURCE_FILES)
