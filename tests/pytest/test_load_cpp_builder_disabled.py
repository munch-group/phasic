"""load_cpp_builder is disabled until refactor phase 12 (phase 0d, decision D19).

Sub-plan: plans-and-findings/core-ssot-p0d-load-cpp-builder-plan.md, section 4.3.
Both entry points, phasic.load_cpp_builder (Python) and
phasic.phasic_pybind.load_cpp_builder (pybind), must raise NotImplementedError
with one message before anything is read, written, compiled or loaded. The old
route loaded /tmp/ptd_builder_<hash>.so, keyed on the source text only, without
compiling when that file existed (OI-089).

Every case except test_pybind_non_string fails on the build before 0d. The
model-file tests (cases 2 and 6) put a per-run uuid4 in the model text, so the
library name the old code would use cannot be planted ahead of the run; they
are the only tests with "model_file" in their names, so
`-k "not model_file"` runs the rest on an old build without compiling anything.
The message constant is read inside the tests (the old build lacks it, and
the file must still collect there).
"""
import sys
import uuid

import pytest

import phasic
from phasic import phasic_pybind


def _message():
    return phasic._LOAD_CPP_BUILDER_DISABLED


def _model_text():
    # A model the old code would accept (it implements build_model), made unique
    # per run so its std::hash, and the old library name, is unpredictable.
    return (
        f"// phasic test nonce {uuid.uuid4().hex}\n"
        "#include \"phasiccpp.h\"\n"
        "phasic::Graph build_model(const double* theta, int n_params) {\n"
        "    phasic::Graph g(1);\n"
        "    auto v = g.find_or_create_vertex_p({1});\n"
        "    g.starting_vertex_p()->add_edge(*v, 1.0);\n"
        "    v->add_edge(*g.find_or_create_vertex_p({0}), theta[0]);\n"
        "    return g;\n"
        "}\n"
    )


def _assert_disabled(excinfo):
    assert str(excinfo.value) == _message()


# --- Python entry point --------------------------------------------------------

def test_python_missing_path(tmp_path):
    # case 1; old: FileNotFoundError
    with pytest.raises(NotImplementedError) as excinfo:
        phasic.load_cpp_builder(tmp_path / "does_not_exist.cpp")
    _assert_disabled(excinfo)


def test_python_model_file(tmp_path):
    # case 2; old: a compile attempt, then RuntimeError
    f = tmp_path / "model.cpp"
    f.write_text(_model_text())
    with pytest.raises(NotImplementedError) as excinfo:
        phasic.load_cpp_builder(f)
    _assert_disabled(excinfo)


def test_python_non_string():
    # case 3; old: TypeError from pathlib
    with pytest.raises(NotImplementedError) as excinfo:
        phasic.load_cpp_builder(42)
    _assert_disabled(excinfo)


# --- pybind entry point --------------------------------------------------------

@pytest.mark.parametrize("kind", ["str", "bytes", "bytearray"])
def test_pybind_missing_path(tmp_path, kind):
    # case 4 (str, and bytes / bytearray, which pybind's string caster accepts);
    # old: RuntimeError("Cannot open file: ...")
    p = str(tmp_path / "does_not_exist.cpp")
    arg = {"str": p, "bytes": p.encode(), "bytearray": bytearray(p.encode())}[kind]
    with pytest.raises(NotImplementedError) as excinfo:
        phasic_pybind.load_cpp_builder(arg)
    _assert_disabled(excinfo)


def test_pybind_directory(tmp_path):
    # case 5; old: the directory opens, the read is empty:
    # RuntimeError("C++ file must implement ...")
    with pytest.raises(NotImplementedError) as excinfo:
        phasic_pybind.load_cpp_builder(str(tmp_path))
    _assert_disabled(excinfo)


def test_pybind_model_file(tmp_path):
    # case 6; old: a compile attempt
    f = tmp_path / "model.cpp"
    f.write_text(_model_text())
    with pytest.raises(NotImplementedError) as excinfo:
        phasic_pybind.load_cpp_builder(str(f))
    _assert_disabled(excinfo)


def test_pybind_non_string():
    # case 7: pybind's argument conversion refuses an int before the binding
    # runs (unchanged by 0d; pinned so a binding change is noticed)
    with pytest.raises(TypeError):
        phasic_pybind.load_cpp_builder(42)


def test_messages_equal(tmp_path):
    # case 8: the pybind text (kLoadCppBuilderDisabled) equals the Python constant
    with pytest.raises(NotImplementedError) as excinfo:
        phasic_pybind.load_cpp_builder(str(tmp_path / "does_not_exist.cpp"))
    assert str(excinfo.value) == _message()


# --- docstrings ----------------------------------------------------------------

@pytest.mark.skipif(sys.flags.optimize >= 2, reason="docstrings stripped (-OO)")
def test_docstrings():
    # case 9
    for f in (phasic.load_cpp_builder, phasic_pybind.load_cpp_builder):
        doc = f.__doc__ or ""
        assert "disabled until refactor phase 12" in doc, f
        assert "Graph.pmf_from_cpp" in doc, f
    doc = phasic.Graph.pmf_from_cpp.__doc__ or ""
    assert "use load_cpp_builder() instead" not in doc
    assert "disabled" in doc
