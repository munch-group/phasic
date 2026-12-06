"""Refactor phase 0c (OI-118, decision D-2): assignment of phasic::Vertex,
Edge and ParameterizedEdge handles rebinds the handle and never assigns a
Graph (pointer members). The seven cases of scripts/asan/cpp_api_cases.cpp
run through a cppimport module built against the installed headers, each
in its own process (a failing case on an unfixed tree is a use-after-free).
"""
import os
import subprocess
import sys

import pytest

import phasic  # noqa: F401

cppimport = pytest.importorskip("cppimport")

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = os.path.join(HERE, "_cpp_api_cases_fixture.cpp")
CASES = ["prev_assign", "cross_vertex", "cross_edge", "cross_pedge",
         "edge_update", "vec_erase", "vec_sort"]

_RUN = """
import ctypes, glob, os, sys
import phasic
if hasattr(os, "RTLD_GLOBAL"):  # ptd_err (TLS) must bind from phasic_pybind
    pb = glob.glob(os.path.join(os.path.dirname(phasic.__file__), "phasic_pybind*.so"))
    ctypes.CDLL(pb[0], mode=os.RTLD_NOW | os.RTLD_GLOBAL)
import cppimport
mod = cppimport.imp_from_filepath(sys.argv[1], "_cpp_api_cases_fixture")
sys.stdout.flush()
os._exit(mod.run(sys.argv[2]))
"""


@pytest.fixture(scope="module")
def built():
    """Build once (in a child, so the test process never loads the module)."""
    r = subprocess.run([sys.executable, "-c", _RUN, FIXTURE, "prev_assign"],
                       capture_output=True, text=True, timeout=900)
    assert r.returncode == 0 and "CASE_OK prev_assign" in r.stdout, (
        f"build or first case failed: rc={r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}")
    return True


@pytest.mark.parametrize("case", CASES)
def test_cpp_api_assignment_case(built, case):
    r = subprocess.run([sys.executable, "-c", _RUN, FIXTURE, case],
                       capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and f"CASE_OK {case}" in r.stdout, (
        f"rc={r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
