// cppimport
//
// Refactor phase 0c (OI-118, D-2): the seven phasic::Vertex / Edge /
// ParameterizedEdge assignment cases of scripts/asan/cpp_api_cases.cpp,
// compiled through cppimport against the INSTALLED phasic headers and
// phasiccpp.cpp (the linkage recipe of _cpp_from_callback_fixture.cpp).
// test_cpp_api_assignment.py runs each case via run(name). The ASan script
// scripts/asan/build_cpp_api_asan.sh is the authoritative memory check;
// this module shows the cases compile and pass through the cppimport route.
#include <pybind11/pybind11.h>

#define main p0c_cpp_api_cases_main
#include "../../scripts/asan/cpp_api_cases.cpp"
#undef main

static int run_case(const char *name) {
    char prog[] = "cases";
    char *argv[] = {prog, const_cast<char *>(name), nullptr};
    return p0c_cpp_api_cases_main(2, argv);
}

PYBIND11_MODULE(_cpp_api_cases_fixture, m) {
    m.def("run", [](const std::string &name) { return run_case(name.c_str()); });
}

/*
<%
import os, sys, phasic
phasic_dir = os.path.dirname(phasic.__file__)
cfg["include_dirs"] += [
    os.path.join(phasic_dir, "include", "c"),
    os.path.join(phasic_dir, "include", "cpp"),
]
cfg["sources"] += [os.path.join(phasic_dir, "include", "cpp", "phasiccpp.cpp")]
cfg["dependencies"] = ["../../scripts/asan/cpp_api_cases.cpp"]
cfg["extra_compile_args"] += ["-std=c++17", "-ffp-contract=off"]
if sys.platform == "darwin":
    cfg["extra_link_args"] += ["-Wl,-undefined,dynamic_lookup", "-Wl,-w"]
setup_pybind11(cfg)
%>
*/
