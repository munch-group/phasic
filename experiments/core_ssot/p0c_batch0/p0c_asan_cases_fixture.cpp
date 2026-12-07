// cppimport
//
// Phase 0c Batch 0.2 (OI-118, D-2): the seven C++ API assignment cases of
// scripts/asan/cpp_api_cases.cpp compiled through cppimport against the
// INSTALLED phasic headers and phasiccpp.cpp (the linkage recipe of
// tests/pytest/_cpp_from_callback_fixture.cpp). run_cppimport_cases.py copies
// this file and cpp_api_cases.cpp into a scratch directory and runs each case
// in its own process via run(name).
#include <pybind11/pybind11.h>

#define main p0c_cpp_api_cases_main
#include "cpp_api_cases.cpp"
#undef main

static int run_case(const char *name) {
    char prog[] = "cases";
    char *argv[] = {prog, const_cast<char *>(name), nullptr};
    return p0c_cpp_api_cases_main(2, argv);
}

PYBIND11_MODULE(p0c_asan_cases_fixture, m) {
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
cfg["dependencies"] = ["cpp_api_cases.cpp"]
cfg["extra_compile_args"] += ["-std=c++17"]
if sys.platform == "darwin":
    cfg["extra_link_args"] += ["-Wl,-undefined,dynamic_lookup", "-Wl,-w"]
setup_pybind11(cfg)
%>
*/
