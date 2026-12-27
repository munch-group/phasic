// cppimport
//
// Refactor phase 1, §4.6 (phase 4 golden fixture): the phasic::Graph moment,
// variance and covariance read-outs (phasiccpp.h), called on a graph built in
// Python, so _golden_p4.py records the C++ route next to pybind, FFI and the
// generated C++. Linkage recipe of _cpp_from_callback_fixture.cpp.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <phasiccpp.h>

#include <vector>

namespace py = pybind11;

PYBIND11_MODULE(_cpp_p4_fixture, m) {
    m.def("moments", [](phasic::Graph &g, int power, std::vector<double> rewards) {
        return g.moments(power, rewards);
    });
    m.def("expectation", [](phasic::Graph &g, std::vector<double> rewards) {
        return g.expectation(rewards);
    });
    m.def("variance", [](phasic::Graph &g, std::vector<double> rewards) {
        return g.variance(rewards);
    });
    m.def("covariance", [](phasic::Graph &g, std::vector<double> r1, std::vector<double> r2) {
        return g.covariance(r1, r2);
    });
    m.def("expectation_discrete", [](phasic::Graph &g, std::vector<double> rewards) {
        return g.expectation_discrete(rewards);
    });
    m.def("variance_discrete", [](phasic::Graph &g, std::vector<double> rewards) {
        return g.variance_discrete(rewards);
    });
    m.def("covariance_discrete", [](phasic::Graph &g, std::vector<double> r1,
                                    std::vector<double> r2) {
        return g.covariance_discrete(r1, r2);
    });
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
cfg["extra_compile_args"] += ["-std=c++17", "-ffp-contract=off"]
if sys.platform == "darwin":
    cfg["extra_link_args"] += [
        "-Wl,-undefined,dynamic_lookup",
        "-Wl,-w",
    ]
elif sys.platform == "win32":
    raise RuntimeError("Windows cppimport linkage is not supported for this fixture.")
setup_pybind11(cfg)
%>
*/
