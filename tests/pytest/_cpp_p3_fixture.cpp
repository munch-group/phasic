// cppimport
//
// Refactor phase 1, §4.6 (phase 3 golden fixture): phasic::Graph::from_callback
// and extend, with fixed C++ transition callbacks and the IPV supplied from
// Python (so from_callback's IPV validations are reachable), returned to
// Python as phasic Graphs for serialization. Linkage recipe of
// _cpp_from_callback_fixture.cpp.
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <phasiccpp.h>

#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;
using Ipv = std::vector<std::pair<std::vector<int>, double>>;

// Kingman coalescent on lineage-count vectors (state[i] = lineages subtending
// i+1 samples). coeff > 0: parameterized with that coefficient on every edge.
static phasic::TransitionCallback coalescent_cb(int n, double coeff, int cap) {
    return [n, coeff, cap](const std::vector<int> &state) {
        std::vector<phasic::Transition> out;
        int lineages = 0;
        for (int v : state) lineages += v;
        if (cap > 0 && lineages < cap) return out;   // truncated: extend() continues
        for (int i = 0; i < n; ++i) {
            for (int j = i; j < n && i + j + 1 < n; ++j) {
                bool same = (i == j);
                std::vector<int> s = state;
                if (same && s[i] < 2) continue;
                if (!same && (s[i] < 1 || s[j] < 1)) continue;
                s[i]--; s[j]--; s[i + j + 1]++;
                double w = same ? (s[i] + 1) * (s[i] + 2) / 2.0 : (s[i] + 1) * (s[j] + 1);
                if (coeff > 0) out.emplace_back(s, 0.0, std::vector<double>{coeff * w});
                else out.emplace_back(s, w);
            }
        }
        return out;
    };
}

PYBIND11_MODULE(_cpp_p3_fixture, m) {
    // kind: "const" | "param" | "raise" | "mixed"
    m.def("from_callback", [](int n, Ipv ipv, std::string kind, size_t param_length, int cap) {
        phasic::TransitionCallback cb;
        if (kind == "const") cb = coalescent_cb(n, 0.0, cap);
        else if (kind == "param") cb = coalescent_cb(n, 1.0, cap);
        else if (kind == "raise")
            cb = [](const std::vector<int> &) -> std::vector<phasic::Transition> {
                throw std::runtime_error("p3 fixture: callback raised");
            };
        else if (kind == "mixed")
            cb = [n](const std::vector<int> &state) {
                std::vector<phasic::Transition> out;
                if (state[0] >= 2) {
                    std::vector<int> s = state; s[0]--; s[1]++;
                    out.emplace_back(s, 1.0);
                    std::vector<int> t = state; t[0] -= 2; t[1] += 2;
                    out.emplace_back(t, 0.0, std::vector<double>{1.0});
                }
                return out;
            };
        else throw std::invalid_argument("p3 fixture: unknown kind");
        return phasic::Graph::from_callback(n, ipv, cb, param_length);
    });
    // C++-only API, for the phase-3 exception census (_golden_p3_exceptions.py)
    m.def("profile", [](phasic::Graph &g, std::vector<double> theta) { (void) g.profile(theta); });
    m.def("weight_formula", [](phasic::Graph &g, std::string f) { g.weight_formula(f); });
    m.def("reward_visit_probability", [](phasic::Graph &g, std::vector<double> r,
                                         std::vector<double> theta) {
        return g.reward_visit_probability(r, theta);
    });
    m.def("add_epoch_no_callback", [](phasic::Graph &g, double t) { (void) g.add_epoch(t); });
    m.def("add_epoch_empty_callback", [](phasic::Graph &g, double t) {
        (void) g.add_epoch(t, [](const std::vector<int> &) { return std::vector<phasic::Transition>(); });
    });
    m.def("coefficient_at", [](phasic::Graph &g, size_t vi, size_t ei, size_t k) {
        return g.vertex_at(vi).edges()[ei].coefficient_at(k);
    });
    m.def("find_vertex_p", [](phasic::Graph &g, std::vector<int> state) {
        return g.find_vertex_p(state) != nullptr;
    });
    m.def("extend_stored", [](phasic::Graph &g, size_t vertex_index) { g.extend(vertex_index); });
    m.def("extend_with", [](phasic::Graph &g, int n, std::string kind, size_t vertex_index) {
        g.extend(coalescent_cb(n, kind == "param" ? 1.0 : 0.0, 0), vertex_index);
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
