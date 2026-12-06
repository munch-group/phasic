// Phase 0c Batch 0.7 (OI-088, D-1): phasic::Graph::moments(25) through the
// C++ API on Exp(1) and Erlang(3, rate 1); prints %.17g per k.
#include "phasiccpp.h"
#include <cstdio>

int main() {
    {
        phasic::Graph g(1);
        auto a = g.find_or_create_vertex({1});
        auto b = g.find_or_create_vertex({2});
        auto s = g.starting_vertex();
        s.add_edge(a, 1.0);
        a.add_edge(b, 1.0);
        std::vector<double> m = g.moments(25);
        for (size_t k = 0; k < m.size(); ++k) std::printf("exp1 %zu %.17g\n", k + 1, m[k]);
    }
    {
        phasic::Graph g(1);
        auto v1 = g.find_or_create_vertex({1});
        auto v2 = g.find_or_create_vertex({2});
        auto v3 = g.find_or_create_vertex({3});
        auto t = g.find_or_create_vertex({4});
        auto s = g.starting_vertex();
        s.add_edge(v1, 1.0);
        v1.add_edge(v2, 1.0);
        v2.add_edge(v3, 1.0);
        v3.add_edge(t, 1.0);
        std::vector<double> m = g.moments(25);
        for (size_t k = 0; k < m.size(); ++k) std::printf("erlang3 %zu %.17g\n", k + 1, m[k]);
    }
    return 0;
}
