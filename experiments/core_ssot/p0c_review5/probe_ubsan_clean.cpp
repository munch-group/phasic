// p0c review 5: does an ASan+UBSan build of the C++ API (plan 0.2,
// scripts/asan/build_cpp_api_asan.sh "ASan + UBSan") report anything on
// ordinary operations that involve NO assignment (so the tip's "every case
// passes ASan-clean" is achievable), and what does the base do per case?
// Case selected by argv[1]: clean | prev | edge_upd
#include "phasiccpp.h"
#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char **argv) {
    const char *c = argc > 1 ? argv[1] : "clean";
    phasic::Graph g(1);
    auto s = g.starting_vertex();
    auto a = g.find_or_create_vertex({1});
    auto b = g.find_or_create_vertex({2});
    auto t = g.find_or_create_vertex({3});
    s.add_edge(a, 1.0);
    a.add_edge(b, 2.0);
    b.add_edge(t, 3.0);
    b.add_edge(a, 0.5);
    std::printf("reached %s\n", c);
    if (!std::strcmp(c, "clean")) {
        std::vector<double> m = g.moments(3);
        std::printf("moments %g %g %g\n", m[0], m[1], m[2]);
        std::printf("pdf(1)=%g cdf(1)=%g\n", g.pdf(1.0), g.cdf(1.0));
        std::vector<double> r = {0.0, 1.0, 2.0, 0.0};
        auto g2 = g.reward_transform(r);
        std::printf("rt V=%zu\n", g2.vertices_length());
        auto e = a.edges();
        std::printf("edges of a: %zu\n", e.size());
    } else if (!std::strcmp(c, "prev")) {
        auto prev = a;
        prev = b;
        std::printf("V=%zu\n", g.vertices_length());
    } else if (!std::strcmp(c, "edge_upd")) {
        auto ea = a.edges();
        auto eb = b.edges();
        auto e1 = ea[0];
        e1 = eb[0];
        e1.update_weight(7.0);
        std::printf("eb[0] weight after: %g (expect 7)\n", b.edges()[0].weight());
        if (b.edges()[0].weight() != 7.0) { std::printf("ASSERT FAIL\n"); return 3; }
    }
    std::printf("done %s\n", c);
    return 0;
}
