// Phase 0c Batch 0.3 (ii): the direct discrete reward transform through the
// C++ API (phasic::Graph::dph_reward_transform), on the native DPH of
// probe_dedicated_cells.py (s -> a -> b -> c, b -> a; b's row sums to 0.7, or
// 1.5 when invalid). argv[1] selects the cell: valid, invalid_row, negative.
// Prints "CELL cpp_<name> ok <vertices>" or "CELL cpp_<name> RAISE <what>".
#include "phasiccpp.h"
#include <cstdio>
#include <cstring>
#include <exception>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    const char *cell = argv[1];
    bool invalid = !std::strcmp(cell, "invalid_row");
    int reward_b = !std::strcmp(cell, "negative") ? -1 : 0;
    phasic::Graph g(1);
    auto s = g.starting_vertex();
    auto a = g.find_or_create_vertex({1});
    auto b = g.find_or_create_vertex({2});
    auto c = g.find_or_create_vertex({3});
    s.add_edge(a, 1.0);
    a.add_edge(b, 0.5);
    b.add_edge(c, invalid ? 0.9 : 0.4);
    b.add_edge(a, invalid ? 0.6 : 0.3);
    std::vector<int> r(g.vertices_length(), 0);
    r[a.c_vertex()->index] = 1;
    r[b.c_vertex()->index] = reward_b;
    try {
        phasic::Graph t = g.dph_reward_transform(r);
        std::printf("CELL cpp_%s ok vertices=%zu\n", cell, (size_t)t.vertices_length());
    } catch (const std::exception &e) {
        std::printf("CELL cpp_%s RAISE %.200s\n", cell, e.what());
    }
    return 0;
}
