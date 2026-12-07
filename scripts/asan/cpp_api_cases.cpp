// Phase 0c (OI-118, decision D-2): the phasic::Vertex / Edge /
// ParameterizedEdge assignment cases, one per process (argv[1] selects the
// case; ASan aborts at its first report). Built and run by
// build_cpp_api_asan.sh with ASan + UBSan.
//
// Each case prints "CASE_OK <name>" and exits 0 when its assertion holds.
// A failure is an ASan/UBSan report, "ASSERT FAIL ..." with exit 3, or any
// other abnormal exit. On the base (d13ec650) every case is expected to fail;
// on a tree with the D-2 (a) fix (pointer members) every case must pass.
#include "phasiccpp.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(cond, ...) do { if (!(cond)) { std::printf("ASSERT FAIL: " __VA_ARGS__); \
    std::printf("\n"); std::fflush(stdout); return 3; } } while (0)

static size_t idx(phasic::Vertex &v) { return v.c_vertex()->index; }

// same graph: prev = v, then keep using prev (the OI-118 idiom)
static int prev_assign() {
    phasic::Graph g(1);
    auto s = g.starting_vertex();
    auto prev = g.find_or_create_vertex({1});
    s.add_edge(prev, 1.0);
    for (int k = 2; k <= 5; ++k) {
        auto v = g.find_or_create_vertex({k});
        prev.add_edge(v, 1.0 * k);
        prev = v;
        CHECK(idx(prev) == idx(v), "prev does not refer to v after prev = v");
    }
    CHECK(g.vertices_length() == 6, "vertices_length %zu, expected 6", g.vertices_length());
    std::vector<double> m = g.moments(2);
    CHECK(m.size() == 2 && m[0] > 0, "moments not computable after prev = v");
    return 0;
}

// vertices of two different graphs: the left graph must be unchanged
static int cross_vertex() {
    phasic::Graph g1(1), g2(1);
    auto a = g1.find_or_create_vertex({7});
    auto b = g2.find_or_create_vertex({8});
    g2.find_or_create_vertex({9});
    struct ptd_graph *c1 = g1.c_graph();
    size_t n1 = g1.vertices_length(), n2 = g2.vertices_length();
    a = b;
    CHECK(g1.c_graph() == c1, "g1's C graph was replaced by the assignment");
    CHECK(g1.vertices_length() == n1, "g1 vertices %zu, expected %zu", g1.vertices_length(), n1);
    CHECK(g2.vertices_length() == n2, "g2 vertices %zu, expected %zu", g2.vertices_length(), n2);
    CHECK(a.c_vertex() == b.c_vertex(), "a does not refer to b's vertex");
    CHECK(a.state()[0] == 8, "a.state %d, expected 8", a.state()[0]);
    return 0;
}

// edges of two different graphs: the left edge's graph must be unchanged
static int cross_edge() {
    phasic::Graph g1(1), g2(1);
    auto a1 = g1.find_or_create_vertex({1}), a2 = g1.find_or_create_vertex({2});
    auto b1 = g2.find_or_create_vertex({1}), b2 = g2.find_or_create_vertex({2});
    a1.add_edge(a2, 2.0);
    b1.add_edge(b2, 5.0);
    struct ptd_graph *c1 = g1.c_graph();
    auto e1 = a1.edges()[0];
    auto e2 = b1.edges()[0];
    e1 = e2;
    CHECK(g1.c_graph() == c1, "g1's C graph was replaced by the edge assignment");
    CHECK(g1.vertices_length() == 3, "g1 vertices %zu, expected 3", g1.vertices_length());
    CHECK(e1.weight() == 5.0, "e1.weight %g, expected 5", e1.weight());
    CHECK(e1.c_edge() == e2.c_edge(), "e1 does not refer to e2's C edge");
    CHECK(a1.edges()[0].weight() == 2.0, "g1's edge weight changed to %g", a1.edges()[0].weight());
    return 0;
}

// parameterized edges of two different graphs
static int cross_pedge() {
    phasic::Graph g1(1), g2(1);
    auto a1 = g1.find_or_create_vertex({1}), a2 = g1.find_or_create_vertex({2});
    auto b1 = g2.find_or_create_vertex({1}), b2 = g2.find_or_create_vertex({2});
    a1.add_edge_parameterized(a2, 0.0, {2.0});
    b1.add_edge_parameterized(b2, 0.0, {5.0});
    struct ptd_graph *c1 = g1.c_graph();
    auto e1 = a1.parameterized_edges()[0];
    auto e2 = b1.parameterized_edges()[0];
    e1 = e2;
    CHECK(g1.c_graph() == c1, "g1's C graph was replaced by the parameterized-edge assignment");
    CHECK(g1.vertices_length() == 3, "g1 vertices %zu, expected 3", g1.vertices_length());
    CHECK(e1.edge_state(1).at(0) == 5.0, "e1 coefficient %g, expected 5", e1.edge_state(1).at(0));
    CHECK(a1.parameterized_edges()[0].edge_state(1).at(0) == 2.0, "g1's edge coefficient changed");
    return 0;
}

// same graph: e1 = e2, then e1.update_weight writes e2's edge (not e1's old one)
static int edge_update() {
    phasic::Graph g(1);
    auto a = g.find_or_create_vertex({1}), b = g.find_or_create_vertex({2}),
         t = g.find_or_create_vertex({3});
    a.add_edge(b, 2.0);
    b.add_edge(t, 3.0);
    auto e1 = a.edges()[0];
    auto e2 = b.edges()[0];
    e1 = e2;
    e1.update_weight(7.0);
    CHECK(b.edges()[0].weight() == 7.0, "b's edge weight %g, expected 7", b.edges()[0].weight());
    CHECK(a.edges()[0].weight() == 2.0, "a's edge weight %g, expected 2 (unchanged)", a.edges()[0].weight());
    return 0;
}

// std::vector<Vertex>::erase of a MIDDLE element (moves the tail by assignment)
static int vec_erase() {
    phasic::Graph g(1);
    std::vector<phasic::Vertex> vs;
    for (int k = 1; k <= 6; ++k) vs.push_back(g.find_or_create_vertex({k}));
    for (size_t k = 0; k + 1 < vs.size(); ++k) vs[k].add_edge(vs[k + 1], 1.0 + k);
    vs.erase(vs.begin() + 2);
    CHECK(vs.size() == 5, "size %zu", vs.size());
    int want[5] = {1, 2, 4, 5, 6};
    for (size_t k = 0; k < 5; ++k)
        CHECK(vs[k].state()[0] == want[k], "vs[%zu].state %d, expected %d", k, vs[k].state()[0], want[k]);
    CHECK(g.vertices_length() == 7, "vertices %zu, expected 7", g.vertices_length());
    return 0;
}

// std::sort of an UNSORTED std::vector<Vertex> (swaps by assignment)
static int vec_sort() {
    phasic::Graph g(1);
    std::vector<phasic::Vertex> vs;
    int order[6] = {4, 1, 6, 2, 5, 3};
    for (int k : order) vs.push_back(g.find_or_create_vertex({k}));
    std::sort(vs.begin(), vs.end(),
              [](phasic::Vertex &x, phasic::Vertex &y) { return x.state()[0] < y.state()[0]; });
    for (size_t k = 0; k < vs.size(); ++k)
        CHECK(vs[k].state()[0] == (int) k + 1, "vs[%zu].state %d, expected %zu", k, vs[k].state()[0], k + 1);
    CHECK(g.vertices_length() == 7, "vertices %zu, expected 7", g.vertices_length());
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 2) { std::printf("usage: %s CASE\n", argv[0]); return 2; }
    struct { const char *name; int (*fn)(); } cases[] = {
        {"prev_assign", prev_assign}, {"cross_vertex", cross_vertex}, {"cross_edge", cross_edge},
        {"cross_pedge", cross_pedge}, {"edge_update", edge_update}, {"vec_erase", vec_erase},
        {"vec_sort", vec_sort}};
    for (auto &c : cases) {
        if (!std::strcmp(argv[1], c.name)) {
            int rc = c.fn();
            if (rc == 0) std::printf("CASE_OK %s\n", c.name);
            std::fflush(stdout);
            return rc;
        }
    }
    std::printf("unknown case %s\n", argv[1]);
    return 2;
}
