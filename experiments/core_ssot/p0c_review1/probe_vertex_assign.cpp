// p0c review 1: plan D-2 (a) for OI-118 (Vertex::operator= does `graph = o.graph;`).
// phasic::Vertex holds `Graph &graph` (a REFERENCE member, phasiccpp.h:2053), so
// `graph = o.graph` cannot rebind; it copy-assigns the Graph OBJECT the left
// vertex refers to. Case A (same graph): self-assignment, a no-op -> fixed.
// Case B (vertices of two different graphs): the user's g1 is overwritten with
// g2, and g1's original ptd_graph is destroyed if g1 held its only reference.
#include "phasiccpp.h"
#include <cstdio>

int main(int argc, char **argv) {
    {
        phasic::Graph g(1);
        auto s = g.starting_vertex();
        auto prev = g.find_or_create_vertex({1});
        s.add_edge(prev, 1.0);
        auto v = g.find_or_create_vertex({2});
        prev.add_edge(v, 2.0);
        prev = v;  // the OI-118 idiom
        auto w = g.find_or_create_vertex({3});
        prev.add_edge(w, 3.0);
        std::printf("A same-graph: g.vertices_length=%zu (expect 4)\n", g.vertices_length());
    }
    if (argc > 1) {
        phasic::Graph g1(1);
        phasic::Graph g2(1);
        auto a = g1.find_or_create_vertex({7});
        auto b = g2.find_or_create_vertex({8});
        g2.find_or_create_vertex({9});
        std::printf("B before: g1 V=%zu g2 V=%zu, g1 c_graph=%p g2 c_graph=%p\n",
                    g1.vertices_length(), g2.vertices_length(),
                    (void *) g1.c_graph(), (void *) g2.c_graph());
        a = b;  // vertices of DIFFERENT graphs
        std::printf("B after:  g1 V=%zu g2 V=%zu, g1 c_graph=%p g2 c_graph=%p\n",
                    g1.vertices_length(), g2.vertices_length(),
                    (void *) g1.c_graph(), (void *) g2.c_graph());
    }
    return 0;
}
