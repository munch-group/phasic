// Review 2 probe: does replacing a `Graph &graph` member by `Graph *graph`
// change sizeof / offsets of Vertex- and Edge-like structs (Itanium ABI)?
#include <cstdio>
#include <cstddef>
struct G { void *p; int x; };
struct VRef { void *vertex; G &graph; VRef(G &g) : vertex(nullptr), graph(g) {} };
struct VPtr { void *vertex; G *graph; };
struct ERef { G &graph; void *_vertex; void *_edge; double _weight; ERef(G &g) : graph(g) {} };
struct EPtr { G *graph; void *_vertex; void *_edge; double _weight; };
struct PERef : ERef { double *_state; PERef(G &g) : ERef(g) {} };
struct PEPtr : EPtr { double *_state; };
int main() {
    G g{}; VRef v(g); ERef e(g); PERef pe(g);
    std::printf("Vertex ref %zu ptr %zu | graph offset ref %td ptr %td\n",
        sizeof(VRef), sizeof(VPtr),
        (char *) &reinterpret_cast<char &>(*(reinterpret_cast<void **>(&v) + 1)) - (char *) &v,
        offsetof(VPtr, graph));
    std::printf("Edge ref %zu ptr %zu\n", sizeof(ERef), sizeof(EPtr));
    std::printf("ParameterizedEdge ref %zu ptr %zu\n", sizeof(PERef), sizeof(PEPtr));
    // the reference member's storage holds the address of g
    void *stored = *(reinterpret_cast<void **>(&v) + 1);
    std::printf("VRef slot 1 holds &g: %s\n", stored == (void *) &g ? "yes" : "no");
    return 0;
}
