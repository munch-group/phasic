"""Phase 0b plan, user question 2026-12-02: is "at most one edge per target"
enforced? Adjacent vs non-adjacent duplicate targets, via add_edge and via a
callback. Acyclic graph (1 -> {2, 3} -> 4), so the expectation is easy to
check by hand: with the duplicates summed (1->2 rate 3.0, 1->3 rate 0.5)
E = 1/3.5 + (3/3.5)*1 + (0.5/3.5)*1 = 1.2857142857..."""
from phasic import Graph, with_ipv


def via_add_edge(order):
    g = Graph(1)
    s = g.starting_vertex()
    V = {k: g.find_or_create_vertex([k]) for k in (1, 2, 3, 4)}
    s.add_edge(V[1], 1.0)
    for t, w in order:
        V[1].add_edge(V[t], w)
    V[2].add_edge(V[4], 1.0)
    V[3].add_edge(V[4], 1.0)
    return g


def via_callback(trans):
    def cb(state):
        s = int(state[0])
        if s == 1:
            return trans
        return [([4], 1.0)] if s in (2, 3) else []
    return Graph(with_ipv([1])(cb))


cases = {
    "add_edge adjacent dup (1->2,1->2,1->3)": lambda: via_add_edge([(2, 1.0), (2, 2.0), (3, 0.5)]),
    "add_edge non-adjacent dup (1->2,1->3,1->2)": lambda: via_add_edge([(2, 1.0), (3, 0.5), (2, 2.0)]),
    "callback adjacent dup": lambda: via_callback([([2], 1.0), ([2], 2.0), ([3], 0.5)]),
    "callback non-adjacent dup": lambda: via_callback([([2], 1.0), ([3], 0.5), ([2], 2.0)]),
    "summed (control)": lambda: via_callback([([2], 3.0), ([3], 0.5)]),
}
for name, mk in cases.items():
    try:
        g = mk()
        v1 = g.find_vertex([1])
        out = [(e.to().state().tolist(), e.weight()) for e in v1.edges()]
        print(f"{name:44s} built; out-edges of state 1 = {out}")
        print(f"{'':44s} expectation = {g.expectation()!r}")
    except Exception as e:
        print(f"{name:44s} -> {type(e).__name__}: {str(e).splitlines()[0][:100]}")
