"""p0b review 1: do non-adjacent parallel edges inside an SCC give a correct
constant expectation on master, and does the result depend on which of the two
parallel edges is listed first (the tie order that 0b's new comparator fixes)?

Graph: start -> A; A -> B (1.0), A -> C (0.5), A -> B (2.0)  [non-adjacent
duplicate A->B, passes ptd_validate_graph]; B -> A (0.7) (cycle A<->B);
B -> D (0.4); C -> D (1.0); D absorbing.
Exact expectation by dense solve with the parallel edges SUMMED (A->B = 3.0).
Variant 2 swaps the duplicate order (A->B 2.0 first, then C, then 1.0).
Also: a variant with the duplicate on B (parent side of A in the cycle).
"""
import os, sys
import numpy as np
from phasic import Graph


def build(order_a, b_edges):
    g = Graph(1)
    s = g.starting_vertex()
    A = g.find_or_create_vertex([1]); B = g.find_or_create_vertex([2])
    C = g.find_or_create_vertex([3]); D = g.find_or_create_vertex([4])
    s.add_edge(A, 1.0)
    V = {"A": A, "B": B, "C": C, "D": D}
    for t, w in order_a:
        A.add_edge(V[t], w)
    for t, w in b_edges:
        B.add_edge(V[t], w)
    C.add_edge(D, 1.0)
    return g


def exact(order_a, b_edges):
    # transient states A,B,C ; rates
    idx = {"A": 0, "B": 1, "C": 2}
    Q = np.zeros((3, 3))
    for src, edges in (("A", order_a), ("B", b_edges), ("C", [("D", 1.0)])):
        out = sum(w for _, w in edges)
        Q[idx[src], idx[src]] = -out
        for t, w in edges:
            if t in idx:
                Q[idx[src], idx[t]] += w
    alpha = np.array([1.0, 0, 0])
    return float(alpha @ np.linalg.solve(-Q, np.ones(3)))


cases = {
    "A dup (1.0 first)": ([("B", 1.0), ("C", 0.5), ("B", 2.0)], [("A", 0.7), ("D", 0.4)]),
    "A dup (2.0 first)": ([("B", 2.0), ("C", 0.5), ("B", 1.0)], [("A", 0.7), ("D", 0.4)]),
    "A summed (control)": ([("B", 3.0), ("C", 0.5)], [("A", 0.7), ("D", 0.4)]),
    "B dup to A (0.3 first)": ([("B", 1.0), ("C", 0.5)], [("A", 0.3), ("D", 0.4), ("A", 0.4)]),
    "B dup to A (0.4 first)": ([("B", 1.0), ("C", 0.5)], [("A", 0.4), ("D", 0.4), ("A", 0.3)]),
    "B summed (control)": ([("B", 1.0), ("C", 0.5)], [("A", 0.7), ("D", 0.4)]),
}
for name, (oa, be) in cases.items():
    for dyn in (False, True):
        g = build(oa, be)
        try:
            g.dyn_ordering = dyn
        except Exception as e:  # noqa
            pass
        try:
            got = g.expectation()
        except Exception as e:
            got = f"ERROR {type(e).__name__}: {e}"
        print(f"{name:26s} dyn={dyn!s:5s} phasic={got!r:28s} exact={exact(oa, be)!r}")
