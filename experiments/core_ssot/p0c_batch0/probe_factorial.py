"""Phase 0c Batch 0.7 (OI-088, D-1): moments(k), k = 1..25, through the
pybind Graph.moments on Exp(1) (E[T^k] = k!) and Erlang(3, rate 1)
(E[T^k] = (k+2)!/2). Prints JSON {model: [repr(m_k)...]} for a base/tip
bitwise comparison and the relative error against the closed form."""
import json
import math
import sys

from phasic import Graph


def exp1():
    g = Graph(1)
    a = g.find_or_create_vertex([1])
    g.starting_vertex().add_edge(a, 1.0)
    b = g.find_or_create_vertex([2])
    a.add_edge(b, 1.0)
    return g


def erlang3():
    g = Graph(1)
    prev = g.starting_vertex()
    for k in range(1, 4):
        v = g.find_or_create_vertex([k])
        prev.add_edge(v, 1.0)
        prev = v
    t = g.find_or_create_vertex([4])
    prev.add_edge(t, 1.0)
    # the starting vertex's edge is the initial distribution, the three
    # phases each have rate 1
    return g


K = 25
out = {}
for name, build, closed in (("exp1", exp1, lambda k: math.factorial(k)),
                            ("erlang3", erlang3, lambda k: math.factorial(k + 2) / 2)):
    m = list(build().moments(K))
    out[name] = [repr(float(x)) for x in m]
    rel = [abs(m[k - 1] - closed(k)) / closed(k) for k in range(1, K + 1)]
    out[name + "_relerr"] = [f"{r:.3e}" for r in rel]
json.dump(out, sys.stdout, indent=1)
print()
