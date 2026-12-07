"""Review 8 fixes, the case left untested: the default (pybind) model called
directly (no vmap) with a 2-D theta and a 2-D times, same and different row
counts, with and without rewards. Prints the result shapes or the error."""
import numpy as np
from phasic import Graph
import jax.numpy as jnp
g = Graph(1)
s = g.starting_vertex()
a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
s.add_edge(a, 1.0); a.add_edge(b, [1.0, 0.0]); b.add_edge(c, [0.0, 1.0])
V = g.vertices_length()
m = Graph.pmf_and_moments_from_graph(g, nr_moments=2, use_ffi=False)
TH = jnp.asarray([[1.5, 0.7], [1.2, 0.9], [0.8, 1.1]])
TT = jnp.asarray([[0.5, 1.0, 2.0], [1.0, 2.0, 3.0], [0.3, 0.9, 4.0]])
R = np.zeros(V); R[a.index()] = 2.0; R[b.index()] = 1.0; R = jnp.asarray(R)
cases = {
    "theta3_times3": lambda: m(TH, TT),
    "theta2_times3": lambda: m(TH[:2], TT),
    "theta3_times1x3": lambda: m(TH, TT[:1]),
    "theta1x2_times3": lambda: m(TH[:1], TT),
    "theta3_times3_rewards": lambda: m(TH, TT, rewards=R),
    "theta3_times1d (control)": lambda: m(TH, TT[0]),
}
for k, f in cases.items():
    try:
        out = f()
        print(f"{k}: OK shapes {[tuple(np.shape(x)) for x in out]}", flush=True)
    except Exception as e:
        print(f"{k}: RAISE {type(e).__name__}: {str(e).strip().splitlines()[-1][:220]}", flush=True)
