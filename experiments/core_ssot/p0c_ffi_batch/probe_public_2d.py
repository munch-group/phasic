"""Public route: Graph.pmf_from_graph on a parameterized graph, called with a
2-D theta directly (no jax.vmap). Does a user reach the overflow?
usage: probe_public_2d.py FORM B   (FORM explicit | vmap)"""
import sys
from phasic import Graph
import numpy as np, jax, jax.numpy as jnp
form, B = sys.argv[1], int(sys.argv[2])
g = Graph(1); s = g.starting_vertex()
a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
s.add_edge(a, 1.0); a.add_edge(b, [1.0, 0.0]); b.add_edge(c, [0.0, 1.0])
model = Graph.pmf_from_graph(g)
TH = jnp.asarray(np.stack([np.array([2.0, 3.0]) * (1 + 0.01 * i) for i in range(B)]))
t = jnp.asarray([1.0, 2.0, 3.0])
print(f"public pmf_from_graph {form} B={B}", flush=True)
out = model(TH, t) if form == "explicit" else jax.vmap(lambda th: model(th, t))(TH)
print("returned shape", np.shape(out), "(correct batched: leads with B)", flush=True)
print("DONE", flush=True)
