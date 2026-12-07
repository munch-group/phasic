"""Review 8: forward of pmf_and_moments_from_graph under jax.vmap over
(theta, rewards) on both routes, against per-row calls."""
import numpy as np
from phasic import Graph
import jax, jax.numpy as jnp
g = Graph(1)
s = g.starting_vertex()
a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
s.add_edge(a, 1.0); a.add_edge(b, [1.0, 0.0]); b.add_edge(c, [0.0, 1.0])
V = g.vertices_length()
T = jnp.asarray([1.0, 2.0, 3.0])
R = np.zeros((3, V)); R[:, a.index()] = [1.0, 2.0, 4.0]; R[:, b.index()] = 1.0; R = jnp.asarray(R)
TH = jnp.asarray([[1.5, 0.7], [1.2, 0.9], [0.8, 1.1]])
for ffi in (True, False):
    m = Graph.pmf_and_moments_from_graph(g, nr_moments=2, use_ffi=ffi)
    v = jax.vmap(lambda th, r: m(th, T, rewards=r))(TH, R)
    rows = [m(TH[i], T, rewards=R[i]) for i in range(3)]
    print("use_ffi", ffi, "vmap moments", np.round(np.asarray(v[1]), 6).tolist())
    print("use_ffi", ffi, "rows  moments", np.round(np.stack([np.asarray(r[1]) for r in rows]), 6).tolist())
