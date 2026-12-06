"""Review 7: jax.vmap over REWARDS only (theta and times unmapped) through
compute_pmf_and_moments_ffi and the public pmf_and_moments_from_graph
(use_ffi=True). Under vmap_method='expand_dims' theta arrives (1,P), times
(1,n), rewards (B,V); the handler's batch rule looks at theta and times
only, so it takes the unbatched branch and writes ONE row of a (B, ...)
output. Compare with per-row calls."""
import json
import numpy as np
import phasic
from phasic import Graph
from phasic import ffi_wrappers as fw
import jax, jax.numpy as jnp

g = Graph(1)
s = g.starting_vertex()
a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
s.add_edge(a, 1.0); a.add_edge(b, [1.0, 0.0]); b.add_edge(c, [0.0, 1.0])
V = g.vertices_length()
sj = json.dumps(fw._make_json_serializable(g.serialize()))
th = jnp.asarray([2.0, 3.0]); t = jnp.asarray([0.5, 1.0, 2.0])
R = np.zeros((4, V)); R[:, a.index()] = [1, 2, 3, 4]; R[:, b.index()] = 1.0
R = jnp.asarray(R)

f = lambda r: fw.compute_pmf_and_moments_ffi(sj, th, t, 2, rewards=r)
vm = jax.vmap(f)(R)
rows = [f(R[i]) for i in range(R.shape[0])]
print("vmap moments:\n", np.asarray(vm[1]))
print("per-row moments:\n", np.stack([np.asarray(r[1]) for r in rows]))
print("vmap pmf:\n", np.asarray(vm[0]))
print("per-row pmf:\n", np.stack([np.asarray(r[0]) for r in rows]))
pam = Graph.pmf_and_moments_from_graph(g, nr_moments=2, use_ffi=True)
vm2 = jax.vmap(lambda r: pam(th, t, rewards=r))(R)
print("public model vmap moments:\n", np.asarray(vm2[1]))
