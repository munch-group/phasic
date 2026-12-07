"""Review 7 fixes, M1 scoping: what does a DIRECT (un-vmapped) call of
compute_pmf_and_moments_ffi with 2-D rewards (V, F) do today? The wrapper
declares (n_times, F) / (F, nr) outputs ("multivariate, not currently used");
the handler reads 2-D rewards as (batch, n_rewards). Also: vmap over theta
and rewards together (both mapped), which must stay correct."""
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

for F in (2, V, V + 1):
    R = np.zeros((V, F)); R[a.index(), :] = np.arange(1, F + 1); R[b.index(), :] = 1.0
    try:
        out = fw.compute_pmf_and_moments_ffi(sj, th, t, 2, rewards=jnp.asarray(R))
        print(f"direct 2-D rewards (V={V},F={F}): shapes", [o.shape for o in out],
              "\n pmf", np.asarray(out[0]).tolist(), "\n mom", np.asarray(out[1]).tolist())
    except Exception as e:
        print(f"direct 2-D rewards (V={V},F={F}): {type(e).__name__}: {str(e)[:200]}")

R = np.zeros((4, V)); R[:, a.index()] = [1, 2, 3, 4]; R[:, b.index()] = 1.0
TH = jnp.asarray([[2.0, 3.0], [1.0, 1.0], [0.5, 2.0], [3.0, 0.7]])
f = lambda th_, r: fw.compute_pmf_and_moments_ffi(sj, th_, t, 2, rewards=r)
vm = jax.vmap(f)(TH, jnp.asarray(R))
rows = [f(TH[i], jnp.asarray(R[i])) for i in range(4)]
same = all(np.array_equal(np.asarray(vm[k][i]), np.asarray(rows[i][k])) for i in range(4) for k in (0, 1))
print("vmap theta+rewards bitwise equal to per-row:", same)
