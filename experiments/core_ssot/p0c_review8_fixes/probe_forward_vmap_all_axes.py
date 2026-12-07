"""Review 8 fixes: forward of pmf_and_moments_from_graph under jax.vmap over
every combination of (theta, times, rewards), on both routes, against per-row
calls. Prints MATCH / DIFF / RAISE per case."""
import itertools
import numpy as np
from phasic import Graph
import jax, jax.numpy as jnp
g = Graph(1)
s = g.starting_vertex()
a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
s.add_edge(a, 1.0); a.add_edge(b, [1.0, 0.0]); b.add_edge(c, [0.0, 1.0])
V = g.vertices_length()
TH = jnp.asarray([[1.5, 0.7], [1.2, 0.9], [0.8, 1.1]])
TT = jnp.asarray([[0.5, 1.0, 2.0], [1.0, 2.0, 3.0], [0.3, 0.9, 4.0]])
R = np.zeros((3, V)); R[:, a.index()] = [1.0, 2.0, 4.0]; R[:, b.index()] = [1.0, 0.5, 3.0]; R = jnp.asarray(R)
for ffi in (True, False):
    m = Graph.pmf_and_moments_from_graph(g, nr_moments=2, use_ffi=ffi)
    for mask in itertools.product([0, None], repeat=3):
        if mask == (None, None, None):
            continue
        args = [TH if mask[0] == 0 else TH[0], TT if mask[1] == 0 else TT[0],
                R if mask[2] == 0 else R[0]]
        name = "".join(n for n, k in zip(("theta", "+times", "+rewards"), mask) if k == 0).lstrip("+")
        def row(i):
            th, t, r = [x[i] if k == 0 else x for x, k in zip(args, mask)]
            return m(th, t, rewards=r)
        rows = [row(i) for i in range(3)]
        want = [np.stack([np.asarray(r[j]) for r in rows]) for j in (0, 1)]
        try:
            v = jax.vmap(lambda th, t, r: m(th, t, rewards=r), in_axes=mask)(*args)
            ok = all(np.allclose(np.asarray(v[j]), want[j], rtol=1e-12, atol=0) for j in (0, 1))
            print(f"use_ffi={ffi} vmap over {name}: {'MATCH' if ok else 'DIFF'}")
        except Exception as e:
            print(f"use_ffi={ffi} vmap over {name}: RAISE {type(e).__name__}: {str(e).splitlines()[0][:150]}")
