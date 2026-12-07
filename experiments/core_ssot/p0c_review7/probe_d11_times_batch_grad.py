"""Review 7: jax.grad through pmf_and_moments_from_graph(use_ffi=True) when
the batch is carried by TIMES (theta 1-D, times 2-D). D-11 makes the
moments output (B, nr); the model backward contracts the exact Jacobian
with g_moments assuming (nr,). Tip only (B > 1 overran the moments buffer
on the base)."""
import json
import numpy as np
import phasic
from phasic import Graph
import jax, jax.numpy as jnp

def g_():
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
    s.add_edge(a, 1.0); a.add_edge(b, [1.0, 0.0]); b.add_edge(c, [0.0, 1.0])
    return g

th = jnp.asarray([2.0, 3.0])
T = jnp.asarray([[1.0, 2.0, 3.0], [0.5, 1.5, 2.5]])
for exact in (True, False):
    pam = Graph.pmf_and_moments_from_graph(g_(), nr_moments=2, use_ffi=True, exact_moment_grad=exact)
    def loss(t, times):
        p, m = pam(t, times)
        return p.sum() + m.sum()
    for label, times in (("(1,n)", T[:1]), ("(2,n)", T)):
        try:
            gr = jax.grad(loss)(th, times)
            ref = sum(jax.grad(loss)(th, times[i]) for i in range(times.shape[0]))
            print(f"exact={exact} times{label}: grad={np.asarray(gr).tolist()} sum-of-rows ref={np.asarray(ref).tolist()}")
        except Exception as e:
            print(f"exact={exact} times{label}: {type(e).__name__}: {str(e).splitlines()[0][:160]}")
