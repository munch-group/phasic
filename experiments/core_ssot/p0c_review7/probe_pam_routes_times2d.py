"""Review 7: pmf_and_moments_from_graph with theta 1-D and times (1, n):
output shapes and jax.grad on the pybind route (use_ffi=False, the default)
versus the FFI route (use_ffi=True)."""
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
th = jnp.asarray([2.0, 3.0]); t2 = jnp.asarray([[1.0, 2.0, 3.0]])
for ffi in (False, True):
    m = Graph.pmf_and_moments_from_graph(g_(), nr_moments=2, use_ffi=ffi)
    try:
        p, mo = m(th, t2)
        print(f"use_ffi={ffi}: shapes {p.shape} {mo.shape}")
    except Exception as e:
        print(f"use_ffi={ffi}: forward {type(e).__name__}: {str(e).splitlines()[0][:150]}")
    try:
        gr = jax.grad(lambda x: m(x, t2)[0].sum() + m(x, t2)[1].sum())(th)
        print(f"use_ffi={ffi}: grad {np.asarray(gr).tolist()}")
    except Exception as e:
        print(f"use_ffi={ffi}: grad {type(e).__name__}: {str(e).splitlines()[0][:150]}")
