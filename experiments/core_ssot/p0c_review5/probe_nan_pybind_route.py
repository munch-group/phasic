"""Review 5 probe: a NaN reward on the PYBIND GraphBuilder route
(pmf_and_moments_from_graph(use_ffi=False), graph_builder.cpp:993) and on the
1-D FFI route (use_ffi=True, graph_builder_ffi.cpp:746/:819), native DPH.
Is there a Python NaN check upstream; what comes back today?"""
import math
import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
from phasic import Graph
import jax.numpy as jnp


def build():
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
    s.add_edge(a, [1.0, 0.0])
    a.add_edge(b, [0.5, 0.0])
    b.add_edge(c, [0.4, 0.0]); b.add_edge(a, [0.3, 0.0])
    g.is_discrete = True
    return g, a.index(), b.index()


g, ia, ib = build()
n = g.vertices_length()
theta = jnp.asarray([1.0, 1.0]); jumps = jnp.asarray([1.0, 2.0, 3.0])
for use_ffi in (False, True):
    try:
        m = Graph.pmf_and_moments_from_graph(g, nr_moments=2, discrete=True, theta_dim=2, use_ffi=use_ffi)
    except Exception as e:
        print("use_ffi", use_ffi, "build raised", type(e).__name__, str(e)[:200]); continue
    for label, val in [("one", 1.0), ("zero", 0.0), ("nan", math.nan)]:
        r = np.zeros(n); r[ia] = 1.0; r[ib] = val
        try:
            out = m(theta, jumps, rewards=jnp.asarray(r))
            print("use_ffi", use_ffi, label, "ok pmf:", np.asarray(out[0]).ravel().tolist(),
                  "mom:", np.asarray(out[1]).ravel().tolist(), flush=True)
        except Exception as e:
            print("use_ffi", use_ffi, label, "raised", type(e).__name__, str(e)[:200], flush=True)
