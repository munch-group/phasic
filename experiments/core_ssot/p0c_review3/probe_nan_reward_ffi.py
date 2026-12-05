"""Review 3 probe: what does rewards_to_int_or_throw do with NaN / inf rewards
today (graph_builder.cpp:786-800)? Via the multivariate FFI route, on a VALID
native DPH (all rows <= 1)."""
import json
import math
import numpy as np
from phasic import Graph
import jax.numpy as jnp
from phasic import ffi_wrappers as fw


def build():
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
    s.add_edge(a, [1.0, 0.0])
    a.add_edge(b, [0.5, 0.0])
    b.add_edge(c, [0.4, 0.0]); b.add_edge(a, [0.3, 0.0])  # valid rows
    g.is_discrete = True
    return g, a.index(), b.index()


g, ia, ib = build()
n = g.vertices_length()
sj = json.dumps(fw._make_json_serializable(g.serialize()))
theta = jnp.asarray([1.0, 1.0]); times = jnp.asarray([[1.0], [2.0], [3.0]])
for label, val in [("one", 1.0), ("zero", 0.0), ("nan", math.nan), ("inf", math.inf)]:
    r = np.zeros((n, 1)); r[ia, 0] = 1.0; r[ib, 0] = val
    try:
        out = fw.compute_pmf_multivariate_ffi(sj, theta, times, jnp.asarray(r.T), discrete=True)
        print(label, "MV_FFI ok:", np.asarray(out).ravel().tolist(), flush=True)
    except Exception as e:
        print(label, "MV_FFI raised", type(e).__name__, str(e)[:200], flush=True)
