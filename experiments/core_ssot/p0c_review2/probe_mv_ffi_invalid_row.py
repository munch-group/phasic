"""Review 2 probe: does the multivariate FFI route (ComputePmfMultivariateFfiImpl,
graph_builder_ffi.cpp:1020/1071) validate a NATIVE DPH graph's rows before the
discrete reward transform? If not, D-6 (a) adds a refusal on an FFI route.
Also compares the 1-D pmf_and_moments_from_graph FFI route (validated at :736/:812)."""
import json
import numpy as np
import phasic
from phasic import Graph
import jax.numpy as jnp
from phasic import ffi_wrappers as fw


def build():
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
    s.add_edge(a, [1.0, 0.0])
    a.add_edge(b, [0.5, 0.0])
    b.add_edge(c, [0.9, 0.0]); b.add_edge(a, [0.6, 0.0])   # B row sum 1.5 at t0=1
    g.is_discrete = True
    return g, a.index(), b.index()


g, ia, ib = build()
print("was_dph", g.get_was_dph(), "n", g.vertices_length(), flush=True)
n = g.vertices_length()
r = np.zeros((n, 1)); r[ia, 0] = 1.0           # B has reward 0
sj = json.dumps(fw._make_json_serializable(g.serialize()))
theta = jnp.asarray([1.0, 1.0]); times = jnp.asarray([[1.0], [2.0], [3.0]])
try:
    out = fw.compute_pmf_multivariate_ffi(sj, theta, times, jnp.asarray(r.T), discrete=True)
    print("MV_FFI ok:", np.asarray(out).ravel().tolist(), flush=True)
except Exception as e:
    print("MV_FFI raised", type(e).__name__, str(e)[:300], flush=True)
try:
    m = Graph.pmf_and_moments_from_graph(g, nr_moments=1, discrete=True, use_ffi=True)
    out = m(theta, jnp.asarray([1.0, 2.0, 3.0]), rewards=jnp.asarray(r[:, 0]))
    print("PAM_FFI ok:", out, flush=True)
except Exception as e:
    print("PAM_FFI raised", type(e).__name__, str(e)[:300], flush=True)
