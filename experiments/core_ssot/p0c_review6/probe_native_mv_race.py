"""Review 6: is the batched-multivariate-FFI crash specific to was_dph graphs?
Variant argv[2]: native (parameterized native DPH, was_dph False) or
discretize (coalescent_graph(4).discretize(0.3)); batch of 8 identical rows.
usage: probe_native_mv_race.py WORKTREE VARIANT"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(sys.argv[1], "tests", "pytest"))
from phasic import Graph
import jax.numpy as jnp
from phasic import ffi_wrappers as fw
if sys.argv[2] == "native":
    g = Graph(1)
    s = g.starting_vertex(); a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
    s.add_edge(a, 1.0)
    a.add_edge(b, [0.3, 0.0]); a.add_edge(c, [0.0, 0.2]); b.add_edge(c, [0.5, 0.0])
    g.is_discrete = True
    th = jnp.asarray([1.0, 1.0])
else:
    from test_notebook_model_recovery import coalescent_graph
    g = coalescent_graph(4); g = g[0] if isinstance(g, tuple) else g
    g = g.discretize(0.3); g = g[0] if isinstance(g, tuple) else g
    th = jnp.asarray([1.0] * g.param_length())
print(sys.argv[2], "was_dph", g.get_was_dph(), "is_discrete", g.is_discrete, flush=True)
sj = json.dumps(fw._make_json_serializable(g.serialize()))
V = g.vertices_length()
R = jnp.asarray(np.stack([np.ones(V), np.zeros(V)], axis=0))
T = jnp.asarray([[1.0, 1.0], [2.0, 2.0]])
out = np.asarray(fw.compute_pmf_multivariate_ffi(sj, jnp.stack([th] * 8), T, R, discrete=True))
print("OK", out[0].ravel(), flush=True)
