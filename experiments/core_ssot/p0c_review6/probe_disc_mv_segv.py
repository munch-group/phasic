"""Review 6, probe: the batched multivariate FFI on a discretize() graph
segfaults (base and tip). Variant chosen by argv[2]:
  same    -> batch of two identical theta rows
  scaled  -> [th, 1.1*th]
  single  -> unbatched th (control)
usage: probe_disc_mv_segv.py WORKTREE VARIANT  (OMP_NUM_THREADS from env)"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(sys.argv[1], "tests", "pytest"))
from phasic import Graph
import jax.numpy as jnp
from phasic import ffi_wrappers as fw
from test_notebook_model_recovery import coalescent_graph
g = coalescent_graph(4); g = g[0] if isinstance(g, tuple) else g
d = g.discretize(0.3); d = d[0] if isinstance(d, tuple) else d
print("param_length", d.param_length(), "V", d.vertices_length(), "was_dph", d.get_was_dph(), flush=True)
sj = json.dumps(fw._make_json_serializable(d.serialize()))
V = d.vertices_length()
R = jnp.asarray(np.stack([np.ones(V), np.zeros(V)], axis=0))
T = jnp.asarray([[1.0, 1.0], [2.0, 2.0]])
th = jnp.asarray([1.0] * max(1, d.param_length()))
v = sys.argv[2]
TH = {"same": jnp.stack([th, th]), "scaled": jnp.stack([th, th * 1.1]), "single": th}[v]
out = np.asarray(fw.compute_pmf_multivariate_ffi(sj, TH, T, R, discrete=True))
print(v, "OK", out.ravel(), flush=True)
