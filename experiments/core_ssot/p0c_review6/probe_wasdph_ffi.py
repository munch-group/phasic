"""Review 6, probe: the was_dph exemption on the FFI routes. Fresh
joint_prob_graph(discrete=True) (has invalid rows before update_weights) and
a discretize() result, serialized, through compute_pmf_multivariate_ffi
(batched and unbatched) with integer rewards (all-1 / all-0 columns, and a
mixed column), printing the pmf or the error. Run on base and tip; outputs
must be identical.
usage: probe_wasdph_ffi.py WORKTREE"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.join(sys.argv[1], "tests", "pytest"))
from phasic import Graph
import jax, jax.numpy as jnp
from phasic import Graph
from phasic import ffi_wrappers as fw
from test_notebook_model_recovery import coalescent_graph, coalescent_indexed

def run(g, label, theta):
    sj = json.dumps(fw._make_json_serializable(g.serialize()))
    V = g.vertices_length()
    mixed = np.array([(i % 3 == 0) * 1.0 for i in range(V)])
    R = jnp.asarray(np.stack([np.ones(V), np.zeros(V), mixed], axis=0))
    T = jnp.asarray([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0], [3.0, 3.0, 3.0]])
    th = jnp.asarray(theta)
    for name, f in (("unbatched", lambda: fw.compute_pmf_multivariate_ffi(sj, th, T, R, discrete=True)),
                    ("batched", lambda: fw.compute_pmf_multivariate_ffi(sj, jnp.stack([th, th * 1.1]), T, R, discrete=True))):
        try:
            out = np.asarray(f())
            print(f"{label} {name}: OK {np.array2string(out.ravel(), precision=12, max_line_width=400)}")
        except Exception as e:
            print(f"{label} {name}: RAISED {type(e).__name__}: {str(e)[:200]!r}")

for n in (2, 3):
    g, idx = coalescent_indexed(n)
    j = g.joint_prob_graph(idx, discrete=True, reward_limit=2)
    run(j, f"joint n={n} was_dph={j.get_was_dph()}", [1.0, 0.5])
g = coalescent_graph(4); g = g[0] if isinstance(g, tuple) else g
d = g.discretize(0.3); d = d[0] if isinstance(d, tuple) else d
run(d, f"discretize was_dph={d.get_was_dph()}", [1.0] * max(1, d.param_length()))
