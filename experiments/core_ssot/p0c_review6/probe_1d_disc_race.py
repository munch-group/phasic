"""Review 6: does the batched 1-D FFI (the SVGD route) on a native discrete
graph crash under OpenMP like the multivariate handler? argv[2]:
  pmf       compute_pmf_ffi, batch of 8 (no reward transform)
  pm_rw     compute_pmf_and_moments_ffi with integer rewards (discrete transform per particle)
  pm_norw   compute_pmf_and_moments_ffi without rewards
  mv_vmap   compute_pmf_multivariate_ffi under jax.vmap of the unbatched call
usage: probe_1d_disc_race.py WORKTREE VARIANT"""
import os, sys, json
import numpy as np
from phasic import Graph
import jax, jax.numpy as jnp
from phasic import ffi_wrappers as fw
g = Graph(1)
s = g.starting_vertex(); a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
s.add_edge(a, 1.0)
a.add_edge(b, [0.3, 0.0]); a.add_edge(c, [0.0, 0.2]); b.add_edge(c, [0.5, 0.0])
g.is_discrete = True
sj = json.dumps(fw._make_json_serializable(g.serialize()))
V = g.vertices_length()
TH = jnp.stack([jnp.asarray([1.0, 1.0])] * 8)
times = jnp.asarray([1.0, 2.0, 3.0])
v = sys.argv[2]
if v == "pmf":
    out = fw.compute_pmf_ffi(sj, TH, times, discrete=True)
elif v == "pm_rw":
    r = jnp.asarray([0.0, 1.0, 2.0, 0.0])
    out = jax.vmap(lambda t: fw.compute_pmf_and_moments_ffi(sj, t, times, 2, discrete=True, rewards=r)[0])(TH)
elif v == "pm_norw":
    out = jax.vmap(lambda t: fw.compute_pmf_and_moments_ffi(sj, t, times, 2, discrete=True)[0])(TH)
elif v == "mv_vmap":
    R = jnp.asarray(np.stack([np.ones(V), np.zeros(V)], axis=0)); T = jnp.asarray([[1.0, 1.0], [2.0, 2.0]])
    out = jax.vmap(lambda t: fw.compute_pmf_multivariate_ffi(sj, t, T, R, discrete=True))(TH)
print(v, "OK", np.asarray(out)[0].ravel(), flush=True)
