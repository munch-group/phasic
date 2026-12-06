"""Explicit 2-D theta into the FFI wrappers, outside vmap (investigation of
review 6 m6). Hypothesis: the wrapper declares an UNBATCHED output buffer
(shape from times / nr_moments / n_vertices) while the C++ handler reads the
2-D theta as a batch and writes batch rows, i.e. past the buffer's end.

usage: probe_explicit_batch.py KIND ROUTE FORM B
  KIND  cont | disc
  ROUTE pmf | moments | pmf_and_moments | multivariate | backward
  FORM  explicit  (theta (B,P), other operands unbatched)  <- suspected bug
        vmap      (jax.vmap over theta (B,P))              <- control
Prints the declared/returned shape and the expected shape; a crash shows as
a negative exit code in runcap's line."""
import sys, json
from phasic import Graph          # phasic first: it configures JAX at import
from phasic import ffi_wrappers as fw
import numpy as np
import jax, jax.numpy as jnp

kind, route, form, B = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])

g = Graph(1)
s = g.starting_vertex()
a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
s.add_edge(a, 1.0)
if kind == "cont":
    a.add_edge(b, [1.0, 0.0]); b.add_edge(c, [0.0, 1.0])
    theta1 = np.array([2.0, 3.0])
else:
    a.add_edge(b, [0.3, 0.0]); a.add_edge(c, [0.0, 0.2]); b.add_edge(c, [0.5, 0.0])
    g.is_discrete = True
    theta1 = np.array([1.0, 1.0])
disc = kind == "disc"
sj = json.dumps(fw._make_json_serializable(g.serialize()))
V = g.vertices_length()
TH = jnp.asarray(np.stack([theta1 * (1 + 0.01 * i) for i in range(B)]))
times1 = jnp.asarray([1.0, 2.0, 3.0])

if route == "pmf":
    f = lambda th: fw.compute_pmf_ffi(sj, th, times1, discrete=disc)
    one = (3,)
elif route == "moments":
    f = lambda th: fw.compute_moments_ffi(sj, th, 2)
    one = (2,)
elif route == "pmf_and_moments":
    f = lambda th: fw.compute_pmf_and_moments_ffi(sj, th, times1, 2, discrete=disc)
    one = ((3,), (2,))
elif route == "multivariate":
    T2 = jnp.asarray([[1.0, 1.0], [2.0, 2.0]])
    R = jnp.asarray(np.stack([np.ones(V), np.zeros(V)], axis=0))
    f = lambda th: fw.compute_pmf_multivariate_ffi(sj, th, T2, R, discrete=disc)
    one = (2, 2)
elif route == "backward":
    tv = jnp.asarray([V - 1], dtype=jnp.int32)
    f = lambda th: fw.backward_probabilities_ffi(sj, th, tv, V)
    one = (V,)
else:
    raise SystemExit("bad route")

print(f"{kind} {route} {form} B={B}: per-theta shape {one}", flush=True)
out = f(TH) if form == "explicit" else jax.vmap(f)(TH)
shapes = jax.tree_util.tree_map(lambda x: tuple(np.shape(x)), out)
print(f"returned shape {shapes} (a correct batched result would lead with {B})", flush=True)
print("first row", jax.tree_util.tree_map(lambda x: np.asarray(x).ravel()[:4], out), flush=True)
print("DONE", flush=True)
