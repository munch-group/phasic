"""Review 7: an EMPTY batch (B = 0) under jax.vmap and as a direct (0, P)
theta. The handlers only take the batched branch when a batch size is > 1,
so B = 0 goes to the unbatched branch, which writes one row."""
import json, sys
import numpy as np
import phasic
from phasic import Graph
from phasic import ffi_wrappers as fw
import jax, jax.numpy as jnp

g = Graph(1)
s = g.starting_vertex()
a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
s.add_edge(a, 1.0); a.add_edge(b, [1.0, 0.0]); b.add_edge(c, [0.0, 1.0])
sj = json.dumps(fw._make_json_serializable(g.serialize()))
t = jnp.asarray([1.0, 2.0, 3.0])
E = jnp.zeros((0, 2))
which = sys.argv[1]
def run(label, f):
    try:
        out = f()
        print(label, "->", [tuple(np.shape(x)) for x in jax.tree_util.tree_leaves(out)], flush=True)
    except Exception as e:
        print(label, "->", type(e).__name__, str(e).splitlines()[0][:220], flush=True)
if which == "vmap_pmf":
    run("vmap pmf B=0", lambda: jax.vmap(lambda th: fw.compute_pmf_ffi(sj, th, t))(E))
elif which == "vmap_moments":
    run("vmap moments B=0", lambda: jax.vmap(lambda th: fw.compute_moments_ffi(sj, th, 2))(E))
elif which == "vmap_model":
    m = Graph.pmf_from_graph(g)
    run("vmap pmf_from_graph model B=0", lambda: jax.vmap(lambda th: m(th, t))(E))
elif which == "direct_pmf":
    run("direct pmf theta (0,P)", lambda: fw.compute_pmf_ffi(sj, E, t))
