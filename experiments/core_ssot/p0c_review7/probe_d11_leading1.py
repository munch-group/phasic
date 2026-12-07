"""Review 7: direct calls with a LEADING DIMENSION OF 1 (theta (1,P), times
(1,n)). The handler writes exactly one row in its unbatched branch, so on
the base these calls were in bounds and returned correct values; D-11
changes the declared shape. Also: grad through the public model with a
(1,P) theta. Safe on the base (no overflow when B == 1)."""
import json, sys, traceback
import numpy as np
import phasic
from phasic import Graph
from phasic import ffi_wrappers as fw
import jax, jax.numpy as jnp

def g_():
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
    s.add_edge(a, 1.0); a.add_edge(b, [1.0, 0.0]); b.add_edge(c, [0.0, 1.0])
    return g

g = g_()
sj = json.dumps(fw._make_json_serializable(g.serialize()))
th1 = jnp.asarray([2.0, 3.0]); th2 = th1[None, :]
t1 = jnp.asarray([1.0, 2.0, 3.0]); t2 = t1[None, :]

def show(label, f):
    try:
        out = f()
        leaves = jax.tree_util.tree_leaves(out)
        print(f"{label}: shapes={[tuple(np.shape(x)) for x in leaves]} vals={[np.asarray(x).ravel()[:3].tolist() for x in leaves]}")
    except Exception as e:
        print(f"{label}: {type(e).__name__}: {str(e).splitlines()[0][:200]}")

show("pmf theta(1,P) times(n)", lambda: fw.compute_pmf_ffi(sj, th2, t1))
show("pmf theta(P) times(1,n)", lambda: fw.compute_pmf_ffi(sj, th1, t2))
show("moments theta(1,P)", lambda: fw.compute_moments_ffi(sj, th2, 2))
show("pam theta(P) times(1,n)", lambda: fw.compute_pmf_and_moments_ffi(sj, th1, t2, 2))
show("pam theta(1,P) times(n)", lambda: fw.compute_pmf_and_moments_ffi(sj, th2, t1, 2))
m = Graph.pmf_from_graph(g)
show("pmf_from_graph model theta(1,P)", lambda: m(th2, t1))
show("grad pmf_from_graph theta(1,P)", lambda: jax.grad(lambda t: m(t, t1).sum())(th2))
pam = Graph.pmf_and_moments_from_graph(g, nr_moments=2, use_ffi=True)
show("pam model theta(1,P)", lambda: pam(th2, t1))
show("pam model theta(P) times(1,n)", lambda: pam(th1, t2))
show("grad pam model theta(P) times(1,n)", lambda: jax.grad(lambda t: pam(t, t2)[0].sum() + pam(t, t2)[1].sum())(th1))
