"""Positive/negative control for p0c_ffi_spy (run only by the investigation)."""
import json
import numpy as np
import phasic
from phasic import Graph, ffi_wrappers as fw
import jax, jax.numpy as jnp

def _g():
    g = Graph(1); s = g.starting_vertex()
    a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2])
    s.add_edge(a, 1.0); a.add_edge(b, [1.0])
    return g

def test_vmap_is_silent():
    g = _g()
    m = Graph.pmf_from_graph(g)                       # public model route
    th = jnp.asarray([[1.0], [2.0]])
    out = jax.vmap(lambda t: m(t, jnp.asarray([1.0, 2.0])))(th)
    assert out.shape == (2, 2)

def test_direct_call_is_logged():
    g = _g()
    sj = json.dumps(fw._make_json_serializable(g.serialize()))
    # B=1 explicit batch: same buffer size, so safe to execute
    out = fw.compute_moments_ffi(sj, jnp.asarray([[1.0]]), 1)
    assert out.shape == (1,)
