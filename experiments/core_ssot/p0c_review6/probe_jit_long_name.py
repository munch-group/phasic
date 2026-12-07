"""Review 6, probe: pmf_from_cpp with a model file whose stem is 200 chars.
Prototype library name = user_model_<stem>_<64-hex key>.so (+ '.tmp' while
linking) = 11+200+1+64+3(+4) bytes > 255 (NAME_MAX); base = user_model_<stem>_<8 hex>.so.
usage: python probe_jit_long_name.py"""
import os, tempfile, sys
import numpy as np
import phasic
from phasic import Graph
MODEL = r'''
#include "phasiccpp.h"
phasic::Graph build_model(const double* theta, int n_params) {
    phasic::Graph g(1);
    auto s = g.starting_vertex();
    auto a = g.find_or_create_vertex({1});
    auto b = g.find_or_create_vertex({2});
    s.add_edge(a, 1.0);
    a.add_edge(b, theta[0]);
    return g;
}
'''
d = tempfile.mkdtemp(prefix="longname_")
p = os.path.join(d, "m" * 200 + ".cpp")
open(p, "w").write(MODEL)
print("phasic:", phasic.__file__)
try:
    m = Graph.pmf_from_cpp(p)
    import jax.numpy as jnp
    print("OK pmf:", np.asarray(m(jnp.asarray([2.0]), jnp.asarray([0.5, 1.0]))))
except BaseException as e:
    print("ERROR", type(e).__name__, str(e)[-400:])
