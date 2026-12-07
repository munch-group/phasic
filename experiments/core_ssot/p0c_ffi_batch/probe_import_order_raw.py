"""The RAW ffi_wrappers route (no public model built first), by import order.
usage: probe_import_order_raw.py ORDER   ORDER = jax_first | phasic_first"""
import sys, json
if sys.argv[1] == "jax_first":
    import jax, jax.numpy as jnp
from phasic import Graph, ffi_wrappers as fw
import jax, jax.numpy as jnp
import numpy as np
print(sys.argv[1], "x64:", jax.config.jax_enable_x64, flush=True)
g = Graph(1); s = g.starting_vertex()
a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2])
s.add_edge(a, 1.0); a.add_edge(b, [1.0])
sj = json.dumps(fw._make_json_serializable(g.serialize()))
try:
    print("pmf", fw.compute_pmf_ffi(sj, jnp.asarray([2.0]), jnp.asarray([1.0, 2.0])), flush=True)
except Exception as e:
    print("ERROR", type(e).__name__, str(e)[:160], flush=True)
