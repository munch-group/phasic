"""Does importing jax (and numpy) before phasic break the FFI calls?
usage: probe_import_order.py ORDER   ORDER = jax_first | jaxnp_first | phasic_first"""
import sys
order = sys.argv[1]
if order == "jax_first":
    import jax
elif order == "jaxnp_first":
    import jax, jax.numpy as jnp
import phasic
from phasic import Graph
import jax, jax.numpy as jnp
print(order, "x64:", jax.config.jax_enable_x64, flush=True)
g = Graph(1); s = g.starting_vertex()
a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2])
s.add_edge(a, 1.0); a.add_edge(b, [1.0])
m = Graph.pmf_from_graph(g)
print("pmf", m(jnp.asarray([2.0]), jnp.asarray([1.0, 2.0])), flush=True)
