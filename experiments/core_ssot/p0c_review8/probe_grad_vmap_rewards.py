"""Review 8: gradient of pmf_and_moments_from_graph under jax.vmap when the
rewards are mapped (the forward route review 7 M1 made work). argv[1]: ffi|pybind,
argv[2]: exact|fd."""
import sys
import numpy as np
from phasic import Graph
import jax, jax.numpy as jnp

route, mode = sys.argv[1], sys.argv[2]
g = Graph(1)
s = g.starting_vertex()
a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
s.add_edge(a, 1.0); a.add_edge(b, [1.0, 0.0]); b.add_edge(c, [0.0, 1.0])
V = g.vertices_length()
model = Graph.pmf_and_moments_from_graph(g, nr_moments=2, use_ffi=(route == "ffi"),
                                         exact_moment_grad=(mode == "exact"))
T = jnp.asarray([1.0, 2.0, 3.0])
R = np.zeros((3, V)); R[:, a.index()] = [1.0, 2.0, 4.0]; R[:, b.index()] = 1.0
R = jnp.asarray(R)
TH = jnp.asarray([[1.5, 0.7], [1.2, 0.9], [0.8, 1.1]])

def loss(th, r):
    p, m = model(th, T, rewards=r)
    return jnp.sum(m * jnp.asarray([1.0, 0.1]))

def run(label, f):
    try:
        print(label, np.round(np.asarray(f()), 8).tolist(), flush=True)
    except Exception as e:
        print(label, "RAISE", type(e).__name__, str(e).splitlines()[0][:250], flush=True)

rows = [np.asarray(jax.grad(loss)(TH[i], R[i])) for i in range(3)]
print("per-row grads (theta_i, r_i):", np.round(np.stack(rows), 8).tolist(), flush=True)
run("vmap grad over (theta, rewards):", lambda: jax.vmap(jax.grad(loss))(TH, R))
rows0 = [np.asarray(jax.grad(loss)(TH[0], R[i])) for i in range(3)]
print("per-row grads (theta_0, r_i):", np.round(np.stack(rows0), 8).tolist(), flush=True)
run("vmap grad over rewards only:", lambda: jax.vmap(lambda r: jax.grad(loss)(TH[0], r))(R))
