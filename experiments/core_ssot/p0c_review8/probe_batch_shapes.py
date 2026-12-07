"""Review 8: batch-shape combinations reaching ComputePmfAndMomentsFfiImpl.
Each case runs in its own process (argv[1]) so a crash is attributable."""
import json, sys
import numpy as np
from phasic import Graph
from phasic import ffi_wrappers as fw
import jax, jax.numpy as jnp

g = Graph(1)
s = g.starting_vertex()
a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
s.add_edge(a, 1.0); a.add_edge(b, [1.0, 0.0]); b.add_edge(c, [0.0, 1.0])
sj = json.dumps(fw._make_json_serializable(g.serialize()))
V = g.vertices_length()
th1 = jnp.asarray([1.5, 0.7])
t1 = jnp.asarray([1.0, 2.0, 3.0])

def show(label, f):
    try:
        out = f()
        out = [np.asarray(x) for x in jax.tree_util.tree_leaves(out)]
        print(label, "->", [x.shape for x in out], [np.round(x, 6).tolist() for x in out], flush=True)
    except Exception as e:
        print(label, "-> RAISE", type(e).__name__, str(e).splitlines()[0][:300], flush=True)

which = sys.argv[1]
pam = lambda th, t, **k: fw.compute_pmf_and_moments_ffi(sj, th, t, 2, **k)
if which == "theta0_times3":
    # direct: theta (0,P) and times (3,n): wrapper declares (3,n); handler
    # batch_size 3, theta not broadcast -> reads theta_data + b*P from an empty buffer
    show("pam theta(0,2) times(3,3)", lambda: pam(jnp.zeros((0, 2)), jnp.tile(t1, (3, 1))))
elif which == "theta3_times0":
    show("pam theta(3,2) times(0,3)", lambda: pam(jnp.tile(th1, (3, 1)), jnp.zeros((0, 3))))
elif which == "pmf_theta0_times3":
    show("pmf theta(0,2) times(3,3)", lambda: fw.compute_pmf_ffi(sj, jnp.zeros((0, 2)), jnp.tile(t1, (3, 1))))
elif which == "vmap_B0":
    show("vmap pam theta B=0", lambda: jax.vmap(lambda th: pam(th, t1))(jnp.zeros((0, 2))))
elif which == "vmap_rewards_B0":
    show("vmap pam rewards B=0", lambda: jax.vmap(lambda r: pam(th1, t1, rewards=r))(jnp.zeros((0, V))))
elif which == "vmap_B1":
    show("vmap pam theta B=1", lambda: jax.vmap(lambda th: pam(th, t1))(th1[None]))
    show("row", lambda: pam(th1, t1))
elif which == "vmap_rewards_B1":
    R = jnp.ones((1, V))
    show("vmap pam rewards B=1", lambda: jax.vmap(lambda r: pam(th1, t1, rewards=r))(R))
    show("row", lambda: pam(th1, t1, rewards=R[0]))
elif which == "vmap_times":
    T = jnp.stack([t1, t1 * 0.5, t1 * 2.0])
    show("vmap pam times B=3", lambda: jax.vmap(lambda t: pam(th1, t))(T))
    show("rows", lambda: [pam(th1, T[i]) for i in range(3)])
elif which == "vmap_times_rewards":
    T = jnp.stack([t1, t1 * 0.5, t1 * 2.0]); R = jnp.ones((3, V)) * jnp.arange(1, 4)[:, None]
    show("vmap pam times+rewards", lambda: jax.vmap(lambda t, r: pam(th1, t, rewards=r))(T, R))
    show("rows", lambda: [pam(th1, T[i], rewards=R[i]) for i in range(3)])
elif which == "nested":
    TH = jnp.tile(th1, (2, 3, 1))
    show("nested vmap theta", lambda: jax.vmap(jax.vmap(lambda th: pam(th, t1)))(TH))
elif which == "nested_theta_rewards":
    TH = jnp.tile(th1, (2, 1)); R = jnp.ones((3, V))
    show("vmap theta outer, rewards inner", lambda: jax.vmap(lambda th: jax.vmap(lambda r: pam(th, t1, rewards=r))(R))(TH))
elif which == "direct_theta_times_vmap_rewards":
    # direct 2-D theta inside vmap over rewards: theta (1,3,P)? -> 3-D refusal
    TH = jnp.tile(th1, (3, 1)); R = jnp.ones((3, V))
    show("vmap rewards over direct 2-D theta", lambda: jax.vmap(lambda r: pam(TH, t1, rewards=r))(R))
elif which == "vmap_theta_direct_times2d":
    TH = jnp.tile(th1, (4, 1)); T = jnp.tile(t1, (4, 1))
    show("vmap theta with direct (4,n) times inside", lambda: jax.vmap(lambda th: pam(th, T))(TH))
elif which == "empty_times_direct_theta":
    TH = jnp.tile(th1, (3, 1))
    show("pam theta(3,2) times(0,)", lambda: pam(TH, jnp.zeros((0,))))
elif which == "theta0_times0_nr0":
    show("pam theta(0,2) times (0,) nr=0", lambda: fw.compute_pmf_and_moments_ffi(sj, jnp.zeros((0,2)), jnp.zeros((0,)), 0))
