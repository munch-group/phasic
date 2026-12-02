"""Phase 0b plan, fact refresh on master (read-only measurement; no library change).

Which read-outs are address-dependent TODAY? K instances are built in ONE
process with the heap perturbed between builds (random-size numpy buffers plus
libc malloc blocks in the small size classes a ptd_vertex/ptd_edge uses, kept
alive and partly freed). For each read-out we count distinct bit patterns.
1 = reproducible under perturbation; >1 = address-dependent.

usage: probe_p0b_facts.py [K] [--digest]
  --digest prints one sha1 per key over instance 0 only, for comparing two
  separate processes (fresh-process reproducibility).
"""
import ctypes, ctypes.util, hashlib, os, random, struct, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "tests", "pytest"))
from phasic import Graph, with_ipv  # noqa: E402

K = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 16
DIGEST = "--digest" in sys.argv

libc = ctypes.CDLL(ctypes.util.find_library("c"))
libc.malloc.restype = ctypes.c_void_p
libc.malloc.argtypes = [ctypes.c_size_t]
libc.free.argtypes = [ctypes.c_void_p]
keep_np, keep_c = [], []


def perturb(rng):
    for _ in range(rng.randint(1, 400)):
        keep_np.append(np.empty(rng.randint(1, 5000)))
    for _ in range(rng.randint(50, 2000)):
        keep_c.append(libc.malloc(rng.choice([16, 24, 32, 48, 64, 96])))
    if rng.random() < 0.5 and keep_c:
        n = len(keep_c) // 2
        for p in keep_c[:n]:
            libc.free(p)
        del keep_c[:n]
    if len(keep_np) > 4000:
        del keep_np[: len(keep_np) // 2]


def bits(x):
    a = np.atleast_1d(np.asarray(x, dtype=float)).ravel()
    return hashlib.sha1(b"".join(struct.pack("<d", float(v)) for v in a)).hexdigest()[:16]


def coag_cb(param, N=14):
    def cb(state):
        out = []
        for i in range(state.size):
            for j in range(i, state.size):
                same = int(i == j)
                if same and state[i] < 2:
                    continue
                if not same and (state[i] < 1 or state[j] < 1):
                    continue
                new = state.copy(); new[i] -= 1; new[j] -= 1; new[i + j + 1] += 1
                w = state[i] * (state[j] - same) / (1 + same)
                out.append([new, [w]] if param else [new, float(w) * 0.7])
        return out
    return with_ipv([N] + [0] * (N - 1))(cb)


def island_cb(state):  # cyclic (migration), from review3/probe_determinism.py
    a, b = int(state[0]), int(state[1])
    out = []
    if a + b <= 1:
        return out
    if a >= 2: out.append(([a - 1, b], a * (a - 1) / 2 * 1.0))
    if b >= 2: out.append(([a, b - 1], b * (b - 1) / 2 * 0.7))
    if a >= 1: out.append(([a - 1, b + 1], a * 0.31))
    if b >= 1: out.append(([a + 1, b - 1], b * 0.17))
    return out


def structure(g):
    order = []
    for i in range(g.vertices_length()):
        v = g.vertex_at(i)
        order.append((tuple(v.state()), tuple((tuple(e.to().state()), e.weight().hex() if hasattr(e.weight(), "hex") else repr(e.weight())) for e in v.edges())))
    return hashlib.sha1(repr(order).encode()).hexdigest()[:16]


def edge_order_only(g):
    order = []
    for i in range(g.vertices_length()):
        v = g.vertex_at(i)
        order.append((tuple(v.state()), tuple(tuple(e.to().state()) for e in v.edges())))
    return hashlib.sha1(repr(order).encode()).hexdigest()[:16]


def ser(g):
    s = g.serialize()
    return hashlib.sha1(repr({k: (np.asarray(v).tobytes() if hasattr(v, "__len__") and not isinstance(v, str) else v)
                              for k, v in sorted(s.items())}).encode()).hexdigest()[:16]


res = {}


def add(key, fn):
    try:
        val = fn()
    except Exception as ex:  # record the failure, it is a fact too
        val = "ERR " + type(ex).__name__ + ": " + str(ex)[:60]
    res.setdefault(key, []).append(val)


def ffi_models():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import _fd_golden_cells as C
    out = {}
    for name in ("pam_linear_rw", "multivar", "pam_linear", "dc_exp"):
        out[name] = C.build(name)
    return C, jnp, out


rng = random.Random(1)
C, jnp, FFI = ffi_models()
for k in range(K):
    perturb(rng)
    gc = Graph(coag_cb(False)); nv = gc.vertices_length()
    rew = np.array([float((v * 7919) % 13) / 5.0 + 0.1 for v in range(nv)])
    add("const.expectation", lambda: bits(gc.expectation()))
    add("const.variance", lambda: bits(gc.variance()))
    add("const.moments3", lambda: bits(gc.moments(3)))
    add("const.expectation(rw)", lambda: bits(gc.expectation(rew)))
    add("const.expected_sojourn_time", lambda: bits(gc.expected_sojourn_time()))
    perturb(rng)
    gi = Graph(island_cb, ipv=[([25, 0], 1.0)])
    add("const_cyclic.expectation", lambda: bits(gi.expectation()))
    add("const_cyclic.variance", lambda: bits(gi.variance()))
    perturb(rng)
    gd = Graph(island_cb, ipv=[([25, 0], 1.0)]); gd.dyn_ordering = True
    add("const_cyclic_dyn.expectation", lambda: bits(gd.expectation()))
    perturb(rng)
    rt = gc.reward_transform(rew)
    add("rt.edge_order", lambda: edge_order_only(rt))
    add("rt.structure+weights", lambda: structure(rt))
    add("rt.serialize", lambda: ser(rt))
    add("rt.expectation", lambda: bits(rt.expectation()))
    add("rt.pdf", lambda: bits([rt.pdf(t) for t in (0.5, 1.0, 2.0)]))

    def samp():
        random.seed(7); np.random.seed(7)
        return bits(rt.sample(20))
    add("rt.sample(seeded)", samp)
    perturb(rng)
    dsc = Graph(coag_cb(False)).discretize(0.1)
    add("discretized_const.expectation_discrete(rewards)", lambda: bits(dsc.expectation_discrete(dsc.rewards)))
    add("discretized_const.pdf", lambda: bits([dsc.pdf(j) for j in range(1, 6)]))
    perturb(rng)
    gp = Graph(coag_cb(True)); gp.update_weights([0.7])
    add("param.expectation (control)", lambda: bits(gp.expectation()))
    add("param.variance (control)", lambda: bits(gp.variance()))
    perturb(rng)
    th = jnp.asarray([0.7, 1.3])
    add("ffi.pam_linear_rw forward", lambda: bits(np.concatenate([np.ravel(np.asarray(x)) for x in FFI["pam_linear_rw"](th)])))
    add("ffi.multivar forward", lambda: bits(np.concatenate([np.ravel(np.asarray(x)) for x in FFI["multivar"](th)])))
    add("ffi.pam_linear forward (control)", lambda: bits(np.concatenate([np.ravel(np.asarray(x)) for x in FFI["pam_linear"](th)])))
    if k < 6:  # gradients are slower; fewer instances
        add("ffi.pam_linear_rw grad eager", lambda: bits(C.grad_in_mode("pam_linear_rw", [0.7, 1.3], "eager")))
        add("dc_exp grad eager (OI-132 model)", lambda: bits(C.grad_in_mode("dc_exp", [1.0, 0.5, 1.5, 0.3], "eager")))
        add("dc_exp grad jitvmap (OI-132 model)", lambda: bits(C.grad_in_mode("dc_exp", [1.0, 0.5, 1.5, 0.3], "jitvmap")))

print(f"K={K} coag_vertices={nv} island_vertices={gi.vertices_length()}")
for key, vals in res.items():
    if DIGEST:
        print(f"  {key:52s} {vals[0]}")
    else:
        errs = [v for v in vals if str(v).startswith("ERR")]
        print(f"  {key:52s} distinct {len(set(vals))} of {len(vals)}" + (f"  [{errs[0]}]" if errs else ""))
