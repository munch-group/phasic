"""Phase 0b numeric census (plan core-ssot-p0b-determinism-plan.md §7 Batch 0.4).

Run once per side, each in its own environment and with PHASIC_SOURCE_DIR
set to that side's worktree (the JIT routes compile phasic.c from there):

    PHASIC_SOURCE_DIR=<tree> <tree>/.pixi/envs/default/bin/python census.py \
        --out <json> [--k 8] [--only CELL ...] [--list]

For every corpus cell and read-out it records:
- ``value``: the read-out of one instance (floats as hex; text as sha1 plus
  the text itself when short);
- ``calls``: entries into the four R14 functions while computing it
  (de-risk instrumentation ``ptd_dbg_r14_calls``; None when the symbol is
  absent), measured on a FRESH model, so a cached tape cannot hide a call;
- ``patterns`` / ``spread``: over K heap-perturbed instances, the number of
  bit patterns and the per-element max-min (rule (i) and the bound (iii));
- structural extras: constant tape length (``_dbg_r14_tape_length``),
  parameterized tape bytes (``_save_param_compute_graph``), reward-transform
  vertex set / edge multiset / per-edge weights.

``census_compare.py`` classifies base against prototype.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import hashlib
import json
import os
import random
import sys
import tempfile
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.environ.get("PHASIC_SOURCE_DIR") or os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
sys.path.insert(0, os.path.join(TREE, "tests", "pytest"))
# the harness comes from the tree this script lives in (the base tree has none)
sys.path.append(os.path.join(HERE, "..", "..", "..", "tests", "pytest"))

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

import _heap_perturb as hp  # noqa: E402
import _fd_golden_cells as FC  # noqa: E402
from phasic import Graph, with_ipv  # noqa: E402
from phasic import phasic_pybind  # noqa: E402

# ------------------------------------------------------------ instrumentation
try:
    _LIB = ctypes.CDLL(phasic_pybind.__file__)
    _CALLS = (ctypes.c_long * 4).in_dll(_LIB, "ptd_dbg_r14_calls")
except (OSError, ValueError):
    _CALLS = None


def calls_now():
    return None if _CALLS is None else [int(_CALLS[i]) for i in range(4)]


# --------------------------------------------------------------------- models
TIMES = [0.5, 1.0, 2.0]


def coag_cb(param, N, discrete=False, two=False):
    """Kingman-type coalescent of N lineages with merger classes (acyclic).
    param: [w] coefficient (theta_dim 1) or two=True: [w, 0]/[0, w] split."""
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
                if param:
                    out.append([new, ([w, 0.0] if same else [0.0, w]) if two else [w]])
                else:
                    out.append([new, float(w) * 0.7])
        if discrete and out:
            tot = sum(w for _, w in out) * 1.25
            out = [[s, w / tot] for s, w in out]
        return out
    return with_ipv([N] + [0] * (N - 1))(cb)


def island_cb_const(state):
    a, b = int(state[0]), int(state[1])
    out = []
    if a + b <= 1:
        return out
    if a >= 2: out.append(([a - 1, b], a * (a - 1) / 2 * 1.0))
    if b >= 2: out.append(([a, b - 1], b * (b - 1) / 2 * 0.7))
    if a >= 1: out.append(([a - 1, b + 1], a * 0.31))
    if b >= 1: out.append(([a + 1, b - 1], b * 0.17))
    return out


def island_cb_param(state):
    a, b = int(state[0]), int(state[1])
    out = []
    if a + b <= 1:
        return out
    if a >= 2: out.append(([a - 1, b], [a * (a - 1) / 2, 0.0]))
    if b >= 2: out.append(([a, b - 1], [b * (b - 1) / 2 * 0.7, 0.0]))
    if a >= 1: out.append(([a - 1, b + 1], [0.0, a]))
    if b >= 1: out.append(([a + 1, b - 1], [0.0, b * 0.5]))
    return out


def coag(N=10, dyn=False):
    g = Graph(coag_cb(False, N))
    if dyn:
        g.dyn_ordering = True
    return g


def island(N=12, dyn=False):
    g = Graph(island_cb_const, ipv=[([N, 0], 1.0)])
    if dyn:
        g.dyn_ordering = True
    return g


def rew(g, seed=0, integer=False):
    n = g.vertices_length()
    if integer:
        return np.array([(v * 7919 + seed) % 4 for v in range(n)], dtype=int)
    return np.array([float((v * 7919 + 31 * seed) % 13) / 5.0 + 0.1 for v in range(n)])


def ser(g):
    s = g.serialize()
    return repr({k: (np.asarray(v).tobytes().hex() if hasattr(v, "__len__") and not isinstance(v, str) else v)
                 for k, v in sorted(s.items())})


def edge_list(g):
    """[(from_state, to_state, weight_hex)] in the graph's own edge order."""
    out = []
    for i in range(g.vertices_length()):
        v = g.vertex_at(i)
        for e in v.edges():
            out.append((tuple(int(x) for x in v.state()), tuple(int(x) for x in e.to().state()),
                        float(e.weight()).hex()))
    return out


def rt_struct(g):
    el = edge_list(g)
    verts = sorted({tuple(int(x) for x in g.vertex_at(i).state()) for i in range(g.vertices_length())})
    return {"order": hashlib.sha1(repr([(a, b) for a, b, _ in el]).encode()).hexdigest(),
            "vertex_set": hashlib.sha1(repr(verts).encode()).hexdigest(),
            "edge_multiset": hashlib.sha1(repr(sorted((a, b) for a, b, _ in el)).encode()).hexdigest(),
            "weights": sorted([[repr(a), repr(b), w] for a, b, w in el])}


def seeded(fn):
    random.seed(7); np.random.seed(7)
    return fn()


@contextlib.contextmanager
def env(**kw):
    old = {k: os.environ.get(k) for k in kw}
    os.environ.update({k: str(v) for k, v in kw.items()})
    try:
        yield
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def flat(t):
    return np.concatenate([np.ravel(np.asarray(x, dtype=np.float64)) for x in jax.tree_util.tree_leaves(t)])


def loss_of(f):
    def L(t):
        leaves = jax.tree_util.tree_leaves(f(t))
        return sum(jnp.nansum(x) * (1.0 if k == 0 else 1e-3) for k, x in enumerate(leaves))
    return L


# ---------------------------------------------------------------------- cells
# Each cell: axes + readouts. A readout is (kind, build, read, amplified):
#   build() -> model (called fresh for every instance unless the cell is
#   'shared', for FFI models whose per-call work re-allocates anyway);
#   read(model) -> value; kind in {"num", "text", "rt", "tape", "ptape", "raises"}.
CELLS = {}


def cell(name, axes, shared=False):
    def deco(fn):
        CELLS[name] = {"axes": axes, "readouts": fn, "shared": shared}
        return fn
    return deco


def R(kind, build, read, amplified=False):
    return {"kind": kind, "build": build, "read": read, "amplified": amplified}


def _const_readouts(build, with_rewards=True):
    d = {
        "expectation": R("num", build, lambda g: g.expectation()),
        "variance": R("num", build, lambda g: g.variance()),
        "moments1-4": R("num", build, lambda g: np.concatenate([np.ravel(g.moments(k)) for k in (1, 2, 3, 4)])),
        "expected_sojourn_time": R("num", build, lambda g: g.expected_sojourn_time()),
        "pdf": R("num", build, lambda g: [g.pdf(t) for t in TIMES]),
        "cdf": R("num", build, lambda g: [g.cdf(t) for t in TIMES]),
        "sample_seeded": R("num", build, lambda g: seeded(lambda: g.sample(20))),
        "serialize": R("text", build, lambda g: ser(g)),
        "tape_length": R("tape", build, lambda g: g._dbg_r14_tape_length()),
    }
    if with_rewards:
        d.update({
            "expectation(r)": R("num", build, lambda g: g.expectation(rew(g))),
            "variance(r)": R("num", build, lambda g: g.variance(rew(g))),
            "moments2(r)": R("num", build, lambda g: g.moments(2, rew(g))),
            "covariance(r1,r2)": R("num", build, lambda g: g.covariance(rew(g, 0), rew(g, 1))),
        })
    return d


cell("C01 const/cont/none+1D+2D/plain acyclic", dict(w="constant", k="continuous", r="none,1D,2D", x="none", s="plain"))(
    lambda: _const_readouts(lambda: coag(10)))
cell("C02 const/cont/none+1D+2D/plain cyclic", dict(w="constant", k="continuous", r="none,1D,2D", x="none", s="plain"))(
    lambda: _const_readouts(lambda: island(12)))
cell("C03 const/cont/dyn_ordering acyclic", dict(w="constant", k="continuous", r="none,1D", x="none", s="plain-dyn"))(
    lambda: _const_readouts(lambda: coag(10, dyn=True)))
cell("C04 const/cont/dyn_ordering cyclic", dict(w="constant", k="continuous", r="none,1D", x="none", s="plain-dyn"))(
    lambda: _const_readouts(lambda: island(12, dyn=True)))


def _rt_cont(build):
    def b():
        g = build()
        return g.reward_transform(rew(g))
    return {
        "rt.structure": R("rt", b, lambda t: rt_struct(t)),
        "rt.serialize": R("text", b, lambda t: ser(t)),
        "rt.expectation": R("num", b, lambda t: t.expectation()),
        "rt.variance": R("num", b, lambda t: t.variance()),
        "rt.pdf": R("num", b, lambda t: [t.pdf(x) for x in TIMES]),
        "rt.sample_seeded": R("num", b, lambda t: seeded(lambda: t.sample(20))),
    }


cell("C05 const/cont/1D reward_transform acyclic", dict(w="constant", k="continuous", r="1D", x="none", s="plain"))(
    lambda: _rt_cont(lambda: coag(10)))
cell("C06 const/cont/1D reward_transform cyclic", dict(w="constant", k="continuous", r="1D", x="none", s="plain"))(
    lambda: _rt_cont(lambda: island(12)))


def _ssot_scc():
    b = lambda: island(32)  # 560 vertices: >= 512, the parallel-sojourn threshold
    return {"expected_sojourn_time(HIERAR=1)": R("num", b, lambda g: _with_hierar(g.expected_sojourn_time)),
            "expectation(HIERAR=1)": R("num", b, lambda g: _with_hierar(g.expectation))}


def _with_hierar(fn):
    with env(PHASIC_HIERAR_ELIMINATION="1"):
        return fn()


cell("C07 const/cont/none/SCC env (parallel sojourn)", dict(w="constant", k="continuous", r="none", x="none", s="SCC"))(_ssot_scc)


def _mpfr(legacy):
    kw = dict(PHASIC_FORCE_MPFR="1")
    if legacy:
        kw["PHASIC_USE_MPFR_LEGACY"] = "1"

    def rd(f):
        def r(g):
            with env(**kw):
                return f(g)
        return r
    out = {}
    for nm, b in (("acyclic", lambda: coag(10)), ("cyclic", lambda: island(12))):
        out[f"{nm}.expectation"] = R("num", b, rd(lambda g: g.expectation()))
        out[f"{nm}.variance"] = R("num", b, rd(lambda g: g.variance()))
        out[f"{nm}.expectation(r)"] = R("num", b, rd(lambda g: g.expectation(rew(g))))
    return out


cell("C08 const/cont/MPFR-A (forced)", dict(w="constant", k="continuous", r="none,1D", x="none", s="plain-mpfrA"))(
    lambda: _mpfr(False))
cell("C09 const/cont/MPFR legacy (forced)", dict(w="constant", k="continuous", r="none,1D", x="none", s="plain-mpfr-legacy"))(
    lambda: _mpfr(True))


def _dph():
    b = lambda: Graph(coag_cb(False, 10, discrete=True))

    def b_rt():
        g = b()
        return g.reward_transform_discrete(rew(g, integer=True))
    return {
        "pdf_discrete": R("num", b, lambda g: [g.pdf_discrete(j) for j in range(1, 16)]),
        "expectation_discrete(r)": R("num", b, lambda g: g.expectation_discrete(rew(g))),
        "variance_discrete(r)": R("num", b, lambda g: g.variance_discrete(rew(g))),
        "expectation": R("num", b, lambda g: g.expectation()),
        "tape_length": R("tape", b, lambda g: g._dbg_r14_tape_length()),
        "rtd.structure": R("rt", b_rt, lambda t: rt_struct(t)),
        "rtd.serialize": R("text", b_rt, lambda t: ser(t)),
        "rtd.pdf_discrete": R("num", b_rt, lambda t: [t.pdf_discrete(j) for j in range(1, 30)]),
        "rtd.expectation": R("num", b_rt, lambda t: t.expectation()),
        "rtd.sample_seeded": R("num", b_rt, lambda t: seeded(lambda: t.sample(20))),
    }


cell("C10 const/native DPH/none+1D/plain", dict(w="constant", k="native DPH", r="none,1D", x="none", s="plain"))(_dph)


def _wasdph():
    b = lambda: coag(10).discretize(0.1)
    return {
        "expectation_discrete(rewards)": R("num", b, lambda d: d.expectation_discrete(d.rewards)),
        "variance_discrete(rewards)": R("num", b, lambda d: d.variance_discrete(d.rewards)),
        "pdf": R("num", b, lambda d: [d.pdf(j) for j in range(8, 20)]),
        "cdf": R("num", b, lambda d: [d.cdf(j) for j in range(8, 20)]),
        "serialize": R("text", b, lambda d: ser(d)),
        "tape_length": R("tape", b, lambda d: d._dbg_r14_tape_length()),
    }


cell("C11 const/was_dph/aux rewards/plain", dict(w="constant", k="was_dph", r="1D(aux)", x="none", s="plain"))(_wasdph)


# ---- parameterized (graph-level read-outs) --------------------------------
def _param_graph(two=True):
    g = Graph(coag_cb(True, 10, two=two))
    return g


def _param_readouts():
    def b():
        g = _param_graph(); g.update_weights([0.7, 1.3]); return g

    def b_ptape():
        g = _param_graph(); g.update_weights([0.7, 1.3]); g.expectation(); return g

    def b_isl():
        g = Graph(island_cb_param, ipv=[([12, 0], 1.0)]); g.update_weights([1.0, 0.4]); return g

    def ptape(g):
        fd, p = tempfile.mkstemp(suffix=".pcg"); os.close(fd)
        try:
            g._save_param_compute_graph(p)
            return open(p, "rb").read()
        finally:
            os.unlink(p)
    return {
        "expectation": R("num", b, lambda g: g.expectation()),
        "variance": R("num", b, lambda g: g.variance()),
        "expectation(r)": R("num", b, lambda g: g.expectation(rew(g))),
        "expected_sojourn_time": R("num", b, lambda g: g.expected_sojourn_time()),
        "pdf": R("num", b, lambda g: [g.pdf(t) for t in TIMES]),
        "param_tape_bytes": R("ptape", b_ptape, ptape),
        "cyclic.expectation": R("num", b_isl, lambda g: g.expectation()),
        "cyclic.variance": R("num", b_isl, lambda g: g.variance()),
        "cyclic.param_tape_bytes": R("ptape", lambda: (lambda g: (g.expectation(), g)[1])(b_isl()), ptape),
        "cyclic.expectation(HIERAR=1)": R("num", b_isl, lambda g: _with_hierar(g.expectation)),
    }


cell("P01 linear/cont/none,1D/plain+SCC graph read-outs", dict(w="linear", k="continuous", r="none,1D", x="none", s="plain,SCC"))(
    _param_readouts)


# ---- FFI / JAX leaves ------------------------------------------------------
def _ffi_cell(name, theta):
    """The FD-golden cell ``name`` (tests/pytest/_fd_golden_cells.py)."""
    def readouts():
        th = jnp.asarray(theta, dtype=jnp.float64)
        return {
            "forward": R("num", lambda: FC.build(name), lambda f: flat(f(th))),
            "fd_grad_eager": R("num", lambda: FC.build(name), lambda f: np.asarray(jax.grad(loss_of(f))(th)),
                               amplified=True),
        }
    return readouts


FFI_CELLS = [
    ("F01", "pfg_linear", [0.7, 1.3], dict(w="linear", k="continuous", r="none", x="none", s="plain")),
    ("F02", "pfg_log", [0.7, 1.3], dict(w="log", k="continuous", r="none", x="none", s="plain")),
    ("F03", "pfg_formula", [0.7, 1.3], dict(w="formula", k="continuous", r="none", x="none", s="plain")),
    ("F04", "pfg_callback", [0.7, 1.3], dict(w="callback", k="continuous", r="none", x="none", s="plain")),
    ("F05", "pfg_dph", [0.3, 0.4], dict(w="linear", k="native DPH", r="none", x="none", s="plain")),
    ("F06", "pfg_wasdph", [0.7, 1.3, 0.9], dict(w="linear", k="was_dph", r="none", x="none", s="plain")),
    ("F07", "pam_linear", [0.7, 1.3], dict(w="linear", k="continuous", r="none", x="none", s="plain")),
    ("F08", "pam_linear_ffi", [0.7, 1.3], dict(w="linear", k="continuous", r="none", x="none", s="plain")),
    ("F09", "pam_formula", [0.7, 1.3], dict(w="formula", k="continuous", r="none", x="none", s="plain")),
    ("F10", "pam_log", [0.7, 1.3], dict(w="log", k="continuous", r="none", x="none", s="plain")),
    ("F11", "pam_linear_rw", [0.7, 1.3], dict(w="linear", k="continuous", r="1D", x="none", s="plain")),
    ("F12", "cdf_zero", [0.7, 1.3], dict(w="linear", k="continuous", r="1D", x="none", s="plain")),
    ("F13", "multivar", [0.7, 1.3], dict(w="linear", k="continuous", r="2D", x="none", s="plain")),
    ("F14", "mfg", [0.7, 1.3], dict(w="linear", k="continuous", r="none", x="none", s="JIT moments_from_graph")),
    ("F15", "cpp", [0.7, 1.3], dict(w="linear", k="continuous", r="none", x="none", s="JIT pmf_from_cpp")),
    ("F16", "rvp_linear", [0.7, 1.3], dict(w="linear", k="continuous", r="1D", x="none", s="plain")),
    ("F17", "jix", [1.0, 0.5], dict(w="linear", k="joint", r="n/a", x="none", s="plain")),
    ("F18", "dc_noexp", [1.0, 0.5, 1.5, 0.3], dict(w="linear", k="epoch", r="n/a", x="none", s="plain")),
    ("F19", "dc_exp", [1.0, 0.5, 1.5, 0.3], dict(w="linear", k="epoch", r="n/a", x="exposure", s="plain")),
    ("F20", "dc_efg", [1.0, 0.5, 1.5, 0.3], dict(w="linear", k="epoch", r="n/a", x="none", s="plain")),
    ("F21", "dcjp", [1.0, 0.5, 1.5, 0.3], dict(w="linear", k="epoch", r="n/a", x="none", s="plain")),
]
for cid, nm, th, ax in FFI_CELLS:
    cell(f"{cid} FD cell {nm}", ax, shared=True)(_ffi_cell(nm, th))


def _ffi_big(mode, rewards):
    """Larger FFI models (coalescent, 43 v) with 1-D / 2-D rewards; mode in
    linear / formula / callback / log; discrete for the native-DPH variant."""
    def readouts():
        th = jnp.asarray([0.7, 1.3])
        times = jnp.asarray(TIMES)

        def g():
            gg = Graph(coag_cb(True, 10, two=True))
            if mode == "formula":
                gg.weight_formula = "c0*t0 + c1*t1"
            elif mode == "callback":
                gg.weight_callback = lambda t, c: c[0] * t[0] + c[1] * t[1]
            return gg
        n = g().vertices_length()
        r1 = jnp.asarray(rew_n(n, 0)); r2 = jnp.stack([r1, jnp.asarray(rew_n(n, 1))])

        def build():
            if rewards == "2D":
                m = Graph.pmf_and_moments_from_graph_multivariate(g(), nr_moments=2, theta_dim=2)
                return lambda t: m(t, times, rewards=r2)
            m = Graph.pmf_and_moments_from_graph(g(), nr_moments=2, theta_dim=2)
            if rewards == "1D":
                return lambda t: m(t, times, rewards=r1)
            return lambda t: m(t, times)
        return {"forward": R("num", build, lambda f: flat(f(th))),
                "fd_grad_eager": R("num", build, lambda f: np.asarray(jax.grad(loss_of(f))(th)), amplified=True)}
    return readouts


def rew_n(n, seed):
    return np.array([float((v * 7919 + 31 * seed) % 13) / 5.0 + 0.1 for v in range(n)])


for mode in ("linear", "formula", "callback"):
    for rr in ("none", "1D", "2D"):
        cell(f"B-{mode}-{rr} pam coalescent 43v", dict(w=mode, k="continuous", r=rr, x="none", s="plain"),
             shared=True)(_ffi_big(mode, rr))


def _ffi_dph_rw():
    def readouts():
        th = jnp.asarray([0.3, 0.4])
        jumps = jnp.asarray([2.0, 3.0, 5.0])
        irew = jnp.asarray([1.0, 2.0, 1.0, 0.0])

        def build():
            m = Graph.pmf_and_moments_from_graph(FC.beside(), nr_moments=2, discrete=True, theta_dim=2)
            return lambda t: m(t, jumps, irew)
        return {"forward": R("num", build, lambda f: flat(f(th))),
                "fd_grad_eager": R("num", build, lambda f: np.asarray(jax.grad(loss_of(f))(th)), amplified=True)}
    return readouts


cell("F22 pam native DPH + 1D integer rewards", dict(w="linear", k="native DPH", r="1D", x="none", s="plain"),
     shared=True)(_ffi_dph_rw())


def _small_cell(make):
    """make() -> f(theta) built on tests/pytest/_fd_golden_cells.beside()."""
    def readouts():
        th = jnp.asarray([0.7, 1.3])
        return {"forward": R("num", make, lambda f: flat(f(th))),
                "fd_grad_eager": R("num", make, lambda f: np.asarray(jax.grad(loss_of(f))(th)), amplified=True)}
    return readouts


def _pam_log_rw():
    m = Graph.pmf_and_moments_from_graph(FC.beside("log"), nr_moments=2, theta_dim=2)
    return lambda t: m(t, jnp.asarray(FC.TIMES), rewards=jnp.asarray(FC.REWARDS))


def _pam_log_rw2():
    m = Graph.pmf_and_moments_from_graph_multivariate(FC.beside("log"), nr_moments=2, theta_dim=2)
    rw = jnp.asarray(FC.REWARDS)
    return lambda t: m(t, jnp.asarray(FC.TIMES), rewards=jnp.stack([rw, 2 * rw]))


def _pfg_dph_mode(mode):
    def make():
        m = Graph.pmf_from_graph(FC.beside(mode), discrete=True, theta_dim=2)
        return lambda t: m(t * 0.3, jnp.asarray(FC.JUMPS))
    return make


def _pfg_wasdph_mode(mode):
    def make():
        m = Graph.pmf_from_graph(FC.beside(mode).discretize(1.0), discrete=True, theta_dim=3)
        return lambda t: m(jnp.concatenate([t, jnp.asarray([0.9])]), jnp.asarray([1.0, 2.0, 4.0]))
    return make


cell("F27 pfg formula was_dph", dict(w="formula", k="was_dph", r="none", x="none", s="plain"), shared=True)(
    _small_cell(_pfg_wasdph_mode("formula")))
cell("F28 pfg callback was_dph", dict(w="callback", k="was_dph", r="none", x="none", s="plain"), shared=True)(
    _small_cell(_pfg_wasdph_mode("callback")))
cell("F23 pam log + 1D rewards", dict(w="log", k="continuous", r="1D", x="none", s="plain"), shared=True)(
    _small_cell(_pam_log_rw))
cell("F24 multivariate log + 2D rewards", dict(w="log", k="continuous", r="2D", x="none", s="plain"), shared=True)(
    _small_cell(_pam_log_rw2))
cell("F25 pfg formula native DPH", dict(w="formula", k="native DPH", r="none", x="none", s="plain"), shared=True)(
    _small_cell(_pfg_dph_mode("formula")))
cell("F26 pfg callback native DPH", dict(w="callback", k="native DPH", r="none", x="none", s="plain"), shared=True)(
    _small_cell(_pfg_dph_mode("callback")))


# ---- SVGD fit, 1-D rewards, fixed step schedule ----------------------------
def _svgd():
    def build():
        return None

    def read(_):
        g = Graph(coag_cb(True, 6, two=False))
        n = g.vertices_length()
        r = rew_n(n, 0)
        # data from sample(rewards=...) (scales waiting times; no reward
        # transform), so the DATA are the same on both builds
        g2 = Graph(coag_cb(False, 6))
        random.seed(3); np.random.seed(3)
        data = np.asarray(g2.sample(200, rewards=r))
        from phasic.svgd import GaussPrior
        # fixed, manually set step size (CLAUDE.md)
        s = g.svgd(data, rewards=r, n_particles=12, n_iterations=25, learning_rate=0.01,
                   prior=GaussPrior(mean=2.0, std=2.0, lower=0.0), seed=11, progress=False,
                   verbose=False)
        return np.concatenate([np.ravel(np.asarray(s.particles)), np.ravel(np.asarray(s.theta_mean))])
    return {"particles+mean": R("num", build, read, amplified=True)}


cell("S01 svgd 1-D rewards (fixed lr)", dict(w="linear", k="continuous", r="1D", x="none", s="plain"))(_svgd)


# ---- OI-138 duplicate-edge graphs -----------------------------------------
def _dup(adjacent, route, dyn):
    def b():
        if route == "add_edge":
            g = Graph(1)
            s = g.starting_vertex()
            A = g.find_or_create_vertex([1]); B = g.find_or_create_vertex([2])
            C = g.find_or_create_vertex([3]); D = g.find_or_create_vertex([4])
            s.add_edge(A, 1.0)
            if adjacent:
                A.add_edge(B, 1.0); A.add_edge(B, 2.0); A.add_edge(C, 0.5)
            else:
                A.add_edge(B, 1.0); A.add_edge(C, 0.5); A.add_edge(B, 2.0)
            B.add_edge(A, 0.7); B.add_edge(D, 1.1); C.add_edge(D, 0.9)
        else:
            def cb(state):
                x = int(state[0])
                if x == 1:
                    return ([[2], 1.0], [[2], 2.0], [[3], 0.5]) if adjacent else ([[2], 1.0], [[3], 0.5], [[2], 2.0])
                if x == 2:
                    return [[[1], 0.7], [[4], 1.1]]
                if x == 3:
                    return [[[4], 0.9]]
                return []
            g = Graph(cb, ipv=[([1], 1.0)])
        if dyn:
            g.dyn_ordering = True
        return g
    return R("raises", b, lambda g: g.expectation())


def _dups():
    return {f"{route}.{'adjacent' if a else 'nonadjacent'}{'.dyn' if d else ''}": _dup(a, route, d)
            for route in ("add_edge", "callback") for a in (True, False) for d in (False, True)}


cell("D01 OI-138 duplicate edges (5-vertex cyclic)", dict(w="constant", k="continuous", r="none", x="none", s="plain"))(_dups)


# ------------------------------------------------------------------- driver
def encode(kind, v):
    if kind in ("num",):
        a = np.atleast_1d(np.asarray(v, dtype=np.float64)).ravel()
        return {"hex": [float(x).hex() for x in a]}
    if kind == "text":
        return {"sha1": hashlib.sha1(v.encode()).hexdigest(), "len": len(v)}
    if kind == "ptape":
        return {"sha1": hashlib.sha1(v).hexdigest(), "len": len(v)}
    if kind == "tape":
        return {"value": int(v)}
    if kind == "rt":
        return v
    raise KeyError(kind)


def digest_of(kind, v):
    e = encode(kind, v)
    return hashlib.sha1(json.dumps(e, sort_keys=True).encode()).hexdigest()[:16]


def run_readout(rd, k, seed, shared_model):
    kind = rd["kind"]
    out = {"kind": kind, "amplified": rd["amplified"]}
    if kind == "raises":
        try:
            g = rd["build"]()
            v = rd["read"](g)
            out["result"] = {"hex": [float(x).hex() for x in np.atleast_1d(np.asarray(v, dtype=np.float64))]}
        except Exception as ex:  # noqa: BLE001
            out["result"] = {"raises": type(ex).__name__ + ": " + str(ex).splitlines()[0][:160]}
        return out
    # count calls over build AND read (a reward transform runs in the build)
    c0 = calls_now()
    model = shared_model if shared_model is not None else rd["build"]()
    v = rd["read"](model)
    c1 = calls_now()
    out["calls"] = None if c0 is None else [b - a for a, b in zip(c0, c1)]
    out["value"] = encode(kind, v)
    if k > 0 and kind in ("num", "text", "ptape", "tape", "rt"):
        vals = []
        state = hp.PerturbState(seed)
        try:
            for _ in range(k):
                hp.perturb(state)
                m = shared_model if shared_model is not None else rd["build"]()
                vals.append(rd["read"](m))
        finally:
            state.release()
        out["patterns"] = len({digest_of(kind, x) for x in vals})
        if kind == "num":
            arr = np.array([np.atleast_1d(np.asarray(x, dtype=np.float64)).ravel() for x in vals])
            with np.errstate(invalid="ignore"):
                out["spread"] = [float(x).hex() for x in (np.nanmax(arr, 0) - np.nanmin(arr, 0))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for n, c in CELLS.items():
            print(n, c["axes"])
        return
    res = {"meta": {"tree": TREE, "instrumented": _CALLS is not None, "k": a.k,
                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}, "cells": {}}
    for name, c in CELLS.items():
        if a.only and not any(name.startswith(o) for o in a.only):
            continue
        t0 = time.time()
        entry = {"axes": c["axes"], "readouts": {}}
        try:
            rds = c["readouts"]()
        except Exception:  # noqa: BLE001
            entry["error"] = traceback.format_exc()[-1500:]
            res["cells"][name] = entry
            print(f"{name}: CELL ERROR", flush=True)
            continue
        shared = {}
        for rn, rd in rds.items():
            try:
                sm = None
                if c["shared"]:
                    key = id(rd["build"])
                    if key not in shared:
                        shared[key] = rd["build"]()
                    sm = shared[key]
                entry["readouts"][rn] = run_readout(rd, a.k, a.seed, sm)
            except Exception:  # noqa: BLE001
                entry["readouts"][rn] = {"error": traceback.format_exc()[-1500:]}
        res["cells"][name] = entry
        print(f"{name}: {len(entry['readouts'])} readouts, {time.time() - t0:.1f}s", flush=True)
        if a.out:
            json.dump(res, open(a.out, "w"), indent=1)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
