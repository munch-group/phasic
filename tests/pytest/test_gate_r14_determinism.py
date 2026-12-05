"""R14 determinism gate (refactor phase 0b; plan
plans-and-findings/core-ssot-p0b-determinism-plan.md §3 item 2, §7 Batch 1).

Before phase 0b the constant-rate elimination and the reward transform ordered
edges by vertex ADDRESS (``arr_c_cmp`` in src/c/phasic.c), so read-outs of
constant models and reward-transformed graphs depended on where the allocator
put each vertex (OI-022, OI-023, OI-015). Phase 0b orders them by vertex index.

Each case builds its model K times in ONE process, with the heap perturbed
before every build (``_heap_perturb``), and requires ONE bit pattern. On the
base build (address order) every non-control case FAILS: that positive control
is recorded in plans-and-findings/core-ssot-p0b-findings.md (macOS and Linux).
Controls (parameterized read-outs, the FFI without rewards) never depended on
addresses and must pass on both builds.

Also here: duplicate edges (OI-138, decision D-9 (b)) raise at the first
read-out whatever their position in the edge list; the continuous reward
transform returns edges ordered by target index; two fresh processes agree;
a reward-transformed cyclic model of 20k vertices runs (SCC search depth).
"""
from __future__ import annotations

import random

import numpy as np
import pytest

import _heap_perturb as hp
from phasic import Graph, with_ipv

K = 12                 # perturbed builds per case
SEEDS = (0, 1)         # harness seeds per case
COAG_N = 14            # acyclic coalescent, 136 vertices
ISLAND_N = 25          # cyclic two-island, 351 vertices
DUP_MSG = "Multiple edges to the same vertex"


# --------------------------------------------------------------------- models

def coag_cb(param, N=COAG_N, discrete=False):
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
        if discrete and out:
            tot = sum(w for _, w in out) * 1.25
            out = [[s, w / tot] for s, w in out]
        return out
    return with_ipv([N] + [0] * (N - 1))(cb)


def island_cb(state):
    a, b = int(state[0]), int(state[1])
    out = []
    if a + b <= 1:
        return out
    if a >= 2: out.append(([a - 1, b], a * (a - 1) / 2 * 1.0))
    if b >= 2: out.append(([a, b - 1], b * (b - 1) / 2 * 0.7))
    if a >= 1: out.append(([a - 1, b + 1], a * 0.31))
    if b >= 1: out.append(([a + 1, b - 1], b * 0.17))
    return out


def coag(dyn=False):
    g = Graph(coag_cb(False))
    if dyn:
        g.dyn_ordering = True
    return g


def island(dyn=False):
    g = Graph(island_cb, ipv=[([ISLAND_N, 0], 1.0)])
    if dyn:
        g.dyn_ordering = True
    return g


def rewards_for(g, integer=False):
    n = g.vertices_length()
    if integer:
        return np.array([(v * 7919) % 4 for v in range(n)], dtype=int)
    return np.array([float((v * 7919) % 13) / 5.0 + 0.1 for v in range(n)])


def edge_walk(g, weights=True):
    out = []
    for i in range(g.vertices_length()):
        v = g.vertex_at(i)
        out.append((tuple(v.state()),
                    tuple((tuple(e.to().state()), float(e.weight()).hex() if weights else None)
                          for e in v.edges())))
    return repr(out)


def ser(g):
    s = g.serialize()
    return repr({k: (np.asarray(v).tobytes() if hasattr(v, "__len__") and not isinstance(v, str) else v)
                 for k, v in sorted(s.items())})


def seeded_sample(g, n=20):
    random.seed(7); np.random.seed(7)
    return g.sample(n)


# ---------------------------------------------------------------------- cases
# name -> fn() that BUILDS its model and returns the read-out to digest.

def _readouts(build):
    def all_():
        g = build()
        r = rewards_for(g)
        return np.concatenate([np.atleast_1d(g.expectation()), np.atleast_1d(g.variance()),
                               np.ravel(g.moments(3)), np.atleast_1d(g.expectation(r)),
                               np.ravel(g.expected_sojourn_time())])
    return all_


def _rt_cont():
    g = coag()
    return g.reward_transform(rewards_for(g))


def _rt_disc():
    g = Graph(coag_cb(False, discrete=True))
    return g.reward_transform_discrete(rewards_for(g, integer=True))


CASES = {
    "const_acyclic": _readouts(lambda: coag()),
    "const_cyclic": _readouts(lambda: island()),
    "const_acyclic_dyn": _readouts(lambda: coag(dyn=True)),
    "const_cyclic_dyn": _readouts(lambda: island(dyn=True)),
    "rt_cont_edge_order": lambda: edge_walk(_rt_cont(), weights=False),
    "rt_cont_weights": lambda: edge_walk(_rt_cont()),
    "rt_cont_serialize": lambda: ser(_rt_cont()),
    "rt_cont_readouts": lambda: np.concatenate([np.atleast_1d(t.expectation()),
                                                [t.pdf(x) for x in (0.5, 1.0, 2.0)]])
                                 if (t := _rt_cont()) is not None else None,
    "rt_cont_sample": lambda: seeded_sample(_rt_cont()),
    "rt_disc_edge_order": lambda: edge_walk(_rt_disc(), weights=False),
    "rt_disc_weights": lambda: edge_walk(_rt_disc()),
    "rt_disc_serialize": lambda: ser(_rt_disc()),
    "rt_disc_readouts": lambda: np.concatenate([np.atleast_1d(t.expectation()),
                                                [t.pdf(j) for j in (1, 2, 5)]])
                                 if (t := _rt_disc()) is not None else None,
    "rt_disc_sample": lambda: seeded_sample(_rt_disc()),
    # N = 22 (276 vertices): at N = 14 only ~4 of 5 seeds showed 2 patterns
    # on the base build (Batch 0.2); with K = 16, 4 of 5 seeds.
    "discretized_expectation_discrete": lambda: (lambda d: d.expectation_discrete(d.rewards))(
        Graph(coag_cb(False, N=22)).discretize(0.1)),
}
K_CASE = {"discretized_expectation_discrete": 32}

CONTROLS = {
    # discretized pdf/cdf at jumps that carry the mass (12-19 for N = 14);
    # one pattern on the base build too (Batch 0.2).
    "discretized_pdf_cdf": lambda: (lambda d: [f(j) for f in (d.pdf, d.cdf) for j in range(12, 20)])(
        coag().discretize(0.1)),
    "param_readouts": lambda: (lambda g: (g.update_weights([0.7]),
                                          np.concatenate([np.atleast_1d(g.expectation()),
                                                          np.atleast_1d(g.variance())]))[1])(
        Graph(coag_cb(True))),
}


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("case", sorted(CASES))
def test_one_bit_pattern(case, seed):
    k = K_CASE.get(case, K)
    pats = hp.patterns(CASES[case], k, seed)
    assert len(set(pats)) == 1, f"{case}: {len(set(pats))} bit patterns in {k} perturbed builds"


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("case", ["const_cyclic"])
def test_one_bit_pattern_mpfr_legacy(case, seed, monkeypatch):
    """The acyclic model is not here: under the legacy MPFR builder it gave
    one pattern on the base build at every size tried (N = 14, 18, 22; Batch
    0.2), so it cannot serve as a positive control. The census covers it."""
    if not _have_mpfr():
        pytest.skip("built without MPFR")
    monkeypatch.setenv("PHASIC_USE_MPFR_LEGACY", "1")
    monkeypatch.setenv("PHASIC_FORCE_MPFR", "1")
    build = coag if case == "const_acyclic" else island

    def fn():
        g = build()
        return np.concatenate([np.atleast_1d(g.expectation()), np.atleast_1d(g.variance())])
    pats = hp.patterns(fn, K, seed)
    assert len(set(pats)) == 1, f"{case} (MPFR legacy): {len(set(pats))} bit patterns"


def _have_mpfr():
    """Force-probe, as tests/pytest/inference/test_d4_conditioning_pin.py:40:
    with PHASIC_FORCE_MPFR=1 the moments-gradient gate declines (empty result)
    only if MPFR is compiled in."""
    import os
    old = os.environ.get("PHASIC_FORCE_MPFR")
    os.environ["PHASIC_FORCE_MPFR"] = "1"
    try:
        g = Graph(1)
        s = g.starting_vertex()
        v2 = g.find_or_create_vertex([2]); v1 = g.find_or_create_vertex([1])
        s.add_edge(v2, 1.0); v2.add_edge(v1, [1.0, 0.5])
        g.update_weights([2.0, 1.0])
        return np.asarray(g._moments_grad_theta(3)).size == 0
    finally:
        if old is None:
            os.environ.pop("PHASIC_FORCE_MPFR", None)
        else:
            os.environ["PHASIC_FORCE_MPFR"] = old


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("case", sorted(CONTROLS))
def test_control_one_bit_pattern(case, seed):
    pats = hp.patterns(CONTROLS[case], K, seed)
    assert len(set(pats)) == 1


# ----------------------------------------------------------- FFI rewarded path

def _ffi_models():
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    g = Graph(coag_cb(True))
    n = g.vertices_length()
    rw = jnp.asarray(rewards_for(g))
    times = jnp.asarray([0.5, 1.0, 2.0])
    m1 = Graph.pmf_and_moments_from_graph(Graph(coag_cb(True)), nr_moments=2, theta_dim=1)
    mv = Graph.pmf_and_moments_from_graph_multivariate(Graph(coag_cb(True)), nr_moments=2,
                                                       theta_dim=1)
    m0 = Graph.pmf_and_moments_from_graph(Graph(coag_cb(True)), nr_moments=2, theta_dim=1)
    th = jnp.asarray([0.7])

    def flat(t):
        return np.concatenate([np.ravel(np.asarray(x)) for x in jax.tree_util.tree_leaves(t)])

    def loss(f):
        def L(t):
            leaves = jax.tree_util.tree_leaves(f(t))
            return sum(jnp.nansum(x) * (1.0 if k == 0 else 1e-3) for k, x in enumerate(leaves))
        return L

    f1 = lambda t: m1(t, times, rewards=rw)
    fv = lambda t: mv(t, times, rewards=jnp.stack([rw, 2 * rw]))
    f0 = lambda t: m0(t, times)
    return {
        "ffi_rw1_forward": lambda: flat(f1(th)),
        "ffi_rw2_forward": lambda: flat(fv(th)),
        "ffi_rw1_fd_grad": lambda: np.asarray(jax.grad(loss(f1))(th)),
        "ffi_rw2_fd_grad": lambda: np.asarray(jax.grad(loss(fv))(th)),
    }, {"ffi_norewards_forward": lambda: flat(f0(th))}


_FFI = {}


def _ffi(name):
    if not _FFI:
        cases, controls = _ffi_models()
        _FFI.update(cases); _FFI.update(controls)
    return _FFI[name]


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("case", ["ffi_rw1_forward", "ffi_rw2_forward",
                                  "ffi_rw1_fd_grad", "ffi_rw2_fd_grad"])
def test_ffi_one_bit_pattern(case, seed):
    pats = hp.patterns(_ffi(case), K, seed)
    assert len(set(pats)) == 1, f"{case}: {len(set(pats))} bit patterns"


@pytest.mark.parametrize("seed", SEEDS)
def test_ffi_control_one_bit_pattern(seed):
    pats = hp.patterns(_ffi("ffi_norewards_forward"), K, seed)
    assert len(set(pats)) == 1


# ------------------------------------------------------------------ structure

def test_continuous_reward_transform_edges_ordered_by_target_index():
    for _ in range(3):
        t = _rt_cont()
        for i in range(t.vertices_length()):
            idx = [e.to().index() for e in t.vertex_at(i).edges()]
            assert idx == sorted(idx), f"vertex {i}: edges not ordered by target index: {idx}"
        # the starting vertex (new index 0) has no in-edges (plan §4.5)
        for i in range(t.vertices_length()):
            assert all(e.to().index() != 0 for e in t.vertex_at(i).edges())


# ---------------------------------------------------- duplicate edges (OI-138)

def _dup_graph(adjacent):
    """5-vertex cyclic graph with A->B listed twice (adjacent or not)."""
    g = Graph(1)
    s = g.starting_vertex()
    A = g.find_or_create_vertex([1]); B = g.find_or_create_vertex([2])
    C = g.find_or_create_vertex([3]); D = g.find_or_create_vertex([4])
    s.add_edge(A, 1.0)
    if adjacent:
        A.add_edge(B, 1.0); A.add_edge(B, 2.0); A.add_edge(C, 0.5)
    else:
        A.add_edge(B, 1.0); A.add_edge(C, 0.5); A.add_edge(B, 2.0)
    B.add_edge(A, 0.7); B.add_edge(D, 1.1)
    C.add_edge(D, 0.9)
    return g


def _dup_callback_graph(adjacent):
    def cb(state):
        x = int(state[0])
        if x == 1:
            return ([[2], 1.0], [[2], 2.0], [[3], 0.5]) if adjacent else \
                   ([[2], 1.0], [[3], 0.5], [[2], 2.0])
        if x == 2:
            return [[[1], 0.7], [[4], 1.1]]
        if x == 3:
            return [[[4], 0.9]]
        return []
    return Graph(cb, ipv=[([1], 1.0)])


@pytest.mark.parametrize("adjacent", [True, False])
@pytest.mark.parametrize("route", ["add_edge", "callback"])
def test_duplicate_edges_raise(route, adjacent):
    g = _dup_graph(adjacent) if route == "add_edge" else _dup_callback_graph(adjacent)
    with pytest.raises(Exception, match=DUP_MSG):
        g.expectation()


# ------------------------------------------------------------ fresh processes

_SNIPPET = r"""
import numpy as np, _heap_perturb as hp, test_gate_r14_determinism as T
g = T.coag(); r = T.rewards_for(g); t = g.reward_transform(r); i = T.island()
print(hp.digest(np.concatenate([np.atleast_1d(g.expectation()), np.atleast_1d(g.variance()),
      np.ravel(g.expected_sojourn_time()), np.atleast_1d(i.expectation()),
      np.atleast_1d(t.expectation()), [t.pdf(1.0)]])) + hp.digest(T.edge_walk(t)) + hp.digest(T.ser(t)))
"""


def test_two_fresh_processes_agree():
    a = hp.subprocess_digest(_SNIPPET)
    b = hp.subprocess_digest(_SNIPPET)
    assert a == b


# ------------------------------------------------------------ scale (review B1)
# The phase 0b implementation review found that index-ordered reward
# transforms made the RECURSIVE Tarjan SCC search (strongconnect2) recurse ~n
# deep and segfault on cyclic models from ~7.9k vertices (two-island N=125),
# inside the typical 20k-60k production range; the gate's 351-vertex models
# could not see it. strongconnect2 is iterative since. This case runs a
# reward-transformed cyclic model of 20,301 vertices through the SCC search,
# the constant elimination and the FFI rewarded forward, in a CHILD process,
# so a regression shows as "died with signal 11", not as a dead test worker.
_SCALE_SNIPPET = """
import numpy as np, jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from phasic import Graph
import test_gate_r14_determinism as T

N = 200   # 20,301 vertices
g = Graph(T.island_cb, ipv=[([N, 0], 1.0)])
r = T.rewards_for(g)
t = g.reward_transform(r)
t.scc_decomposition()
e_rt, e_r = float(t.expectation()), float(g.expectation(r))
assert abs(e_rt - e_r) <= 1e-9 * abs(e_r), (e_rt, e_r)

def island_param(state):
    a, b = int(state[0]), int(state[1])
    out = []
    if a + b <= 1:
        return out
    if a >= 2: out.append(([a - 1, b], [a * (a - 1) / 2, 0.0]))
    if b >= 2: out.append(([a, b - 1], [b * (b - 1) / 2 * 0.7, 0.0]))
    if a >= 1: out.append(([a - 1, b + 1], [0.0, a * 0.31]))
    if b >= 1: out.append(([a + 1, b - 1], [0.0, b * 0.17]))
    return out

gp = Graph(island_param, ipv=[([N, 0], 1.0)])
m = Graph.pmf_and_moments_from_graph(gp, nr_moments=2, theta_dim=2)
rw = jnp.asarray(T.rewards_for(gp))
# small rates and one time keep the uniformization cheap (rate x time);
# the per-theta reward transform and its SCC search run regardless
out = m(jnp.asarray([0.01, 0.01]), jnp.asarray([0.5]), rewards=rw)
leaves = [np.asarray(x) for x in jax.tree_util.tree_leaves(out)]
assert all(np.all(np.isfinite(x)) for x in leaves), leaves
print(g.vertices_length(), repr(e_rt))
"""


def test_large_reward_transformed_cyclic_model():
    line = hp.subprocess_digest(_SCALE_SNIPPET)
    n = int(line.split()[0])
    assert n >= 20000, line
