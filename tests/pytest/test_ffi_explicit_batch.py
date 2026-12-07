"""Refactor phase 0c, decision D-11: a DIRECT batched call into the FFI
wrappers (a 2-D theta, or another operand with a leading batch axis,
outside jax.vmap) returns one row per batch element.

Before D-11 six wrappers declared an unbatched output while their C++
handlers wrote one row per theta row, past the buffer's end: one returned
row, sometimes a segfault (evidence:
experiments/core_ssot/p0c_ffi_batch/FINDINGS.md on plan/p0c-core-fixes).
Never run this file against an install without D-11 inside a test
process: the direct calls can segfault it.

Every direct batched result is compared BITWISE with jax.vmap of the 1-D
call and with stacking the unbatched calls row by row.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

import phasic  # noqa: F401  (configures JAX, x64, before jax is used)
from phasic import Graph
from phasic import ffi_wrappers as fw
import jax
import jax.numpy as jnp

from _gate_backend import requires_ffi  # noqa: E402

pytestmark = [requires_ffi]

BATCHES = (1, 2, 64)


# ---------------------------------------------------------------- graphs

def _cont_graph():
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1])
    b = g.find_or_create_vertex([2])
    c = g.find_or_create_vertex([3])
    s.add_edge(a, 1.0)
    a.add_edge(b, [1.0, 0.0])
    b.add_edge(c, [0.0, 1.0])
    return g, np.array([2.0, 3.0])


def _disc_graph():
    # native DPH: every row sums to at most 1 at theta = [1, 1]
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1])
    b = g.find_or_create_vertex([2])
    c = g.find_or_create_vertex([3])
    s.add_edge(a, 1.0)
    a.add_edge(b, [0.3, 0.0])
    a.add_edge(c, [0.0, 0.2])
    b.add_edge(c, [0.5, 0.0])
    g.is_discrete = True
    return g, np.array([1.0, 1.0])


GRAPHS = {"cont": _cont_graph, "disc": _disc_graph}


def _setup(kind):
    g, theta1 = GRAPHS[kind]()
    sj = json.dumps(fw._make_json_serializable(g.serialize()))
    return g, sj, theta1


def _thetas(theta1, B):
    # distinct rows, all inside the valid region (discrete rows stay <= 1)
    return jnp.asarray(np.stack([theta1 * (1.0 - 0.005 * i) for i in range(B)]))


def _assert_bitwise(direct, reference):
    d_leaves = jax.tree_util.tree_leaves(direct)
    r_leaves = jax.tree_util.tree_leaves(reference)
    assert len(d_leaves) == len(r_leaves)
    for d, r in zip(d_leaves, r_leaves):
        d = np.asarray(d)
        r = np.asarray(r)
        assert d.shape == r.shape, (d.shape, r.shape)
        assert d.dtype == r.dtype
        np.testing.assert_array_equal(d, r)


def _stack_rows(f, TH):
    rows = [f(TH[i]) for i in range(TH.shape[0])]
    return jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *rows)


# ------------------------------------------------- per-wrapper call makers

TIMES1 = jnp.asarray([1.0, 2.0, 3.0])


def _route(name, kind, sj, g):
    """(f, row_shape): f(theta) for theta 1-D or 2-D."""
    disc = kind == "disc"
    if name == "pmf":
        return (lambda th: fw.compute_pmf_ffi(sj, th, TIMES1, discrete=disc)), ((3,),)
    if name == "moments":
        return (lambda th: fw.compute_moments_ffi(sj, th, 2)), ((2,),)
    if name == "pmf_and_moments":
        return ((lambda th: fw.compute_pmf_and_moments_ffi(sj, th, TIMES1, 2, discrete=disc)),
                ((3,), (2,)))
    if name == "multivariate":
        V = g.vertices_length()
        T2 = jnp.asarray([[1.0, 1.0], [2.0, 2.0]])
        R = jnp.asarray(np.stack([np.ones(V), np.zeros(V)], axis=0))
        return ((lambda th: fw.compute_pmf_multivariate_ffi(sj, th, T2, R, discrete=disc)),
                ((2, 2),))
    if name == "backward":
        V = g.vertices_length()
        tv = jnp.asarray([V - 1], dtype=jnp.int32)
        return (lambda th: fw.backward_probabilities_ffi(sj, th, tv, V)), ((V,),)
    if name == "sample_path":
        V = g.vertices_length()
        tv = jnp.asarray([V - 1], dtype=jnp.int32)
        seed = jnp.asarray([7], dtype=jnp.int32)
        return ((lambda th: fw.sample_path_conditioned_ffi(sj, th, tv, seed, 8)),
                ((8,), (8,)))
    raise AssertionError(name)


# continuous only for the wrappers without a `discrete` flag; the
# conditioned sampler needs a continuous graph
CASES = ([("cont", r) for r in ("pmf", "moments", "pmf_and_moments", "multivariate",
                                "backward", "sample_path")]
         + [("disc", r) for r in ("pmf", "pmf_and_moments", "multivariate")])


@pytest.mark.parametrize("B", BATCHES)
@pytest.mark.parametrize("kind,route", CASES)
def test_direct_2d_theta_equals_vmap_and_rows(kind, route, B):
    g, sj, theta1 = _setup(kind)
    f, row_shapes = _route(route, kind, sj, g)
    TH = _thetas(theta1, B)

    direct = f(TH)
    shapes = [tuple(np.shape(x)) for x in jax.tree_util.tree_leaves(direct)]
    assert shapes == [(B,) + s for s in row_shapes]

    _assert_bitwise(direct, jax.vmap(f)(TH))
    _assert_bitwise(direct, _stack_rows(f, TH))


@pytest.mark.parametrize("kind,route", [("cont", "pmf"), ("disc", "pmf"),
                                        ("cont", "pmf_and_moments"),
                                        ("cont", "multivariate"), ("cont", "moments")])
def test_direct_2d_theta_under_jit(kind, route):
    g, sj, theta1 = _setup(kind)
    f, _ = _route(route, kind, sj, g)
    TH = _thetas(theta1, 5)
    _assert_bitwise(jax.jit(f)(TH), jax.vmap(f)(TH))


def test_unbatched_shapes_unchanged():
    """1-D operands declare exactly what they declared before D-11."""
    g, sj, theta1 = _setup("cont")
    th = jnp.asarray(theta1)
    assert fw.compute_pmf_ffi(sj, th, TIMES1).shape == (3,)
    assert fw.compute_moments_ffi(sj, th, 2).shape == (2,)
    p, m = fw.compute_pmf_and_moments_ffi(sj, th, TIMES1, 2)
    assert (p.shape, m.shape) == ((3,), (2,))


# ------------------------------------------- batch carried by another operand

def test_pmf_batch_from_times():
    g, sj, theta1 = _setup("cont")
    th = jnp.asarray(theta1)
    TT = jnp.asarray([[1.0, 2.0, 3.0], [0.5, 1.5, 2.5], [4.0, 5.0, 6.0]])
    f = lambda t: fw.compute_pmf_ffi(sj, th, t)
    direct = f(TT)
    assert direct.shape == (3, 3)
    _assert_bitwise(direct, _stack_rows(f, TT))


def test_pmf_and_moments_batch_from_times():
    g, sj, theta1 = _setup("cont")
    th = jnp.asarray(theta1)
    TT = jnp.asarray([[1.0, 2.0, 3.0], [0.5, 1.5, 2.5]])
    f = lambda t: fw.compute_pmf_and_moments_ffi(sj, th, t, 2)
    direct = f(TT)
    assert [x.shape for x in direct] == [(2, 3), (2, 2)]
    _assert_bitwise(direct, _stack_rows(f, TT))


def test_backward_batch_from_targets():
    g, sj, theta1 = _setup("cont")
    V = g.vertices_length()
    th = jnp.asarray(theta1)
    TV = jnp.asarray([[V - 1], [V - 2], [V - 1]], dtype=jnp.int32)
    f = lambda tv: fw.backward_probabilities_ffi(sj, th, tv, V)
    direct = f(TV)
    assert direct.shape == (3, V)
    _assert_bitwise(direct, _stack_rows(f, TV))


def test_sample_path_batch_from_seed():
    g, sj, theta1 = _setup("cont")
    V = g.vertices_length()
    th = jnp.asarray(theta1)
    tv = jnp.asarray([V - 1], dtype=jnp.int32)
    SEEDS = jnp.asarray([[1], [2], [3], [4]], dtype=jnp.int32)
    f = lambda sd: fw.sample_path_conditioned_ffi(sj, th, tv, sd, 8)
    direct = f(SEEDS)
    assert [x.shape for x in direct] == [(4, 8), (4, 8)]
    _assert_bitwise(direct, _stack_rows(f, SEEDS))


def test_multivariate_rejects_3d_times_in_a_direct_call():
    """Times and rewards are validated 2-D in the wrapper, so in a direct
    call only theta carries a batch (unchanged by D-11)."""
    g, sj, theta1 = _setup("cont")
    V = g.vertices_length()
    T3 = jnp.ones((2, 2, 2))
    R = jnp.asarray(np.stack([np.ones(V), np.zeros(V)], axis=0))
    with pytest.raises(ValueError, match="times must be 2D"):
        fw.compute_pmf_multivariate_ffi(sj, jnp.asarray(theta1), T3, R)


def test_pmf_and_moments_2d_rewards_with_batched_theta_refused():
    g, sj, theta1 = _setup("cont")
    V = g.vertices_length()
    with pytest.raises(ValueError, match="2-D rewards cannot be combined"):
        fw.compute_pmf_and_moments_ffi(sj, _thetas(theta1, 3), TIMES1, 2,
                                       rewards=jnp.ones((V, 2)))


# ------------------------------------------------------------ public routes

def _param_graph():
    g, theta1 = _cont_graph()
    return g, theta1


def test_public_pmf_from_graph_direct_2d_theta():
    g, theta1 = _param_graph()
    model = Graph.pmf_from_graph(g)
    TH = _thetas(theta1, 16)
    direct = model(TH, TIMES1)
    assert direct.shape == (16, 3)
    _assert_bitwise(direct, jax.vmap(lambda th: model(th, TIMES1))(TH))


def test_public_pmf_and_moments_use_ffi_direct_2d_theta():
    g, theta1 = _param_graph()
    model = Graph.pmf_and_moments_from_graph(g, nr_moments=2, use_ffi=True)
    TH = _thetas(theta1, 16)
    direct = model(TH, TIMES1)
    assert [x.shape for x in direct] == [(16, 3), (16, 2)]
    _assert_bitwise(direct, jax.vmap(lambda th: model(th, TIMES1))(TH))


def test_public_pmf_from_graph_grad_of_direct_2d_theta_refused():
    g, theta1 = _param_graph()
    model = Graph.pmf_from_graph(g)
    TH = _thetas(theta1, 4)
    with pytest.raises(ValueError, match="use jax.vmap"):
        jax.grad(lambda th: model(th, TIMES1).sum())(TH)
    # the per-vector gradient under vmap still works
    gv = jax.vmap(jax.grad(lambda th: model(th, TIMES1).sum()))(TH)
    assert gv.shape == TH.shape and np.all(np.isfinite(np.asarray(gv)))


def test_public_pmf_and_moments_grad_of_direct_2d_theta_refused():
    g, theta1 = _param_graph()
    model = Graph.pmf_and_moments_from_graph(g, nr_moments=2, use_ffi=True)
    TH = _thetas(theta1, 4)

    def loss(th):
        p, m = model(th, TIMES1)
        return p.sum() + m.sum()

    with pytest.raises(ValueError, match="use jax.vmap"):
        jax.grad(loss)(TH)
    gv = jax.vmap(jax.grad(loss))(TH)
    assert gv.shape == TH.shape and np.all(np.isfinite(np.asarray(gv)))


# --------------------------------------------------------- handler guard

def test_handler_refuses_an_undersized_result_buffer():
    """A caller that declares an unbatched result for a 2-D theta gets an
    error before anything is written (the pre-D-11 wrapper's call)."""
    g, sj, theta1 = _setup("cont")
    fw._register_ffi_targets()
    TH = _thetas(theta1, 64)
    call = jax.ffi.ffi_call("ptd_compute_pmf",
                            jax.ShapeDtypeStruct(TIMES1.shape, jnp.float64),
                            vmap_method="expand_dims")
    with pytest.raises(Exception, match="buffer holds 3 values but this call writes 192"):
        np.asarray(call(TH, TIMES1, structure_json=sj, granularity=np.int32(0),
                        discrete=False))


# ---------------------------------------- review 7 M1: a batch on rewards

def _reward_rows(g, kind, B=4):
    """B reward vectors (integers, so the discrete transform takes them),
    differing in the reward of vertex [1]."""
    V = g.vertices_length()
    a = g.find_vertex([1]).index()
    b = g.find_vertex([2]).index()
    R = np.zeros((B, V))
    R[:, a] = np.arange(1, B + 1)
    R[:, b] = 1.0
    return jnp.asarray(R)


@pytest.mark.parametrize("kind", ["cont", "disc"])
def test_pmf_and_moments_vmap_over_rewards_only(kind):
    """jax.vmap over the rewards alone (theta and times unmapped) used to
    write row 0 and leave the other rows unwritten (zeros), with no error."""
    g, sj, theta1 = _setup(kind)
    th = jnp.asarray(theta1)
    R = _reward_rows(g, kind)
    f = lambda r: fw.compute_pmf_and_moments_ffi(sj, th, TIMES1, 2,
                                                 discrete=(kind == "disc"), rewards=r)
    out = jax.vmap(f)(R)
    assert [x.shape for x in out] == [(4, 3), (4, 2)]
    _assert_bitwise(out, _stack_rows(f, R))
    _assert_bitwise(jax.jit(jax.vmap(f))(R), out)
    # the rows differ, so a row-0 broadcast could not pass
    assert len({tuple(np.asarray(out[1][i])) for i in range(4)}) == 4


def test_pmf_and_moments_vmap_over_theta_and_rewards():
    g, sj, theta1 = _setup("cont")
    R = _reward_rows(g, "cont")
    TH = _thetas(theta1, 4)
    f = lambda th, r: fw.compute_pmf_and_moments_ffi(sj, th, TIMES1, 2, rewards=r)
    out = jax.vmap(f)(TH, R)
    rows = [f(TH[i], R[i]) for i in range(4)]
    _assert_bitwise(out, jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *rows))


def test_public_pmf_and_moments_use_ffi_vmap_over_rewards_only():
    g, theta1 = _param_graph()
    model = Graph.pmf_and_moments_from_graph(g, nr_moments=2, use_ffi=True)
    th = jnp.asarray(theta1)
    R = _reward_rows(g, "cont")
    f = lambda r: model(th, TIMES1, rewards=r)
    _assert_bitwise(jax.vmap(f)(R), _stack_rows(f, R))


@pytest.mark.parametrize("n_features", ["two", "n_vertices"])
def test_pmf_and_moments_direct_2d_rewards_refused(n_features):
    """A direct (n_vertices, n_features) rewards matrix was read as a batch
    of reward vectors: a length error, or silent zeros when n_features equals
    the vertex count. It is refused with directions."""
    g, sj, theta1 = _setup("cont")
    V = g.vertices_length()
    F = 2 if n_features == "two" else V
    with pytest.raises(ValueError, match="2-D rewards cannot be combined"):
        fw.compute_pmf_and_moments_ffi(sj, jnp.asarray(theta1), TIMES1, 2,
                                       rewards=jnp.ones((V, F)))


def _pam_call(B):
    fw._register_ffi_targets()
    return jax.ffi.ffi_call(
        "ptd_compute_pmf_and_moments",
        (jax.ShapeDtypeStruct((B, 3), jnp.float64), jax.ShapeDtypeStruct((B, 2), jnp.float64)),
        vmap_method="expand_dims")


def _pam_attrs(sj):
    return dict(structure_json=sj, granularity=np.int32(0), discrete=False,
                nr_moments=np.int32(2))


def test_pmf_and_moments_handler_refuses_an_oversized_result():
    """compute_pmf_and_moments refuses a result larger than what it writes
    (rows it would leave unwritten), not only a smaller one."""
    g, sj, theta1 = _setup("cont")
    V = g.vertices_length()
    with pytest.raises(Exception, match="buffer holds 9 values but this call writes only 3"):
        np.asarray(_pam_call(3)(jnp.asarray(theta1), TIMES1, jnp.zeros((0,)),
                                **_pam_attrs(sj))[0])


def test_pmf_and_moments_handler_refuses_mismatched_batches():
    g, sj, theta1 = _setup("cont")
    R = _reward_rows(g, "cont", B=2)
    with pytest.raises(Exception, match="batch sizes must match: theta=3 times=1 rewards=2"):
        np.asarray(_pam_call(3)(_thetas(theta1, 3), TIMES1, R, **_pam_attrs(sj))[0])


# ------------------------- review 7 m1: gradient with a batch on times

@pytest.mark.parametrize("exact", [True, False])
@pytest.mark.parametrize("B", [1, 2])
def test_public_pmf_and_moments_use_ffi_grad_with_2d_times(B, exact):
    """With a 1-D theta and a (B, n) times the model returns (B, n) and
    (B, nr). Its gradient is the sum of the per-row gradients, on the exact
    moments path and on finite differences (the exact path used to raise)."""
    g, theta1 = _param_graph()
    model = Graph.pmf_and_moments_from_graph(g, nr_moments=2, use_ffi=True,
                                             exact_moment_grad=exact)
    th = jnp.asarray(theta1)
    TT = jnp.asarray([[1.0, 2.0, 3.0], [0.5, 1.5, 2.5]][:B])
    W = jnp.asarray(np.arange(1.0, 1.0 + 3 * B).reshape(B, 3))
    WM = jnp.asarray(np.arange(2.0, 2.0 + 2 * B).reshape(B, 2) * 0.1)

    def loss(theta):
        p, m = model(theta, TT)
        return jnp.sum(p * W) + jnp.sum(m * WM)

    def loss_row(theta, i):
        p, m = model(theta, TT[i])
        return jnp.sum(p * W[i]) + jnp.sum(m * WM[i])

    got = np.asarray(jax.grad(loss)(th))
    want = sum(np.asarray(jax.grad(loss_row)(th, i)) for i in range(B))
    assert got.shape == th.shape
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=0)


# ----------------------- review 8 M1: operand batches are 1 or the batch
#
# The handlers compared only batch sizes above 1, so a batch of 0 next to
# one above 0 read an empty buffer (segfault, or garbage returned), and the
# conditioned sampler compared nothing (2 theta rows with 3 targets read
# past theta). The wrappers and the handlers now refuse any operand whose
# leading size is neither 1 nor the batch. Pre-fix evidence (one process per
# case, they segfault): experiments/core_ssot/p0c_review8_fixes/.

def _th(theta1, n):
    # _thetas, plus the empty batch (np.stack refuses an empty list)
    if n == 0:
        return jnp.zeros((0, len(theta1)))
    return _thetas(theta1, n)


def _tm(n):
    return jnp.asarray(np.tile([1.0, 2.0, 3.0], (n, 1)))


def _tv(n, V):
    return jnp.asarray(np.full((n, 1), V - 1), dtype=jnp.int32)


def _seeds(n):
    return jnp.asarray(np.full((n, 1), 7), dtype=jnp.int32)


_WRAPPER_MISMATCH = {
    "pmf_theta0_times3": ("compute_pmf_ffi", [0, 3],
                          lambda sj, t, V: fw.compute_pmf_ffi(sj, _th(t, 0), _tm(3))),
    "pmf_theta3_times0": ("compute_pmf_ffi", [3, 0],
                          lambda sj, t, V: fw.compute_pmf_ffi(sj, _th(t, 3), _tm(0))),
    "pmf_theta2_times3": ("compute_pmf_ffi", [2, 3],
                          lambda sj, t, V: fw.compute_pmf_ffi(sj, _th(t, 2), _tm(3))),
    "pam_theta0_times3": ("compute_pmf_and_moments_ffi", [0, 3],
                          lambda sj, t, V: fw.compute_pmf_and_moments_ffi(sj, _th(t, 0), _tm(3), 2)),
    "pam_theta3_times0": ("compute_pmf_and_moments_ffi", [3, 0],
                          lambda sj, t, V: fw.compute_pmf_and_moments_ffi(sj, _th(t, 3), _tm(0), 2)),
    "bw_theta0_targets3": ("backward_probabilities_ffi", [0, 3],
                           lambda sj, t, V: fw.backward_probabilities_ffi(sj, _th(t, 0), _tv(3, V), V)),
    "sp_theta2_targets3": ("sample_path_conditioned_ffi", [2, 3],
                           lambda sj, t, V: fw.sample_path_conditioned_ffi(
                               sj, _th(t, 2), _tv(3, V), jnp.asarray([7], dtype=jnp.int32), 8)),
    "sp_theta0_seed3": ("sample_path_conditioned_ffi", [0, 3],
                        lambda sj, t, V: fw.sample_path_conditioned_ffi(
                            sj, _th(t, 0), jnp.asarray([V - 1], dtype=jnp.int32), _seeds(3), 8)),
}


@pytest.mark.parametrize("case", sorted(_WRAPPER_MISMATCH))
def test_wrapper_refuses_a_batch_that_is_neither_1_nor_the_batch(case):
    g, sj, theta1 = _setup("cont")
    name, sizes, call = _WRAPPER_MISMATCH[case]
    with pytest.raises(ValueError) as ei:
        call(sj, theta1, g.vertices_length())
    msg = str(ei.value)
    assert msg.startswith(name + ":")
    assert f"leading sizes {sizes}" in msg


def _raw(target, shapes):
    fw._register_ffi_targets()
    out = tuple(jax.ShapeDtypeStruct(sh, dt) for sh, dt in shapes)
    return jax.ffi.ffi_call(target, out if len(out) > 1 else out[0],
                            vmap_method="expand_dims")


def _raw_cases(sj, theta1, V):
    F8, I4 = jnp.float64, jnp.int32
    th = lambda n: _th(theta1, n)
    pmf = dict(structure_json=sj, granularity=np.int32(0), discrete=False)
    mv = dict(pmf, compute_joint=False)
    sp = dict(structure_json=sj, max_length=np.int32(8))
    mvT = lambda n: jnp.asarray(np.tile([[1.0, 1.0], [2.0, 2.0]], (n, 1, 1)))
    R = jnp.swapaxes(jnp.asarray(np.stack([np.ones(V), np.zeros(V)])), 0, 1)
    pam_out = [((3, 3), F8), ((3, 2), F8)]
    sp_out = [((3, 8), I4), ((3, 8), F8)]
    seed1 = jnp.asarray([7], dtype=I4)
    tv1 = jnp.asarray([V - 1], dtype=I4)
    return {
        "pmf_theta0_times3": ("compute_pmf: batch sizes must match: theta=0 times=3",
                              lambda: _raw("ptd_compute_pmf", [((3, 3), F8)])(th(0), _tm(3), **pmf)),
        "pmf_theta3_times0": ("compute_pmf: batch sizes must match: theta=3 times=0",
                              lambda: _raw("ptd_compute_pmf", [((3, 3), F8)])(th(3), _tm(0), **pmf)),
        "pam_theta0_times3": ("compute_pmf_and_moments: batch sizes must match: theta=0 times=3 rewards=1",
                              lambda: _raw("ptd_compute_pmf_and_moments", pam_out)(
                                  th(0), _tm(3), jnp.zeros((0,)), **_pam_attrs(sj))),
        "pam_theta3_times0": ("compute_pmf_and_moments: batch sizes must match: theta=3 times=0 rewards=1",
                              lambda: _raw("ptd_compute_pmf_and_moments", pam_out)(
                                  th(3), _tm(0), jnp.zeros((0,)), **_pam_attrs(sj))),
        "mv_theta0_times3": ("compute_pmf_multivariate: batch sizes must match: theta=0 times=3 rewards=1",
                             lambda: _raw("ptd_compute_pmf_multivariate", [((3, 2, 2), F8)])(
                                 th(0), mvT(3), R, **mv)),
        "bw_theta0_targets3": ("backward_probabilities: batch sizes must match: theta=0 targets=3",
                               lambda: _raw("ptd_backward_probabilities", [((3, V), F8)])(
                                   th(0), _tv(3, V), structure_json=sj)),
        "sp_theta2_targets3": ("sample_path_conditioned: batch sizes must match: theta=2 targets=3 seed=1",
                               lambda: _raw("ptd_sample_path_conditioned", sp_out)(
                                   th(2), _tv(3, V), seed1, **sp)),
        "sp_theta0_seed3": ("sample_path_conditioned: batch sizes must match: theta=0 targets=1 seed=3",
                            lambda: _raw("ptd_sample_path_conditioned", sp_out)(
                                th(0), tv1, _seeds(3), **sp)),
        "sp_theta3_targets0": ("sample_path_conditioned: batch sizes must match: theta=3 targets=0 seed=1",
                               lambda: _raw("ptd_sample_path_conditioned", sp_out)(
                                   th(3), _tv(0, V), seed1, **sp)),
    }


_RAW_CASES = ["pmf_theta0_times3", "pmf_theta3_times0", "pam_theta0_times3",
              "pam_theta3_times0", "mv_theta0_times3", "bw_theta0_targets3",
              "sp_theta2_targets3", "sp_theta0_seed3", "sp_theta3_targets0"]


@pytest.mark.parametrize("case", _RAW_CASES)
def test_handler_refuses_a_batch_that_is_neither_1_nor_the_batch(case):
    """A direct ffi_call (no wrapper), declaring the result for the largest
    batch so only the handler's batch rule can refuse."""
    g, sj, theta1 = _setup("cont")
    match, call = _raw_cases(sj, theta1, g.vertices_length())[case]
    with pytest.raises(Exception, match=match):
        jax.tree_util.tree_map(np.asarray, call())


def test_handler_still_broadcasts_a_batch_of_1():
    g, sj, theta1 = _setup("cont")
    V = g.vertices_length()
    TT = jnp.asarray([[1.0, 2.0, 3.0], [0.5, 1.0, 4.0], [0.2, 0.3, 0.4]])
    out = _raw("ptd_compute_pmf_and_moments", [((3, 3), jnp.float64), ((3, 2), jnp.float64)])(
        _th(theta1, 1), TT, jnp.zeros((0,)), **_pam_attrs(sj))
    rows = [fw.compute_pmf_and_moments_ffi(sj, jnp.asarray(theta1), TT[i], 2) for i in range(3)]
    _assert_bitwise(out, jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *rows))


@pytest.mark.parametrize("name", ["pmf", "pmf_and_moments", "backward", "sample_path"])
def test_all_empty_batch_still_returns_empty_results(name):
    g, sj, theta1 = _setup("cont")
    V = g.vertices_length()
    th0 = _th(theta1, 0)
    if name == "pmf":
        out, want = fw.compute_pmf_ffi(sj, th0, _tm(0)), [(0, 3)]
    elif name == "pmf_and_moments":
        out, want = fw.compute_pmf_and_moments_ffi(sj, th0, _tm(0), 2), [(0, 3), (0, 2)]
    elif name == "backward":
        out, want = fw.backward_probabilities_ffi(sj, th0, _tv(0, V), V), [(0, V)]
    else:
        out, want = fw.sample_path_conditioned_ffi(sj, th0, _tv(0, V), _seeds(0), 8), [(0, 8), (0, 8)]
    assert [tuple(np.shape(x)) for x in jax.tree_util.tree_leaves(out)] == want


# --------- review 8 M2: under vmap each row uses its own times and rewards
#
# The default (pybind) route's forward read times row 0 and rewards row 0
# for every row, and the exact moment gradient (both routes) and the cdf_zero
# callback read rewards row 0: silently wrong when theta was mapped with
# them, a raise when only times or rewards were mapped. Pre-fix evidence:
# experiments/core_ssot/p0c_review8/ and p0c_review8_fixes/.

_TH3 = jnp.asarray([[1.5, 0.7], [1.2, 0.9], [0.8, 1.1]])
_TT3 = jnp.asarray([[0.5, 1.0, 2.0], [1.0, 2.0, 3.0], [0.3, 0.9, 4.0]])


def _rewards3(g):
    V = g.vertices_length()
    a = g.find_vertex([1]).index()
    b = g.find_vertex([2]).index()
    R = np.zeros((3, V))
    R[:, a] = [1.0, 2.0, 4.0]
    R[:, b] = [1.0, 0.5, 3.0]
    return jnp.asarray(R)


_AXES = [(0, 0, 0), (0, 0, None), (0, None, 0), (0, None, None),
         (None, 0, 0), (None, 0, None), (None, None, 0)]


@pytest.mark.parametrize("use_ffi", [False, True], ids=["pybind", "ffi"])
@pytest.mark.parametrize("axes", _AXES, ids=lambda a: "".join("m" if x == 0 else "-" for x in a))
def test_public_pmf_and_moments_vmap_uses_each_rows_operands(axes, use_ffi):
    g, _ = _param_graph()
    model = Graph.pmf_and_moments_from_graph(g, nr_moments=2, use_ffi=use_ffi)
    full = (_TH3, _TT3, _rewards3(g))
    args = [x if k == 0 else x[0] for x, k in zip(full, axes)]
    f = lambda th, t, r: model(th, t, rewards=r)
    got = jax.vmap(f, in_axes=axes)(*args)
    rows = [f(*[x[i] if k == 0 else x for x, k in zip(args, axes)]) for i in range(3)]
    _assert_bitwise(got, jax.tree_util.tree_map(lambda *xs: jnp.stack(xs), *rows))
    # the rows differ, so a row-0 read could not pass (moments do not
    # depend on times, so compare whole rows)
    assert len({tuple(np.concatenate([np.asarray(got[0][i]), np.asarray(got[1][i])]))
                for i in range(3)}) == 3


@pytest.mark.parametrize("exact", [True, False], ids=["exact", "fd"])
@pytest.mark.parametrize("use_ffi", [False, True], ids=["pybind", "ffi"])
@pytest.mark.parametrize("theta_mapped", [True, False], ids=["theta+rewards", "rewards"])
def test_public_pmf_and_moments_vmap_grad_uses_each_rows_rewards(theta_mapped, use_ffi, exact):
    g, _ = _param_graph()
    model = Graph.pmf_and_moments_from_graph(g, nr_moments=2, use_ffi=use_ffi,
                                             exact_moment_grad=exact)
    R = _rewards3(g)

    def loss(th, r):
        p, m = model(th, TIMES1, rewards=r)
        return jnp.sum(p * jnp.asarray([0.3, 0.2, 0.1])) + jnp.sum(m * jnp.asarray([1.0, 0.1]))

    if theta_mapped:
        got = jax.vmap(jax.grad(loss))(_TH3, R)
        want = np.stack([np.asarray(jax.grad(loss)(_TH3[i], R[i])) for i in range(3)])
    else:
        got = jax.vmap(lambda r: jax.grad(loss)(_TH3[0], r))(R)
        want = np.stack([np.asarray(jax.grad(loss)(_TH3[0], R[i])) for i in range(3)])
    np.testing.assert_allclose(np.asarray(got), want, rtol=1e-12, atol=0)
    assert len({tuple(want[i]) for i in range(3)}) == 3


@pytest.mark.parametrize("rewards_rank", [1, 2])
def test_cdf_zero_vmap_uses_each_rows_rewards(rewards_rank):
    """The default model's _cdf_zero_fn (the zero-inflation term) under vmap
    over theta and rewards, for 1-D rewards and for a stack of reward rows
    (the shape zero_inflation passes). The graph branches (a -> b or a -> c),
    so the mass with zero reward depends on which vertices carry reward."""
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1])
    b = g.find_or_create_vertex([2])
    c = g.find_or_create_vertex([3])
    s.add_edge(a, 1.0)
    a.add_edge(b, [1.0, 0.0])
    a.add_edge(c, [0.0, 1.0])
    b.add_edge(c, [1.0, 1.0])
    model = Graph.pmf_and_moments_from_graph(g, nr_moments=2, use_ffi=False)
    cz = model._cdf_zero_fn
    R = np.zeros((3, g.vertices_length()))
    R[0, b.index()] = 1.0          # zero reward iff a -> c
    R[1, a.index()] = 1.0          # every path is rewarded
    R[2, c.index()] = 1.0          # c is absorbing here: no reward collected
    R = jnp.asarray(R if rewards_rank == 1 else np.stack([R, R[[1, 2, 0]]], axis=1))
    got = jax.vmap(cz)(_TH3, R)
    want = jnp.stack([cz(_TH3[i], R[i]) for i in range(3)])
    _assert_bitwise(got, want)
    assert len({tuple(np.asarray(want[i])) for i in range(3)}) == 3
    # broadcast: theta mapped, one rewards for every row
    got1 = jax.vmap(lambda th: cz(th, R[0]))(_TH3)
    _assert_bitwise(got1, jnp.stack([cz(_TH3[i], R[0]) for i in range(3)]))
