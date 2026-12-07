"""Refactor phase 0c, Batch 1: the native fixes (plan
plans-and-findings/core-ssot-p0c-core-fixes-plan.md, sections 4.2 and 7).

- D-1 (OI-088): Graph.moments(k) right for k >= 13 (the pybind factorial
  was a recursive int, wrong from 13!); bit-identical below.
- D-6 (OI-019, OI-020): the discrete reward transform refuses negative
  rewards and invalid rows of NATIVE discrete graphs, zero-reward rows
  included; discretize()/joint_prob_graph() graphs (was_dph) stay exempt.
  The GraphBuilder routes refuse non-finite rewards and rewards above
  INT_MAX. Messages are pinned.

Shapes follow review 6 m4: each refusal test uses a graph the base accepts
(or crashes on), so it fails on the base.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

import phasic  # noqa: F401
from phasic import Graph
from phasic import ffi_wrappers as fw
import jax.numpy as jnp

INT_MAX = 2147483647


# ------------------------------------------------------------------ D-1

def _exponential(rate):
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1])
    s.add_edge(a, 1.0)
    a.add_edge(g.find_or_create_vertex([2]), rate)
    return g


@pytest.mark.parametrize("k", [12, 13, 20, 21, 25])
def test_moments_match_exponential_closed_form(k):
    """E[T^j] = j! / rate^j for an exponential; checked for every j <= k."""
    rate = 1.0
    m = _exponential(rate).moments(k)
    assert len(m) == k
    for j in range(1, k + 1):
        exact = math.factorial(j) / rate ** j
        assert m[j - 1] == pytest.approx(exact, rel=1e-13), (j, m[j - 1], exact)


def test_moments_below_13_bit_identical_to_integer_factorial():
    """k <= 12: the double-product factorial is exact, so the value is the
    old int-factorial value bit for bit (rate 1: E[T^j] = j!)."""
    m = _exponential(1.0).moments(12)
    assert [float(x) for x in m] == [float(math.factorial(j)) for j in range(1, 13)]


# ------------------------------------------------------- D-6 graph makers

def _dph(invalid=False):
    """Native DPH s -> a -> b -> c, b -> a. b's row sums to 1.5 when invalid,
    0.7 otherwise. Parameterized ([w, 0]) so the GraphBuilder routes take it."""
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1])
    b = g.find_or_create_vertex([2])
    c = g.find_or_create_vertex([3])
    s.add_edge(a, [1.0, 0.0])
    a.add_edge(b, [0.5, 0.0])
    b.add_edge(c, [0.9 if invalid else 0.4, 0.0])
    b.add_edge(a, [0.6 if invalid else 0.3, 0.0])
    g.is_discrete = True
    g.update_weights([1.0, 1.0])
    return g, a.index(), b.index()


ROW_MSG = r"Expected vertex with index 2 \(state 2\) to have outgoing rate <= 1\. Is '1\.5'"
BOUND_MSG = ("discrete (DPH) reward transform requires finite non-negative integer "
             "rewards no larger than 2147483647; got ")


# ------------------------------------------------------ direct transform

def test_direct_transform_valid_unchanged():
    g, ia, ib = _dph(False)
    r = [0] * g.vertices_length()
    r[ia] = 1
    t = g.reward_transform(r)
    np.testing.assert_allclose([t.pdf(k) for k in range(1, 5)],
                               [0.285714, 0.204082, 0.145773, 0.104123], atol=5e-7)


def test_direct_transform_refuses_invalid_zero_reward_row():
    """OI-019: the base eliminated the zero-reward vertex first, so its
    invalid row vanished silently."""
    g, ia, ib = _dph(True)
    r = [0] * g.vertices_length()
    r[ia] = 1  # b keeps reward 0
    with pytest.raises(RuntimeError, match=ROW_MSG):
        g.reward_transform(r)


def test_direct_transform_refuses_negative_reward():
    """The base crashed (auxiliary-vertex loop with a negative count)."""
    g, ia, ib = _dph(False)
    r = [0] * g.vertices_length()
    r[ia] = 1
    r[ib] = -1
    with pytest.raises(RuntimeError, match=r"Expected a non-negative integer reward for "
                                           r"vertex with index 2 \(state 2\)\. Is -1\."):
        g.reward_transform(r)


def test_continuous_misuse_zero_reward_vertex_refused():
    """A continuous graph through the discrete transform, its rate-3 row on
    a ZERO-reward vertex (a rewarded one was refused on the base already;
    review 6 m4)."""
    g = Graph(1)
    s = g.starting_vertex()
    c = g.find_or_create_vertex([1])
    a = g.find_or_create_vertex([2])
    b = g.find_or_create_vertex([3])
    s.add_edge(c, 1.0)
    c.add_edge(a, 0.5)
    c.add_edge(b, 0.5)
    a.add_edge(b, 2.0)
    a.add_edge(c, 1.0)
    r = [0] * g.vertices_length()
    r[c.index()] = 1  # a (rate 3) has reward 0
    with pytest.raises(RuntimeError,
                       match=rf"Expected vertex with index {a.index()} \(state 2\) to have "
                             r"outgoing rate <= 1\. Is '3'"):
        g.reward_transform_discrete(r)


# ------------------------------------------------ was_dph stays exempt

def _invalid_rows(g):
    out = []
    for v in g.vertices():
        tot = sum(e.weight() for e in v.edges())
        if tot > 1.0 + 1e-12:
            out.append(v.index())
    return out


@pytest.mark.parametrize("n,n_invalid,n_rows", [(2, 3, 9), (3, 12, 24)])
def test_fresh_joint_graph_accepted_and_exemption_is_load_bearing(n, n_invalid, n_rows):
    """A fresh joint_prob_graph (was_dph) has invalid rows until
    update_weights. Zero rewards on exactly those rows: accepted (as on the
    base). Positive control: the same graph with was_dph cleared is refused,
    so this test fails if the was_dph exemption is removed."""
    from test_notebook_model_recovery import coalescent_indexed
    g, idx = coalescent_indexed(n)
    j = g.joint_prob_graph(idx, discrete=True, reward_limit=2)
    assert j.get_was_dph()
    bad = _invalid_rows(j)
    # rows counted without the starting vertex (review 6 m4's counts)
    assert (len(bad), j.vertices_length() - 1) == (n_invalid, n_rows)
    r = [0 if v in bad else 1 for v in range(j.vertices_length())]
    t = j.reward_transform_discrete(r)
    assert t.vertices_length() > 0

    j.set_was_dph(False)
    with pytest.raises(RuntimeError, match="to have outgoing rate <= 1"):
        j.reward_transform_discrete(r)


def test_discretized_graph_accepted():
    from test_notebook_model_recovery import coalescent_graph
    g = coalescent_graph(4)
    g = g[0] if isinstance(g, tuple) else g
    g.update_weights([1.0])
    d = g.discretize(0.3)
    d = d[0] if isinstance(d, tuple) else d
    assert d.get_was_dph()
    t = d.reward_transform_discrete([1] * d.vertices_length())
    assert t.vertices_length() == 10


# ------------------------------------------------ GraphBuilder routes

def _mv(invalid, val):
    g, ia, ib = _dph(invalid)
    n = g.vertices_length()
    r = np.zeros((n, 1))
    r[ia, 0] = 1.0
    r[ib, 0] = val
    sj = json.dumps(fw._make_json_serializable(g.serialize()))
    return fw.compute_pmf_multivariate_ffi(sj, jnp.asarray([1.0, 1.0]),
                                           jnp.asarray([[1.0], [2.0], [3.0]]),
                                           jnp.asarray(r.T), discrete=True)


def _pam(use_ffi, invalid, val):
    g, ia, ib = _dph(invalid)
    n = g.vertices_length()
    r = np.zeros(n)
    r[ia] = 1.0
    r[ib] = val
    m = Graph.pmf_and_moments_from_graph(g, nr_moments=2, discrete=True, theta_dim=2,
                                         use_ffi=use_ffi)
    out = m(jnp.asarray([1.0, 1.0]), jnp.asarray([1.0, 2.0, 3.0]), rewards=jnp.asarray(r))
    return np.asarray(out[0]), np.asarray(out[1])


ROUTES = {
    "multivariate_ffi": lambda inv, v: _mv(inv, v),
    "ffi_1d": lambda inv, v: _pam(True, inv, v),
    "pybind": lambda inv, v: _pam(False, inv, v),
}


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_route_valid_unchanged(route):
    out = ROUTES[route](False, 0.0)
    pmf = np.asarray(out[0] if isinstance(out, tuple) else out).ravel()
    np.testing.assert_allclose(pmf[:3], [0.285714, 0.204082, 0.145773], atol=5e-7)


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_route_refuses_invalid_native_row(route):
    """The multivariate FFI handler got the 1-D handlers' explicit check;
    every route now names the same vertex."""
    with pytest.raises(Exception, match=ROW_MSG):
        ROUTES[route](True, 0.0)


@pytest.mark.parametrize("route", sorted(ROUTES))
@pytest.mark.parametrize("val,shown", [(math.nan, "nan"), (math.inf, "inf"),
                                       (-math.inf, "-inf"),
                                       (float(INT_MAX) + 1.0, "2147483648.000000")])
def test_route_refuses_unrepresentable_reward(route, val, shown):
    """NaN was read as reward 0, +inf exhausted memory, > INT_MAX was an
    undefined cast. -inf takes the non-finite message (the finiteness test
    comes first; review 6 m5)."""
    with pytest.raises(Exception, match=BOUND_MSG.replace("(", r"\(").replace(")", r"\)")
                       + shown + " at index 2"):
        ROUTES[route](False, val)


@pytest.mark.parametrize("route", sorted(ROUTES))
def test_route_refuses_negative_reward(route):
    with pytest.raises(Exception, match=r"requires non-negative integer rewards; "
                                        r"got -1\.000000 at index 2"):
        ROUTES[route](False, -1.0)
