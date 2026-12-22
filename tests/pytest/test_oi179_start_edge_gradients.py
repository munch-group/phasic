"""OI-179: the exact gradients' linear contraction skips starting-vertex edges.

A starting-vertex edge may carry fewer coefficients than the graph has
parameters (``s.add_edge(a, 1.0)`` on a 2-parameter graph carries one), and
``update_weights`` never recomputes its weight, so dw/dtheta = 0. The linear
case of ``ptd_b3_moments_core`` and the sojourn core
(``ptd_b3_sojourn_grad_core``) read ``coefficients[j]`` for every j < P from
it: a heap read past the array (found by the phase-1 ASan job). The values
were right before the fix (the start edge's adjoint is 0), so these tests
cannot fail on the unfixed build; the read itself is caught by the ASan
job (``.github/workflows/sanitizers.yml``). They pin that skipping the start
edge keeps both exact Jacobians equal to central finite differences on the
graphs that reach the defect: one scalar start edge, and two start edges.
"""
import numpy as np
import pytest

from phasic import Graph

THETA = np.array([2.0, 3.0])
H = 1e-6


def _build(starts):
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1])
    b = g.find_or_create_vertex([2])
    c = g.find_or_create_vertex([3])
    vs = [a, b]
    for v, w in zip(vs, starts):
        s.add_edge(v, w)          # one coefficient, P = 2
    a.add_edge(b, [1.0, 0.0])
    b.add_edge(c, [0.0, 1.0])
    return g


def _at(starts, theta):
    g = _build(starts)
    g.update_weights(np.asarray(theta, dtype=float))
    return g


def _fd(starts, f):
    cols = []
    for j in range(len(THETA)):
        tp, tm = THETA.copy(), THETA.copy()
        tp[j] += H
        tm[j] -= H
        cols.append((np.asarray(f(_at(starts, tp))) - np.asarray(f(_at(starts, tm)))) / (2 * H))
    return np.stack(cols, axis=1)


STARTS = [pytest.param((1.0,), id="one-start-edge"),
          pytest.param((0.3, 0.7), id="two-start-edges")]


@pytest.mark.parametrize("starts", STARTS)
def test_moments_exact_gradient_equals_fd(starts):
    g = _at(starts, THETA)
    exact = np.asarray(g._moments_grad_theta(2)).reshape(2, 2)
    fd = _fd(starts, lambda gg: gg.moments(2))
    assert np.all(np.isfinite(exact))
    np.testing.assert_allclose(exact, fd, rtol=1e-7, atol=1e-8)


@pytest.mark.parametrize("starts", STARTS)
def test_sojourn_exact_gradient_equals_fd(starts):
    g = _at(starts, THETA)
    idx = [g.find_vertex([1]).index(), g.find_vertex([2]).index()]
    raw = g._sojourn_grad_theta_subset(idx, skip_condition_gate=True)
    assert len(raw) == len(idx) * 2, "the exact sojourn gradient declined"
    exact = np.asarray(raw).reshape(len(idx), 2)
    fd = _fd(starts, lambda gg: gg.expected_sojourn_time(idx))
    assert np.all(np.isfinite(exact))
    np.testing.assert_allclose(exact, fd, rtol=1e-7, atol=1e-8)
