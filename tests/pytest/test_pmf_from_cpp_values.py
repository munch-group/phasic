"""``Graph.pmf_from_cpp`` values against the same model built in Python
(refactor phase 1, §4.11 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

The two-deme model (``_cpp_two_deme.py``: coalescence and migration, so
cyclic) is written once as a C++ file and once as a Python ``Graph`` with
the same states, rates, vertex order and edge order, at ~20 and ~1k
vertices, constant and parameterized, continuous and discrete.

Both routes evaluate the same C functions (``pdf`` / ``dph_pmf``) on the
same graph, compiled from the same sources with ``-ffp-contract=off``
(D15); the JIT copy lacks MPFR and OpenMP, which these read-outs do not
use. Measured in Batch 3 (records in
``plans-and-findings/p1-batch3-records/``): bitwise equal on every case,
so every comparison here is bitwise (D-8: no tolerance needed).

Checked per case:
- the forward against the Python graph's ``pdf`` (``pdf_discrete`` for a
  discrete graph), after ``update_weights(theta)`` when parameterized;
- parameterized only: the forward against ``Graph.pmf_from_graph`` (the
  FFI route) and the finite-difference gradient of ``sum(pmf)`` against
  ``pmf_from_graph``'s (both central differences with the same step at
  these theta).

Each C++ file compiles once per module (about 9 s each on the cluster).
"""
import os

import numpy as np
import pytest

import _cpp_two_deme as T

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from phasic import Graph  # noqa: E402

TIMES = np.array([0.05, 0.2, 0.5, 1.0, 2.0, 5.0])
JUMPS = np.array([1, 2, 5, 10, 30, 100])
THETA = {False: [0.7, 1.3], True: [0.6, 0.8]}
SIZES = (5, 44)  # 21 and 1,035 vertices

CASES = [(n, disc, const) for n in SIZES for disc in (False, True) for const in (True, False)]


def _id(c):
    n, disc, const = c
    return f"n{n}-{'dph' if disc else 'cont'}-{'const' if const else 'param'}"


_MODELS = {}


@pytest.fixture(scope="module")
def cpp_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("cpp_two_deme")


def _cpp_model(cpp_dir, n, disc, const):
    key = (n, disc, const)
    if key not in _MODELS:
        p = os.path.join(str(cpp_dir), f"two_deme_{n}_{int(disc)}_{int(const)}.cpp")
        with open(p, "w") as f:
            f.write(T.cpp_source(n, disc, const))
        _MODELS[key] = Graph.pmf_from_cpp(p, discrete=disc)
    return _MODELS[key]


def _bits(a):
    return np.asarray(a, dtype=np.float64).view(np.int64)


def _points(disc):
    return (jnp.asarray(JUMPS, dtype=jnp.int64) if disc
            else jnp.asarray(TIMES, dtype=jnp.float64))


def test_vertex_counts():
    assert [T.n_vertices(n) for n in SIZES] == [21, 1035]
    for n in SIZES:
        assert T.python_graph(n, False, True).vertices_length() == T.n_vertices(n)


@pytest.mark.parametrize("case", CASES, ids=_id)
def test_forward_equals_python_graph(case, cpp_dir):
    n, disc, const = case
    th = jnp.asarray(THETA[disc], dtype=jnp.float64)
    got = np.asarray(_cpp_model(cpp_dir, n, disc, const)(th, _points(disc)))
    g = T.python_graph(n, disc, const)
    if not const:
        g.update_weights(THETA[disc])
    want = np.asarray(g.pdf(JUMPS if disc else TIMES))
    assert np.all(np.isfinite(got)) and np.any(got > 0)
    np.testing.assert_array_equal(_bits(got), _bits(want))


@pytest.mark.parametrize("case", [c for c in CASES if not c[2]], ids=_id)
def test_forward_and_gradient_equal_pmf_from_graph(case, cpp_dir):
    n, disc, _ = case
    th = jnp.asarray(THETA[disc], dtype=jnp.float64)
    cpp = _cpp_model(cpp_dir, n, disc, False)
    pfg = Graph.pmf_from_graph(T.python_graph(n, disc, False), discrete=disc, theta_dim=2)
    xc = _points(disc)
    xf = jnp.asarray(JUMPS if disc else TIMES, dtype=jnp.float64)
    np.testing.assert_array_equal(_bits(cpp(th, xc)), _bits(pfg(th, xf)))
    g_cpp = jax.grad(lambda t: jnp.sum(cpp(t, xc)))(th)
    g_pfg = jax.grad(lambda t: jnp.sum(pfg(t, xf)))(th)
    assert np.all(np.asarray(g_cpp) != 0)
    np.testing.assert_array_equal(_bits(g_cpp), _bits(g_pfg))


@pytest.mark.parametrize("disc", (False, True), ids=("cont", "dph"))
def test_constant_model_has_zero_gradient(disc, cpp_dir):
    th = jnp.asarray(THETA[disc], dtype=jnp.float64)
    m = _cpp_model(cpp_dir, 5, disc, True)
    g = jax.grad(lambda t: jnp.sum(m(t, _points(disc))))(th)
    np.testing.assert_array_equal(np.asarray(g), np.zeros(2))
