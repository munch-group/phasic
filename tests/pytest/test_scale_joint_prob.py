"""Scale tier: the joint-probability (joint-index) likelihood at production size.

Cluster plan §6 Batch 4; sizes from Batch 3 item 5. Skips unless
PHASIC_SCALE_TESTS=1 (see _scale_support.py). About 1 minute and 2 GB.

The model is the one Graph.svgd builds for a joint-probability graph
(pmf_from_graph_joint_index with the observed indices baked in, mutation rate
fixed, FD gradient: the exact joint-index gradient excludes was_dph graphs by
design, OI-052). Second computation: graph.joint_prob_table(). The model
returns each observation's probability normalised by the table's total mass
(CLAUDE.md: the joint-probability likelihood is conditional on every path), and
its gradient must match a central difference of the normalised table
log-likelihood.

What this does and does not check: joint_prob_table() reads the same C
expected-sojourn core as the joint-index model, so this is NOT an independent
check of the sojourn values. It checks, at production size, everything
between that core and the likelihood: the FFI path against the pybind path,
the observation-to-index mapping, the normalisation, the fixed mutation rate
and the FD gradient. The values themselves are checked against closed forms on
small graphs elsewhere (test_likelihood_correctness.py, the recovery tests). Measured at 18,910 vertices (de-risk job 12755767): values
equal to the last bit, gradient within 5e-7 relative.
"""
import numpy as np
import pytest

import test_notebook_model_recovery as M
from _scale_support import TEST_TIMEOUT, requires_scale, scale_ballast  # noqa: F401

pytestmark = [pytest.mark.scale, requires_scale, pytest.mark.usefixtures("scale_ballast"),
              pytest.mark.timeout(TEST_TIMEOUT)]

# (samples, reward_limit, vertices): ~20k, ~75k (nearest pair to 60k) and ~280k
SIZES = [(6, 5, 18_910), (6, 7, 75_468), (7, 6, 277_645)]


@pytest.mark.parametrize("n,rl,vertices", SIZES, ids=[f"{v}v" for _, _, v in SIZES])
def test_joint_prob_likelihood_and_gradient_at_scale(n, rl, vertices):
    import jax
    import jax.numpy as jnp
    from phasic import Graph
    base, idx = M.coalescent_indexed(n)
    g = base.joint_prob_graph(idx, reward_limit=rl, event_rate_coefficient=M.MUTATION_RATE)
    assert g.vertices_length() == vertices
    theta = np.array(M.JOINT_TRUE, dtype=float)
    obs = M.sample_joint_observations(g, theta, 1000, np.random.default_rng(17))
    ix = np.asarray(g._map_joint_observations_to_indices(obs))
    assert len(np.unique(ix)) >= 100            # the data are informative, not one outcome

    def table_loglik(th):
        g.update_weights(list(th))
        tb = g.joint_prob_table()
        key = {tuple(r[:-1]): i for i, r in enumerate(tb.to_numpy().tolist())}
        p = tb["prob"].to_numpy()
        rows = np.array([key[tuple(o)] for o in obs])
        return p[rows] / p.sum()

    p_table = table_loglik(theta)
    model = Graph.pmf_from_graph_joint_index(g, theta_dim=2, fixed_mask=jnp.array([0, 1]),
                                             observed_indices=ix, exact_grad=False,
                                             param_domains=["positive", "fixed"])
    th, vi = jnp.asarray(theta), jnp.asarray(ix)
    p, _ = model(th, vi)
    np.testing.assert_allclose(np.asarray(p), p_table, rtol=1e-10)

    def loss(t):
        q, _ = model(t, vi)
        return jnp.sum(jnp.log(q))
    grad = np.asarray(jax.grad(loss)(th))
    assert grad[1] == 0.0                       # the mutation rate is fixed
    h = 1e-4 * theta[0]
    up, dn = theta.copy(), theta.copy()
    up[0] += h
    dn[0] -= h
    cd = (np.log(table_loglik(up)).sum() - np.log(table_loglik(dn)).sum()) / (2 * h)
    assert abs(grad[0] - cd) <= 1e-5 * abs(cd), (grad[0], cd)
