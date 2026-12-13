"""Scale tier: the Kingman coalescent at typical production size.

Cluster plan §6 Batch 4 (plans-and-findings/cluster-dev-environment-plan.md);
sizes from Batch 3 item 5 (cluster-dev-environment-findings.md). Skips unless
PHASIC_SCALE_TESTS=1 (see _scale_support.py). About 8 minutes and 1.7 GB.

For each size: build, the default SVGD likelihood model
(pmf_and_moments_from_graph, nr_moments=2) with the FD gradient and with the
exact moment gradient, all checked against the lumped chain on lineage counts
(an exact, phasic-independent oracle):
- moments to 1e-10 relative;
- densities to the measured accuracy of the default pdf (OI-040), with margin;
- the two gradients agree with each other, and with the oracle relative to the
  size of the per-term contributions.
"""
import numpy as np
import pytest

import test_notebook_model_recovery as M
from _scale_support import (TEST_TIMEOUT, requires_scale, scale_ballast, lumped_chain, lumped_reference,  # noqa: F401
                            loss_reference, model_values, quantile_times, off_granularity_jump)

pytestmark = [pytest.mark.scale, requires_scale, pytest.mark.usefixtures("scale_ballast"),
              pytest.mark.timeout(TEST_TIMEOUT)]

# 2 * theta * C(n, 2) is 9723.6 (n=37) and 13183.8 (n=43): away from the
# granularity jumps (_scale_support.GRANULARITY_JUMP)
THETA = [7.3]

# (samples, vertices, density tolerance): measured density errors against the
# oracle at THETA, 6 quantile times: 2.7e-3 at 21,638 vertices (de-risk job
# 12755787); tolerance about 4x the measurement.
SIZES = [(37, 21_638, 1e-2), (43, 63_262, 1e-2)]


@pytest.mark.parametrize("n,vertices,ftol", SIZES, ids=[f"{v}v" for _, v, _ in SIZES])
def test_coalescent_likelihood_and_gradient_at_scale(n, vertices, ftol):
    g = M.coalescent_graph(n)
    assert g.vertices_length() == vertices
    assert off_granularity_jump(THETA[0], n * (n - 1) / 2) > 0.1
    times = quantile_times(g, THETA, 6)
    alpha, parts = lumped_chain("coalescent", n)
    f0, m0, df0, dm0 = lumped_reference(alpha, parts, THETA, times)
    g_ref, scale = loss_reference(f0, m0, df0, dm0)

    f, m, g_fd = model_values(g, THETA, times, exact_moment_grad=False)
    np.testing.assert_allclose(m, m0, rtol=1e-10)
    np.testing.assert_allclose(f, f0, rtol=ftol)

    f2, m2, g_ex = model_values(g, THETA, times, exact_moment_grad=True)
    np.testing.assert_array_equal(f2, f)
    np.testing.assert_allclose(m2, m, rtol=1e-12)
    # FD and exact moment gradients: measured equal to 1e-7 relative
    assert np.all(np.abs(g_ex - g_fd) <= 1e-6 * scale), (g_ex, g_fd, scale)
    # against the oracle: scale is 1.44 (21,638) and 1.49 (63,262) at these times
    # (job 12756217); measured |error| 0.0025 at 21,638 vertices (1.7e-3 of scale),
    # 1.3e-3 at 63,262 (4 times). 5e-3 of scale (~0.007) catches a 10% error in the
    # 63,262-vertex gradient (-0.244).
    assert np.all(np.abs(g_fd - g_ref) <= 5e-3 * scale), (g_fd, g_ref, scale)
