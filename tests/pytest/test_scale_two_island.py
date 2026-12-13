"""Scale tier: the two-island model (cyclic through migration) at ~25k vertices.

Cluster plan §6 Batch 4; sizes from Batch 3 item 5. Skips unless
PHASIC_SCALE_TESTS=1 (see _scale_support.py). About 4 minutes and 28 GB
(peak RSS 27.3 GB, virtual 32 GB, de-risk job 12755768): it runs in the
gate's large scale job.

Only ~25k: the default likelihood model needs more than 24 GB here and
crashes rather than raising beyond it (OI-159, OI-160), so larger two-island
models are out of reach within the cluster's 64 GB per job. FD gradient only:
the exact moment gradient needs more than 48 GB at this size (and declines as
ill-conditioned on smaller two-island graphs, falling back to FD).

Second computation: the lumped chain on lineage counts per population (228
states), exact. Measured: moments 2e-15, density 8.7e-4, gradient 1.6e-4 of
the total.
"""
import numpy as np
import pytest

import test_notebook_model_recovery as M
from _scale_support import (TEST_TIMEOUT, requires_scale, scale_ballast, lumped_chain, lumped_reference,  # noqa: F401
                            loss_reference, model_values, quantile_times)

pytestmark = [pytest.mark.scale, requires_scale, pytest.mark.usefixtures("scale_ballast"),
              pytest.mark.timeout(TEST_TIMEOUT)]

N, VERTICES = 20, 24_843
THETA = M.ISLAND_TRUE        # [0.7, 0.3]: max exit rate 0.7*190 + 0.3*20 = 139 < 512, fixed granularity


def test_two_island_likelihood_and_fd_gradient_at_scale():
    g = M.two_island_graph(N)
    assert g.vertices_length() == VERTICES
    times = quantile_times(g, THETA, 5)
    alpha, parts = lumped_chain("two_island", N)
    f0, m0, df0, dm0 = lumped_reference(alpha, parts, THETA, times)
    g_ref, scale = loss_reference(f0, m0, df0, dm0)
    f, m, grad = model_values(g, THETA, times, exact_moment_grad=False)
    np.testing.assert_allclose(m, m0, rtol=1e-10)
    np.testing.assert_allclose(f, f0, rtol=5e-3)
    assert np.all(np.abs(grad - g_ref) <= 1e-2 * scale), (grad, g_ref, scale)
    np.testing.assert_allclose(grad, g_ref, rtol=2e-3)
