"""Scale tier: the two-locus ARG (dense, cyclic) at ~23k vertices.

Cluster plan §6 Batch 4; sizes from Batch 3 item 5. Skips unless
PHASIC_SCALE_TESTS=1 (see _scale_support.py). About 3 minutes; two processes
of ~23 GB each, one after the other: it runs in the gate's large scale job.

Only ~23k (larger two-locus models: test_scale_limits.py, OI-160). FD gradient
only (the exact moment gradient: test_scale_limits.py).

Second computation: phasic's pybind path (graph.pdf, graph.moments) and a
central difference of it, in a separate memory-capped process: its tape cache
takes ~23 GB, and with the JAX model in the same process the pair crashed at
30 GB (de-risk job 12755768). Measured on the 340-vertex model: density and
moments equal to the last bit, FD gradient within 6e-9 of the central
difference.
"""
import numpy as np
import pytest

import test_notebook_model_recovery as M
from _scale_support import (CHILD_TIMEOUT, TEST_TIMEOUT, requires_scale, scale_ballast,  # noqa: F401
                            model_values, quantile_times, run_capped)

pytestmark = [pytest.mark.scale, requires_scale, pytest.mark.usefixtures("scale_ballast"),
              pytest.mark.timeout(TEST_TIMEOUT)]

N, VERTICES = 9, 22_653
THETA = M.MIXED_LOCUS_TRUE       # [2.0, 0.5]


def test_two_locus_likelihood_and_fd_gradient_at_scale():
    rc, stages, cap, _ = run_capped(["two_locus", N, ",".join(map(str, THETA)), "pybind_reference", 5],
                                    mb=34000, timeout=CHILD_TIMEOUT)
    got = {s["stage"]: s for s in stages}
    assert rc == 0 and "central_difference" in got, f"reference process failed: exit {rc}, {cap}, stages {list(got)}"
    assert got["build"]["vertices"] == VERTICES
    times = np.asarray(got["reference"]["times"])
    g = M.two_locus_arg(N)
    np.testing.assert_allclose(quantile_times(g, THETA, 5), times, rtol=0, atol=0)   # same draws
    f, m, grad = model_values(g, THETA, times, exact_moment_grad=False)
    np.testing.assert_allclose(f, got["reference"]["f"], rtol=1e-9)
    np.testing.assert_allclose(m, got["reference"]["m"], rtol=1e-10)
    np.testing.assert_allclose(grad, got["central_difference"]["grad"], rtol=1e-4)
