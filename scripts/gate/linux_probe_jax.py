#!/usr/bin/env python3
"""Linux probe (phase 0a plan §5 Batch 2): JAX import plus one SVGD step under
runcap's RLIMIT_DATA. Run as:  runcap.py --mb 12000 -- pixi run python scripts/gate/linux_probe_jax.py
On Linux RLIMIT_DATA counts private writable mappings, so JAX/XLA/OpenMP
reservations could trip it; this probe shows whether a normal fit survives."""
import numpy as np

import phasic  # noqa: F401  (enables x64 before jax)
import jax  # noqa: F401
from phasic import Graph, GaussPrior

g = Graph(1)
a = g.find_or_create_vertex([2]); b = g.find_or_create_vertex([1])
g.starting_vertex().add_edge(a, 1.0); a.add_edge(b, [1.0])
data = np.array([0.3, 0.5, 0.8, 1.1, 1.7])
s = g.svgd(data, prior=GaussPrior(1.0, 0.5, lower=0.0), n_particles=4, n_iterations=1,
           progress=False, seed=1, learning_rate=1e-3)
print("linux_probe_jax: ok, theta_mean =", np.asarray(s.theta_mean))
