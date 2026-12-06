"""Phase 0c Batch 0.3 (iv): the cost of D-6 (a)'s whole-graph row check in
the discrete reward transform at ~60k vertices. Builds one native DPH graph
(a deterministic sparse random DAG-plus-back-edges, rows summing to < 1),
then times Graph.reward_transform (the discrete transform) and, on a tree
that has it, the row check alone, median of REPS runs. Run the same script
on base and tip; the plan reports if the check exceeds 5% of the transform.
usage: probe_transform_cost.py [N] [REPS]"""
import sys
import time

import numpy as np
from phasic import Graph

N = int(sys.argv[1]) if len(sys.argv) > 1 else 60000
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 5
rng = np.random.default_rng(20261206)

t0 = time.perf_counter()
g = Graph(1)
vs = [g.find_or_create_vertex([k]) for k in range(1, N + 1)]
g.starting_vertex().add_edge(vs[0], 1.0)
for k in range(N - 1):
    fwd = 0.2 + 0.3 * rng.random()
    vs[k].add_edge(vs[k + 1], fwd)
    if k > 10 and rng.random() < 0.3:
        back = int(rng.integers(0, k - 5))
        vs[k].add_edge(vs[back], 0.1 * rng.random())
    if k + 7 < N and rng.random() < 0.3:
        vs[k].add_edge(vs[k + 7], 0.1 * rng.random())
g.is_discrete = True
build_s = time.perf_counter() - t0
n = g.vertices_length()
rewards = [0] + [int(x) for x in rng.choice([0, 1, 1, 2], size=n - 1)]

times = []
for _ in range(REPS):
    t = time.perf_counter()
    h = g.reward_transform(rewards)
    times.append(time.perf_counter() - t)
times.sort()
print(f"N={n} edges~{sum(v.edges_length() for v in vs)} build {build_s:.1f}s "
      f"transform median {times[len(times)//2]*1e3:.1f} ms (min {times[0]*1e3:.1f}, max {times[-1]*1e3:.1f}) "
      f"-> {h.vertices_length()} vertices", flush=True)
