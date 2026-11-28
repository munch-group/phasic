"""Probe: does seeding Python random alone make Graph.sample deterministic in-process,
and is np.random irrelevant to it? Run with the main checkout's pixi env."""
import random, numpy as np, phasic
from phasic import Graph
def build():
    g = Graph(1); s = g.starting_vertex()
    a = g.find_or_create_vertex([2]); b = g.find_or_create_vertex([1])
    s.add_edge(a, 1.0); a.add_edge(b, 3.0); return g
g = build()
random.seed(1); np.random.seed(5); x1 = g.sample(5)
random.seed(1); np.random.seed(99); x2 = g.sample(5)
random.seed(2); x3 = g.sample(5)
np.random.seed(5); x4 = g.sample(5); np.random.seed(5); x5 = g.sample(5)
print('python-seed same, np differs -> equal:', list(x1) == list(x2))
print('different python seed -> differs:', list(x1) != list(x3))
print('np seed only -> equal:', list(x4) == list(x5))
print('phasic from', phasic.__file__)
