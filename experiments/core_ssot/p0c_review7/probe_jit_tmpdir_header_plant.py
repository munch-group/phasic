"""Review 7: the JIT writes its wrapper .cpp with tempfile.NamedTemporaryFile
in the DEFAULT temp directory (shared /tmp on Linux), and the wrapper does
#include "phasiccpp.h" (quoted). A quoted include searches the including
file's directory FIRST, so a phasiccpp.h planted in the temp directory is
compiled into the library, ahead of every -I root and outside the key.
Simulated with a private TMPDIR (set before running) holding a planted
header that #errors with a marker."""
import os, sys, tempfile, pathlib
plant_dir = pathlib.Path(sys.argv[1])
plant_dir.mkdir(parents=True, exist_ok=True)
(plant_dir / "phasiccpp.h").write_text('#error "PLANTED_HEADER_WAS_USED"\n')
tempfile.tempdir = str(plant_dir)          # what TMPDIR=/tmp gives on Linux
import numpy as np
import phasic
from phasic import Graph
import jax.numpy as jnp
g = Graph(1)
s = g.starting_vertex(); v3 = g.find_or_create_vertex([3]); v2 = g.find_or_create_vertex([2]); v1 = g.find_or_create_vertex([1])
s.add_edge(v3, 1.0); v3.add_edge(v2, [2.0, 3.0]); v2.add_edge(v1, [1.0, 2.0])
try:
    m = Graph.moments_from_graph(g, nr_moments=2)
    print("compiled; value", np.asarray(m(jnp.asarray([1.0, 2.0]))))
except Exception as e:
    msg = str(e)
    print("PLANTED_HEADER_WAS_USED" in msg, type(e).__name__, msg[:400])
