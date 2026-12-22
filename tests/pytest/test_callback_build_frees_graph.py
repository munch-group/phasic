"""OI-178: a graph built from a callback is freed when it is dropped.

The pybind callback builders allocated the graph with ``new`` and returned
``*graph``: the returned copy shared the reference-counted C graph with the
heap object, which was never deleted, so every ``Graph(callback)`` leaked
its whole graph (+37 MB per build at 22,653 vertices, measured in phase 1
Batch 3). Both builders now own the graph through a ``unique_ptr`` and move
it out.

The memory check runs in a fresh process and reads the resident set size
from ``/proc`` after ``malloc_trim``, so it runs on Linux (glibc) only.
The empty-callback check also runs in a subprocess: before the fix that
case dereferenced a null graph and crashed the interpreter.
"""
import os
import subprocess
import sys
import textwrap

import pytest

MEMORY_SCRIPT = textwrap.dedent(r"""
    import ctypes, gc, json
    from phasic import Graph

    libc = ctypes.CDLL("libc.so.6")

    def rss_mb():
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1024.0

    N = 199  # two-deme lineage-count model: 20,100 vertices

    def model(state):
        if len(state) == 0:
            return [[[N, 0], 1.0]]
        a, b = int(state[0]), int(state[1])
        out = []
        if a + b < 2:
            return out
        if a >= 2:
            out.append([[a - 1, b], [a * (a - 1) / 2, 0.0]])
        if b >= 2:
            out.append([[a, b - 1], [b * (b - 1) / 2, 0.0]])
        if a >= 1:
            out.append([[a - 1, b + 1], [0.0, float(a)]])
        if b >= 1:
            out.append([[a + 1, b - 1], [0.0, float(b)]])
        return out

    def settle():
        gc.collect()
        libc.malloc_trim(0)
        return rss_mb()

    # warm-up build: imports, first-use allocations
    g = Graph(model, ipv=[[[N, 0], 1.0]])
    n_vertices = g.vertices_length()
    del g
    base = settle()
    g = Graph(model, ipv=[[[N, 0], 1.0]])
    alive = rss_mb()
    del g
    after = [settle()]
    for _ in range(5):
        g = Graph(model, ipv=[[[N, 0], 1.0]])
        del g
        after.append(settle())
    print(json.dumps({"vertices": n_vertices, "base": base, "alive": alive, "after": after}))
""")

EMPTY_SCRIPT = textwrap.dedent(r"""
    from phasic.phasic_pybind import Graph as _Graph
    for kw in ("callback_tuples", "callback_tuples_parameterized"):
        try:
            _Graph(**{kw: lambda state: []})
        except RuntimeError as e:
            assert "no starting states" in str(e), (kw, str(e))
            print(kw, "raised")
        else:
            raise AssertionError(kw + " did not raise")
""")


def _run(script):
    env = dict(os.environ)
    env.pop("PHASIC_SOURCE_DIR", None)
    return subprocess.run([sys.executable, "-c", script], capture_output=True,
                          text=True, timeout=300, env=env)


@pytest.mark.skipif(not sys.platform.startswith("linux"),
                    reason="reads VmRSS from /proc and calls glibc malloc_trim")
def test_dropped_callback_graph_is_freed():
    import json
    r = _run(MEMORY_SCRIPT)
    assert r.returncode == 0, r.stderr[-2000:]
    rec = json.loads(r.stdout.strip().splitlines()[-1])
    assert rec["vertices"] == 20100
    graph_mb = rec["alive"] - rec["base"]
    # the graph must be big enough for a leak to stand out
    assert graph_mb > 5, rec
    growth = rec["after"][-1] - rec["after"][0]
    # five more builds: a leak adds ~5 * graph_mb; allow a quarter of one graph
    assert growth < 0.25 * graph_mb, rec


def test_callback_without_starting_states_raises():
    r = _run(EMPTY_SCRIPT)
    assert r.returncode == 0, (r.returncode, r.stderr[-2000:])
    assert r.stdout.split() == ["callback_tuples", "raised",
                                "callback_tuples_parameterized", "raised"]
