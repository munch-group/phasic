"""Batch 3 probe (§4.11): pmf_from_cpp against the same model built in
Python. Prints one JSON line per case: compile seconds, the forward on both
sides (float.hex), the maximum relative difference, and for parameterized
models the FD gradients of sum(pmf) from pmf_from_cpp and pmf_from_graph."""
import json, os, sys, tempfile, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "..", "tests", "pytest"))
import numpy as np
import _cpp_two_deme as T
from phasic import Graph
import jax, jax.numpy as jnp

TIMES = np.array([0.05, 0.2, 0.5, 1.0, 2.0, 5.0])
JUMPS = np.array([1, 2, 5, 10, 30, 100])
TH = {False: [0.7, 1.3], True: [0.6, 0.8]}
d = tempfile.mkdtemp(prefix="cppprobe_")

def rel(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    den = np.maximum(np.abs(a), np.abs(b))
    r = np.where(den > 0, np.abs(a - b) / np.where(den > 0, den, 1), 0.0)
    return float(r.max())

for n in [int(x) for x in sys.argv[1:]] or [5, 44]:
    for disc in (False, True):
        for const in (True, False):
            p = os.path.join(d, f"td_{n}_{int(disc)}_{int(const)}.cpp")
            open(p, "w").write(T.cpp_source(n, disc, const))
            t0 = time.perf_counter()
            m = Graph.pmf_from_cpp(p, discrete=disc)
            comp = time.perf_counter() - t0
            x = JUMPS if disc else TIMES
            th = TH[disc]
            t0 = time.perf_counter()
            xc = jnp.asarray(x, dtype=jnp.float64 if not disc else jnp.int64)
            c = np.asarray(m(jnp.asarray(th, dtype=jnp.float64), xc))
            first = time.perf_counter() - t0
            g = T.python_graph(n, disc, const)
            if not const:
                g.update_weights(th)
            py = np.asarray(g.pdf(x))
            rec = dict(n=n, vertices=g.vertices_length(), discrete=disc, constant=const,
                       compile_s=round(comp, 2), first_call_s=round(first, 3),
                       bitwise=bool(np.array_equal(c.view(np.int64), py.view(np.int64))),
                       maxrel=rel(c, py), cpp=[float(v).hex() for v in c], py=[float(v).hex() for v in py])
            if not const:
                pfg = Graph.pmf_from_graph(T.python_graph(n, disc, False), discrete=disc, theta_dim=2)
                xa = jnp.asarray(x, dtype=jnp.float64)
                f_pfg = np.asarray(pfg(jnp.asarray(th, dtype=jnp.float64), xa))
                rec["pfg_vs_cpp_maxrel"] = rel(f_pfg, c)
                rec["pfg_bitwise"] = bool(np.array_equal(f_pfg.view(np.int64), c.view(np.int64)))
                gc = np.asarray(jax.grad(lambda t: jnp.sum(m(t, xc)))(jnp.asarray(th, dtype=jnp.float64)))
                gp = np.asarray(jax.grad(lambda t: jnp.sum(pfg(t, xa)))(jnp.asarray(th, dtype=jnp.float64)))
                rec.update(grad_cpp=[float(v).hex() for v in gc], grad_pfg=[float(v).hex() for v in gp],
                           grad_maxrel=rel(gc, gp), grad_bitwise=bool(np.array_equal(gc.view(np.int64), gp.view(np.int64))))
            print(json.dumps(rec), flush=True)
