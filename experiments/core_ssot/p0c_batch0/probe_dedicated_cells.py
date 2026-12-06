"""Phase 0c Batch 0.3 (ii): the dedicated cells Plan A's grid does not reach
(D-6, the discrete reward transform refusals). One cell per process (a
negative reward segfaults on the base); prints one line
    CELL <name> ok <values>   |   CELL <name> RAISE <Type>: <message head>
usage: probe_dedicated_cells.py CELL      (run_dedicated_cells.sh runs them all)
"""
import json
import math
import sys

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from phasic import Graph
from phasic import ffi_wrappers as fw

INTMAX_PLUS = 2147483648.0  # INT_MAX + 1


def dph(invalid=False):
    """Native DPH s -> a -> b -> c; b's row sums to 1.5 when invalid, else 0.7.
    All edges parameterized ([w, 0]) so the GraphBuilder routes accept it."""
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2]); c = g.find_or_create_vertex([3])
    s.add_edge(a, [1.0, 0.0])
    a.add_edge(b, [0.5, 0.0])
    b.add_edge(c, [0.9 if invalid else 0.4, 0.0]); b.add_edge(a, [0.6 if invalid else 0.3, 0.0])
    g.is_discrete = True
    g.update_weights([1.0, 1.0])
    return g, a.index(), b.index()


def show(name, f):
    try:
        out = f()
        print(f"CELL {name} ok {np.round(np.asarray(out, dtype=float).ravel(), 6).tolist()}", flush=True)
    except Exception as e:  # noqa: BLE001 -- the outcome is the data
        msg = str(e).strip()
        if "Traceback" in msg:  # a host callback's traceback: report its innermost error line
            msg = "callback -> " + [ln for ln in msg.splitlines() if ln.strip()][-1].strip()
        print(f"CELL {name} RAISE {type(e).__name__}: {msg[:200]!r}", flush=True)


def direct(invalid, reward_b, reward_a=1):
    g, ia, ib = dph(invalid)
    r = [0] * g.vertices_length(); r[ia] = reward_a; r[ib] = reward_b
    t = g.reward_transform(r)
    return [t.pdf(k) for k in range(1, 5)]


def continuous_misuse():
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2])
    s.add_edge(a, 1.0); a.add_edge(b, 2.0); a.add_edge(s, 0.0 + 1.0)
    r = [0] * g.vertices_length(); r[a.index()] = 1
    t = g.reward_transform_discrete(r)
    return [t.vertices_length()]


def mv(invalid, val):
    g, ia, ib = dph(invalid)
    n = g.vertices_length()
    r = np.zeros((n, 1)); r[ia, 0] = 1.0; r[ib, 0] = val
    sj = json.dumps(fw._make_json_serializable(g.serialize()))
    return fw.compute_pmf_multivariate_ffi(sj, jnp.asarray([1.0, 1.0]), jnp.asarray([[1.0], [2.0], [3.0]]),
                                           jnp.asarray(r.T), discrete=True)


def pam(use_ffi, invalid, val):
    g, ia, ib = dph(invalid)
    n = g.vertices_length()
    r = np.zeros(n); r[ia] = 1.0; r[ib] = val
    m = Graph.pmf_and_moments_from_graph(g, nr_moments=2, discrete=True, theta_dim=2, use_ffi=use_ffi)
    out = m(jnp.asarray([1.0, 1.0]), jnp.asarray([1.0, 2.0, 3.0]), rewards=jnp.asarray(r))
    return np.concatenate([np.asarray(out[0]).ravel(), np.asarray(out[1]).ravel()])


CELLS = {
    "direct_valid": lambda: direct(False, 0),
    "direct_invalid_row": lambda: direct(True, 0),
    "direct_negative_reward": lambda: direct(False, -1),
    "continuous_misuse": continuous_misuse,
    "mv_valid": lambda: mv(False, 0.0),
    "mv_invalid_row": lambda: mv(True, 0.0),
    "mv_negative": lambda: mv(False, -1.0),
    "mv_nan": lambda: mv(False, math.nan),
    "mv_intmax_plus": lambda: mv(False, INTMAX_PLUS),
    "mv_posinf": lambda: mv(False, math.inf),
    "ffi1d_invalid_row": lambda: pam(True, True, 0.0),
    "ffi1d_negative": lambda: pam(True, False, -1.0),
    "ffi1d_nan": lambda: pam(True, False, math.nan),
    "ffi1d_intmax_plus": lambda: pam(True, False, INTMAX_PLUS),
    "pybind_invalid_row": lambda: pam(False, True, 0.0),
    "pybind_negative": lambda: pam(False, False, -1.0),
    "pybind_nan": lambda: pam(False, False, math.nan),
    "pybind_intmax_plus": lambda: pam(False, False, INTMAX_PLUS),
}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in CELLS:
        sys.exit(__doc__ + "\ncells: " + " ".join(CELLS))
    show(sys.argv[1], CELLS[sys.argv[1]])
