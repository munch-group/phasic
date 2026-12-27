"""Golden elimination fixtures: the cyclic and formula cells (refactor phase 1,
§4.5 of plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

Cells: cyclic graphs (two_island at 21 and 1,016 vertices, two-locus ARG at
32 and 1,044, a reward-transformed cyclic graph) x weight mode {linear, log,
formula} x {continuous, native DPH} x route {plain, SCC/hierarchical
(PHASIC_HIERAR_ELIMINATION=1)}; on the SCC route also callback mode,
was_dph graphs and 2-D rewards (group scc_extra, Batch 1 gate); acyclic
formula-mode graphs (the Python
oracle refuses formula mode); one cell crossing condition 1e12 naturally
and one with MPFR forced (``configure(high_precision_mode='always')``,
OI-163).

Per cell, at two thetas on ONE graph (the second is the parameterized
replay after ``update_weights``): ``expected_waiting_time``, ``moments(k)``
k = 1..4 (DPH: ``discrete=True``, and the plain call, which differ),
``variance``, ``expected_sojourn_time``, ``moments(2, rewards=)``, and the
FFI forward (``pmf_and_moments_from_graph(use_ffi=True)``: PMF/PDF at fixed
times and 2 moments) at the same thetas; then the saved parameterized
tape's size in bytes. Each read-out is an outcome (``{"ok": ...}`` or
``{"raise": ...}``), so a refusal is pinned like a value. The MPFR flag is
in ``meta``.

Log-mode cells: ``update_weights(theta, log=True)`` for the direct
read-outs and ``weight_mode = 'log'`` for the FFI (the two are separate
switches; ``log_attr_only`` pins that setting only the attribute leaves the
direct read-outs linear, a finding of Batch 1).

usage: python -E -s tests/pytest/_golden_elimination.py --out FILE
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _golden_common import Cell, Group, outcome, run_generator  # noqa: E402

GENERATOR = "golden_elimination"
CLASSES = {}

THETAS = {"cont": ([1.0, 0.5], [0.7, 1.3]), "dph": ([0.01, 0.005], [0.007, 0.013])}
TIMES = [0.5, 1.0, 2.0]
JUMPS = [1, 2, 5]
SIZES = {"two_island": {"s": 4, "l": 12}, "two_locus": {"s": 3, "l": 6}}
FORMULA = {"cyclic": "c0*t0*t0 + c1*t1", "acyclic": "c0*t0*t0"}
def CLS(mpfr):
    """PMF/PDF values are libm-heavy (uniformization); a cell whose
    elimination ran in MPFR (the 1k-vertex cells cross condition 1e12 by
    themselves) is in the near-MPFR class."""
    return {"ffi_pmf": "libm", "*": "mpfr" if mpfr else "elim"}


def _rewards(n):
    import numpy as np
    r = np.zeros(n)
    r[1::2] = 1.0
    r[2::3] = 2.0
    return r


def _build(model, size, mode):
    import _golden_models as M
    n = SIZES[model][size] if model in SIZES else size
    fill = 1 if mode == "log" else 0
    g = getattr(M, model)(n, fill=fill) if model in SIZES else getattr(M, model)(n)
    if mode == "log":
        g.weight_mode = "log"
    elif mode == "formula":
        g.weight_formula = FORMULA["cyclic" if model in SIZES else "acyclic"]
    return g


def _readouts(g, theta, kind, mode):
    import numpy as np
    disc = kind == "dph"
    out = {"update_weights": outcome(lambda: g.update_weights(theta, log=(mode == "log")))}
    out["ewt"] = outcome(lambda: g.expected_waiting_time())
    out["moments"] = outcome(lambda: g.moments(4, discrete=disc))
    if disc:
        out["moments_plain_call"] = outcome(lambda: g.moments(4))
    out["variance"] = outcome(lambda: g.variance())
    out["sojourn"] = outcome(lambda: g.expected_sojourn_time())
    out["moments_rewards"] = outcome(
        lambda: g.moments(2, rewards=_rewards(g.vertices_length()), discrete=disc))
    return out


def _ffi(g, thetas, kind, P):
    import jax.numpy as jnp
    disc = kind == "dph"
    from phasic import Graph
    m = Graph.pmf_and_moments_from_graph(g, nr_moments=2, discrete=disc,
                                         theta_dim=P, use_ffi=True)
    at = jnp.asarray(JUMPS if disc else TIMES, dtype=jnp.float64)
    res = {}
    for k, th in zip(("t1", "t2"), thetas):
        def one(th=th):
            pmf, mom = m(jnp.asarray(th, dtype=jnp.float64), at)
            return {"ffi_pmf": pmf, "ffi_moments": mom}
        res[k] = outcome(one)
    return res


def _tape_bytes(g):
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "tape.bin")
        g._save_param_compute_graph(p)
        return os.path.getsize(p)


def parameterized_cell(model, size, mode, kind):
    def fn():
        g = _build(model, size, mode)
        if kind == "dph":
            g.is_discrete = True
        th1, th2 = THETAS[kind]
        P = len(th1) if model in SIZES else 1
        if P == 1:
            th1, th2 = th1[:1], th2[:1]
        v = {"vertices": g.vertices_length(),
             "t1": _readouts(g, th1, kind, mode),
             "t2": _readouts(g, th2, kind, mode),
             "tape_bytes": outcome(lambda: _tape_bytes(g))}
        f = _build(model, size, mode)
        if kind == "dph":
            f.is_discrete = True
        v["ffi"] = outcome(lambda: _ffi(f, (th1, th2), kind, P))
        return v
    return fn


def reward_transformed_cell():
    def fn():
        import _golden_models as M
        g = M.two_island(SIZES["two_island"]["s"])
        g.update_weights(THETAS["cont"][0])
        h = g.reward_transform(_rewards(g.vertices_length()))
        return {"vertices": h.vertices_length(),
                "ewt": outcome(lambda: h.expected_waiting_time()),
                "moments": outcome(lambda: h.moments(4)),
                "variance": outcome(lambda: h.variance()),
                "sojourn": outcome(lambda: h.expected_sojourn_time())}
    return fn


def log_attr_only_cell():
    """weight_mode='log' set, update_weights WITHOUT log=True (finding)."""
    def fn():
        g = _build("two_island", "s", "log")
        g.update_weights(THETAS["cont"][0])
        return {"ewt": outcome(lambda: g.expected_waiting_time()),
                "moments": outcome(lambda: g.moments(2))}
    return fn


def chain_cell(rates):
    def fn():
        import _golden_models as M
        g = M.chain(rates)
        return {"ewt": outcome(lambda: g.expected_waiting_time()),
                "moments": outcome(lambda: g.moments(4)),
                "variance": outcome(lambda: g.variance())}
    return fn


def _axes(model, mode, kind, route, rewards=("none", "1d")):
    """Corpus-axis tags (§4.7); a grid cell reads moments with and without a
    1-D reward vector."""
    return {"weight_mode": mode, "kind": {"cont": "continuous", "dph": "native_dph"}[kind],
            "rewards": list(rewards) if not isinstance(rewards, str) else rewards,
            "exposure": "no", "route": route, "model": model}


def _grid(route):
    cells = []
    for model in ("two_island", "two_locus"):
        for size in ("s", "l"):
            for mode in ("linear", "log", "formula"):
                for kind in ("cont", "dph"):
                    cells.append(Cell(f"{model}_{size}_{mode}_{kind}", CLS,
                                      _axes(model, mode, kind, route),
                                      parameterized_cell(model, size, mode, kind)))
    return cells


def plain_cells():
    cells = _grid("plain")
    for kind in ("cont", "dph"):
        cells.append(Cell(f"coalescent_formula_{kind}", CLS,
                          _axes("coalescent", "formula", kind, "plain"),
                          parameterized_cell("coalescent", 10, "formula", kind)))
    cells.append(Cell("two_island_reward_transformed", "elim",
                      _axes("two_island", "linear", "cont", "plain", "1d"),
                      reward_transformed_cell()))
    cells.append(Cell("two_island_log_attr_only", "elim",
                      _axes("two_island", "log", "cont", "plain"), log_attr_only_cell()))
    cells.append(Cell("chain_condition_1e13", "mpfr",
                      _axes("chain", "constant", "cont", "plain"), chain_cell((1e-13, 1e13))))
    cells.append(Cell("chain_condition_1e8", "elim",
                      _axes("chain", "constant", "cont", "plain"), chain_cell((1e-8, 1e8))))
    return cells


def scc_cells():
    return _grid("scc")


# --- SCC route beyond the grid (Batch 1 gate, user decision: close the D-9
# SCC gaps). The grid above covers continuous / native DPH x linear / log /
# formula x rewards none / 1-D. These cells add, on the SCC route, the
# callback mode, was_dph graphs (discretize() of the linear graph, then the
# mode set on the result, as discretize's refusal message advises) and 2-D
# rewards (covariance of two reward vectors and moments with a 2-D reward
# array), on the 21-vertex two-island model. Each read-out is an outcome:
# a refusal is pinned like a value.

WASDPH_RATE = 10.0
EXTRA_FORMULA = {"cont": FORMULA["cyclic"], "dph": FORMULA["cyclic"],
                 "wasdph": FORMULA["cyclic"] + " + c2*t2"}


def _callback(t, c):
    """Linear in theta over the shared slots: sum_k c_k t_k."""
    return sum(ci * ti for ci, ti in zip(c, t))


def _build_extra(mode, kind):
    import _golden_models as M
    g = M.two_island(SIZES["two_island"]["s"], fill=1 if mode == "log" else 0)
    if kind == "wasdph":
        g = g.discretize(WASDPH_RATE)
    elif kind == "dph":
        g.is_discrete = True
    if mode == "log":
        g.weight_mode = "log"
    elif mode == "formula":
        g.weight_formula = EXTRA_FORMULA[kind]
    elif mode == "callback":
        g.weight_callback = _callback
    return g


def _rewards_2d(n):
    import numpy as np
    r1 = _rewards(n)
    r2 = np.ones(n)
    r2[0] = 0.0
    return np.stack([r1, r2])


def scc_extra_cell(mode, kind):
    def fn():
        th1, th2 = THETAS["dph" if kind == "dph" else "cont"]
        if kind == "wasdph":
            th1, th2 = th1 + [WASDPH_RATE], th2 + [WASDPH_RATE]
        g = _build_extra(mode, kind)
        disc = kind != "cont"
        v = {"vertices": g.vertices_length(), "param_length": int(g.param_length())}
        for k, th in (("t1", th1), ("t2", th2)):
            uw = outcome(lambda: g.update_weights(th, log=(mode == "log")))
            if "raise" in uw:
                # no read-outs on weights the refused update left behind
                v[k] = {"update_weights": uw}
                continue
            r = _readouts(g, th, "dph" if disc else "cont", mode)
            r2 = _rewards_2d(g.vertices_length())
            r["moments_rewards_2d"] = outcome(lambda: g.moments(2, rewards=r2, discrete=disc))
            r["covariance_2d"] = outcome(lambda: g.covariance(r2[0], r2[1]))
            v[k] = r
        return v
    return fn


def scc_extra_cells():
    cells = []
    for mode in ("linear", "log", "formula", "callback"):
        for kind in ("cont", "dph", "wasdph"):
            if kind != "wasdph" and mode != "callback":
                # the grid has these modes and kinds; only 2-D rewards are new
                rewards = "2d"
            else:
                rewards = ["none", "1d", "2d"]
            ax = {"weight_mode": mode,
                  "kind": {"cont": "continuous", "dph": "native_dph", "wasdph": "was_dph"}[kind],
                  "rewards": rewards, "exposure": "no", "route": "scc", "model": "two_island"}
            cells.append(Cell(f"two_island_s_{mode}_{kind}", CLS, ax, scc_extra_cell(mode, kind)))
    return cells


def mpfr_cells():
    return [Cell("two_island_s_linear_cont_forced", "mpfr",
                 _axes("two_island", "linear", "cont", "plain"),
                 parameterized_cell("two_island", "s", "linear", "cont")),
            Cell("chain_condition_1e8_forced", "mpfr",
                 _axes("chain", "constant", "cont", "plain"), chain_cell((1e-8, 1e8)))]


GROUPS = [
    Group("plain", plain_cells),
    Group("scc", scc_cells, keep={"PHASIC_HIERAR_ELIMINATION": "1"}, min_omp=2),
    Group("mpfr_forced", mpfr_cells, force_mpfr=True),
    Group("scc_extra", scc_extra_cells, keep={"PHASIC_HIERAR_ELIMINATION": "1"}, min_omp=2),
]

if __name__ == "__main__":
    sys.exit(run_generator(__file__))
