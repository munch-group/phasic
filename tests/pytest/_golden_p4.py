"""Golden fixture for refactor phase 4, moments / variance / covariance /
discreteness (phase 1, §4.6 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

Corpus: continuous, native DPH and was_dph graphs (a coalescent, a cyclic
two-island model, a chain), rewards none / 1-D / 2-D. Per ROUTE, each
read-out an outcome (value or refusal):
- pybind: ``Graph.moments(k, rewards, discrete=)`` for k = 25 (covers the
  k >= 13 and k >= 21 factorial gates), the plain call on discrete graphs,
  ``expectation``, ``variance``, ``covariance``;
- FFI / GraphBuilder: ``pmf_and_moments_from_graph(nr_moments=25,
  use_ffi=True)`` and the default (pybind callback) route of the same
  model, and ``parameterized.GraphBuilder.compute_moments``;
- Python ``_continuous_to_discrete_moments`` on the continuous moments;
- ``phasic::Graph::moments`` / variance / covariance (and their discrete
  forms) through the C++ test module ``_cpp_p4_fixture.cpp``;
- the generated C++ of ``moments_from_graph``; the constant
  ``pmf_from_graph`` (its ``pmf_from_cpp`` route);
- ``expectation`` on a discretized graph (OI-078); matrix export
  (``as_matrices``); the discrete refusals' types and messages.

usage: python -E -s tests/pytest/_golden_p4.py --out FILE
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _golden_common import Cell, Group, outcome, run_generator  # noqa: E402

GENERATOR = "golden_p4"
CLASSES = {}
HERE = os.path.dirname(os.path.abspath(__file__))
K = 25
TIMES = [0.5, 1.0, 2.0]
JUMPS = [1, 2, 5]
THETA = {"cont": {"coalescent": [1.3], "two_island": [1.0, 0.5], "chain": [2.0]},
         "dph": {"coalescent": [0.05], "two_island": [0.01, 0.005], "chain": [0.2]}}
# was_dph: discretize(rate) appends one slot (the rate); theta = cont theta + [rate]
WASDPH_RATE = 10.0


def _model(name):
    import _golden_models as M
    if name == "coalescent":
        return M.coalescent(6)
    if name == "two_island":
        return M.two_island(3)
    return M.chain((1.0, 1.5), param=True)   # one parameter, coefficients 1 and 1.5


def _graph(name, kind):
    g = _model(name)
    if kind == "dph":
        g.is_discrete = True
        th = THETA["dph"][name]
    elif kind == "wasdph":
        g = g.discretize(WASDPH_RATE)
        th = THETA["cont"][name] + [WASDPH_RATE]
    else:
        th = THETA["cont"][name]
    return g, th


def _rewards(n):
    import numpy as np
    r1 = np.zeros(n)
    r1[1::2] = 1.0
    r1[2::3] += 2.0
    r2 = np.ones(n)
    r2[0] = 0.0
    return r1, np.stack([r1, r2])


def _cpp_module():
    import ctypes
    import glob
    import cppimport
    import phasic
    if hasattr(os, "RTLD_GLOBAL"):
        so = glob.glob(os.path.join(os.path.dirname(phasic.__file__), "phasic_pybind*.so"))
        ctypes.CDLL(so[0], mode=os.RTLD_NOW | os.RTLD_GLOBAL)
    return cppimport.imp_from_filepath(os.path.join(HERE, "_cpp_p4_fixture.cpp"),
                                       "_cpp_p4_fixture")


def core_cell(name, kind):
    """pybind, FFI, GraphBuilder and the Python correction."""
    def fn():
        import json
        import jax.numpy as jnp
        import numpy as np
        import phasic
        from phasic import Graph
        from phasic.ffi_wrappers import _make_json_serializable
        g, th = _graph(name, kind)
        disc = kind != "cont"
        r1, r2 = _rewards(g.vertices_length())
        out = {"vertices": g.vertices_length(), "param_length": int(g.param_length()),
               "is_discrete": bool(g.is_discrete)}
        out["update_weights"] = outcome(lambda: g.update_weights(th))
        pyb = {}
        for lab, rw in (("none", []), ("1d", r1)):
            pyb[f"moments_{lab}"] = outcome(lambda rw=rw: g.moments(K, rewards=rw, discrete=disc))
            if disc:
                pyb[f"moments_plain_call_{lab}"] = outcome(lambda rw=rw: g.moments(K, rewards=rw))
            pyb[f"expectation_{lab}"] = outcome(lambda rw=rw: g.expectation(rewards=rw))
            pyb[f"variance_{lab}"] = outcome(lambda rw=rw: g.variance(rewards=rw))
        pyb["moments_2d"] = outcome(lambda: g.moments(4, rewards=r2, discrete=disc))
        pyb["covariance_2d"] = outcome(lambda: g.covariance(r2[0], r2[1]))
        # Graph.covariance(r1) with rewards2 omitted is NOT called: the pybind
        # _covariance / _covariance_discrete read rewards2[i] from an empty
        # vector and segfault (phasic_pybind.cpp:322, :411; Batch 1 finding).
        pyb["moments_discrete_flag_on_continuous"] = outcome(lambda: g.moments(2, discrete=True)) \
            if not disc else None
        out["pybind"] = pyb
        cont = outcome(lambda: g.moments(K))
        if disc and "ok" in cont:
            out["python_continuous_to_discrete"] = outcome(
                lambda: phasic._continuous_to_discrete_moments(np.asarray(g.moments(K))))
        P = int(g.param_length())
        at = jnp.asarray(JUMPS if disc else TIMES, dtype=jnp.float64)
        thj = jnp.asarray(th, dtype=jnp.float64)
        ffi = {}
        for route, use_ffi in (("ffi", True), ("default", False)):
            for lab, rw in (("none", None), ("1d", r1)):
                def one(use_ffi=use_ffi, rw=rw):
                    m = Graph.pmf_and_moments_from_graph(_graph(name, kind)[0], nr_moments=K,
                                                         discrete=disc, theta_dim=P,
                                                         use_ffi=use_ffi)
                    kw = {} if rw is None else {"rewards": jnp.asarray(rw)}
                    pmf, mom = m(thj, at, **kw)
                    return {"pmf": pmf, "moments": mom}
                ffi[f"{route}_{lab}"] = outcome(one)

        def mv():
            m = Graph.pmf_and_moments_from_graph_multivariate(_graph(name, kind)[0], nr_moments=4,
                                                              discrete=disc, theta_dim=P)
            pmf, mom = m(thj, at, rewards=jnp.asarray(r2))
            return {"pmf": pmf, "moments": mom}
        ffi["multivariate_2d"] = outcome(mv)
        out["model"] = ffi

        def gb():
            from phasic.phasic_pybind import parameterized
            h = _graph(name, kind)[0]
            js = json.dumps(_make_json_serializable(h.serialize(theta_dim=P)))
            b = parameterized.GraphBuilder(js)
            return b.compute_moments(np.asarray(th, np.float64), K)
        out["graph_builder"] = outcome(gb)
        return out
    return fn


def jit_cell(name, kind):
    """phasic::Graph through the C++ module, generated C++ routes."""
    def fn():
        import jax.numpy as jnp
        from phasic import Graph
        g, th = _graph(name, kind)
        g.update_weights(th)
        disc = kind != "cont"
        r1, r2 = _rewards(g.vertices_length())
        out = {}
        cpp = _cpp_module()
        c = {}
        for lab, rw in (("none", []), ("1d", list(r1))):
            c[f"moments_{lab}"] = outcome(lambda rw=rw: cpp.moments(g, K, rw))
            c[f"expectation_{lab}"] = outcome(lambda rw=rw: cpp.expectation(g, rw))
            c[f"variance_{lab}"] = outcome(lambda rw=rw: cpp.variance(g, rw))
            c[f"expectation_discrete_{lab}"] = outcome(lambda rw=rw: cpp.expectation_discrete(g, rw))
            c[f"variance_discrete_{lab}"] = outcome(lambda rw=rw: cpp.variance_discrete(g, rw))
        c["covariance_2d"] = outcome(lambda: cpp.covariance(g, list(r2[0]), list(r2[1])))
        c["covariance_discrete_2d"] = outcome(
            lambda: cpp.covariance_discrete(g, list(r2[0]), list(r2[1])))
        c["covariance_discrete_one_reward"] = outcome(lambda: cpp.covariance_discrete(g, list(r1), []))
        out["cpp_graph"] = c
        if kind == "cont":
            def mfg():
                m = Graph.moments_from_graph(_graph(name, kind)[0], nr_moments=K)
                return m(jnp.asarray(th, dtype=jnp.float64))
            out["moments_from_graph"] = outcome(mfg)

        return out
    return fn


def constant_cells():
    """Constant (non-parameterized) graphs: the pmf_from_cpp route of
    pmf_from_graph, matrix export, expectation on a discretized graph."""
    def fn():
        import jax.numpy as jnp
        import _golden_models as M
        from phasic import Graph
        out = {}
        for kind in ("cont", "dph"):
            g = M.chain((2.0, 3.0)) if kind == "cont" else M.chain((0.2, 0.3))
            if kind == "dph":
                g.is_discrete = True

            def pfg(g=g, kind=kind):
                m = Graph.pmf_from_graph(g, discrete=(kind == "dph"))
                return m(jnp.asarray(JUMPS if kind == "dph" else TIMES, dtype=jnp.float64))
            out[f"pmf_from_graph_constant_{kind}"] = outcome(pfg)

            def mats(g=g):
                m = g.as_matrices()
                return {"states": m.states, "sim": m.sim, "ipv": m.ipv, "indices": m.indices}
            out[f"as_matrices_{kind}"] = outcome(mats)
        d = M.coalescent(5)
        d.update_weights([1.3])
        out["discretize_after_update_weights"] = outcome(
            lambda: d.discretize(10.0).param_length())

        def disc_exp():
            h = M.coalescent(5).discretize(10.0)
            h.update_weights([1.3, 10.0])
            return {"expectation": h.expectation(), "is_discrete": bool(h.is_discrete),
                    "moments2": h.moments(2, discrete=True)}
        out["expectation_on_discretized_OI078"] = outcome(disc_exp)
        return out
    return [Cell("constant_graphs", {"pmf_from_graph_constant_cont": "libm",
                                     "pmf_from_graph_constant_dph": "libm", "*": "elim"},
                 {"weight_mode": "constant", "kind": "continuous", "rewards": "none",
                  "exposure": "no", "route": "plain"}, fn)]


def _axes(name, kind, rewards="none"):
    return {"weight_mode": "linear",
            "kind": {"cont": "continuous", "dph": "native_dph", "wasdph": "was_dph"}[kind],
            "rewards": rewards, "exposure": "no", "route": "plain", "model": name}


CORPUS = [(n, k) for n in ("coalescent", "two_island", "chain") for k in ("cont", "dph", "wasdph")]
CLS = {"pmf": "libm", "*": "elim"}

GROUPS = [
    Group("core", lambda: [Cell(f"{n}_{k}", CLS, _axes(n, k, ["none", "1d", "2d"]), core_cell(n, k))
                           for n, k in CORPUS]),
    Group("cpp", lambda: [Cell(f"{n}_{k}", CLS, _axes(n, k, ["none", "1d", "2d"]), jit_cell(n, k))
                          for n, k in CORPUS]),
    Group("constant", constant_cells),
]

if __name__ == "__main__":
    sys.exit(run_generator(__file__))
