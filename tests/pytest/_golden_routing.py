"""Routing-gate baseline (refactor phase 1, §4.4 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

Corpus: one graph per kind (standard continuous, native DPH, was_dph from
``discretize()``, joint_prob continuous and discrete, joint_stop_prob) and
per buildable weight mode (linear, log, formula, callback) on the standard
kind; the ``Graph(g)`` wrap of each; a graph built by the cppimport module
of ``test_cpp_from_callback.py``. The epoch/daisy route is a call variant
(``epoch_starts=``) on the joint graphs.

Recorded per graph (all exact: strings, bools, ints):
- ``_classify_graph_kind(g)``;
- ``from_svgd_call`` with fixed observations of the kind's shape, with no
  extra kwargs, ``weight_formula=``, ``callback=``, 1-D and 2-D ``rewards=``,
  ``exposure=`` (alone and with 1-D rewards), and (joint) ``epoch_starts=``
  alone and with ``exposure=``: the fields (and ``svgd_config.validate``'s
  outcome on that config) graph_kind, is_discrete, graph_was_dph,
  effective_weight_mode;
- ``method_of_moments`` with rewards none / 1-D / 2-D: which ``Graph``
  classmethod it calls and with which routing arguments, captured by a spy
  that raises after recording, so no fit runs (or the refusal);
- ``probability_matching``: whether it raises (and its message) or reaches
  ``compute_sojourn_times_ffi``, and with which arguments;
- the ``DataPrior`` branch (svgd.py, ``is_joint``): which of
  ``method_of_moments`` / ``probability_matching`` it calls.

usage: python -E -s tests/pytest/_golden_routing.py --out FILE
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _golden_common import Cell, Group, normalise_message, run_generator  # noqa: E402

GENERATOR = "routing_gate"
CLASSES = {}
HERE = os.path.dirname(os.path.abspath(__file__))
MUTATION = 0.01


class _Stop(Exception):
    """Raised by a spy after it has recorded its call."""


def _describe(x):
    import numpy as np
    if x is None or isinstance(x, (bool, int, str)):
        return x
    if isinstance(x, float):
        return x.hex()
    if isinstance(x, dict):
        return {str(k): _describe(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)):
        return [_describe(v) for v in x]
    if hasattr(x, "shape") and hasattr(x, "dtype"):
        return {"array": list(np.shape(x)), "dtype": str(np.asarray(x).dtype)}
    return f"<{type(x).__name__}>"


def _run(fn):
    """'route' if a spy stopped the call, else the refusal, else 'returned'."""
    try:
        fn()
        return {"returned": True}
    except _Stop:
        return {"stopped_by_spy": True}
    except Exception as e:  # noqa: BLE001 -- the refusal is the record
        return {"raise": f"{type(e).__name__}: {normalise_message(e)}"}


class Spies:
    """Patch the routing targets; every call is logged, then _Stop."""

    def __init__(self):
        import phasic
        import phasic.ffi_wrappers as fw
        self.log = []
        G = phasic.Graph
        self._restore = []

        def cm(name):
            orig = G.__dict__[name]

            def spy(klass, graph, *a, **k):
                self.log.append({"call": f"Graph.{name}", "args": _describe(list(a)),
                                 "kwargs": _describe(k)})
                raise _Stop()
            setattr(G, name, classmethod(spy))
            self._restore.append((G, name, orig))

        def meth(name):
            orig = G.__dict__[name]

            def spy(graph, *a, **k):
                self.log.append({"call": f"graph.{name}", "kwargs": _describe(k)})
                raise _Stop()
            setattr(G, name, spy)
            self._restore.append((G, name, orig))

        cm("pmf_and_moments_from_graph")
        cm("pmf_and_moments_from_graph_multivariate")
        orig = fw.compute_sojourn_times_ffi

        def sojourn_spy(*a, **k):
            self.log.append({"call": "compute_sojourn_times_ffi",
                             "args": _describe([x for x in a if not isinstance(x, str)]),
                             "serialized_is_str": isinstance(a[0], str) if a else None,
                             "kwargs": _describe(k)})
            raise _Stop()
        fw.compute_sojourn_times_ffi = sojourn_spy
        self._restore.append((fw, "compute_sojourn_times_ffi", orig))
        self.meth = meth

    def take(self):
        """The calls since the last take, identical consecutive calls collapsed
        with a count (probability_matching's initial-guess grid search calls
        the objective once per grid point and swallows every exception,
        probability_matching.py:146, so the spy fires many times)."""
        out = []
        for entry in self.log:
            if out and {k: v for k, v in out[-1].items() if k != "count"} == entry:
                out[-1]["count"] += 1
            else:
                out.append({**entry, "count": 1})
        self.log = []
        return out

    def restore(self):
        for obj, name, orig in reversed(self._restore):
            setattr(obj, name, orig)
        self._restore = []


# --------------------------------------------------------------------------
# Corpus
# --------------------------------------------------------------------------

def _cpp_graph():
    import ctypes
    import glob
    import phasic
    import cppimport
    if hasattr(os, "RTLD_GLOBAL"):
        so = glob.glob(os.path.join(os.path.dirname(phasic.__file__), "phasic_pybind*.so"))
        ctypes.CDLL(so[0], mode=os.RTLD_NOW | os.RTLD_GLOBAL)
    mod = cppimport.imp_from_filepath(os.path.join(HERE, "_cpp_from_callback_fixture.cpp"),
                                      "_cpp_from_callback_fixture")
    return phasic.Graph(mod.coalescent_param_from_callback(4))


def _coal_indexed(n):
    from phasic import Graph, Property, StateIndexer, with_ipv
    indexer = StateIndexer(lineage=[Property('descendants', min_value=1, max_value=n)])

    @with_ipv([n] + [0] * (n - 1))
    def cb(state, indexer=None):
        transitions = []
        L = indexer.lineage.state_length
        for i in range(L):
            for j in range(i, L):
                p1 = indexer.lineage.index_to_props(i)
                p2 = indexer.lineage.index_to_props(j)
                same = int(i == j)
                if same and state[i] < 2:
                    continue
                if not same and (state[i] < 1 or state[j] < 1):
                    continue
                if p1.descendants + p2.descendants > n:
                    continue
                new = state.copy()
                new[i] -= 1
                new[j] -= 1
                new[indexer.lineage.props_to_index(descendants=p1.descendants + p2.descendants)] += 1
                transitions.append([new, [state[i] * (state[j] - same) / (1 + same)]])
        return transitions
    return Graph(cb, indexer=indexer), indexer


def corpus():
    """name -> (builder, observation kind)."""
    import _golden_models as M

    def std(mode):
        def b():
            g = M.two_island(3, fill=1 if mode == "log" else 0)
            if mode == "log":
                g.weight_mode = "log"
            elif mode == "formula":
                g.weight_formula = "c0*t0*t0 + c1*t1"
            elif mode == "callback":
                g.weight_callback = lambda t, c: c[0] * t[0] + c[1] * t[1]
            return g
        return b

    def dph():
        g = M.two_island(3)
        g.is_discrete = True
        return g

    def wasdph():
        return M.two_island(3).discretize(1.0)

    def joint(disc):
        def b():
            g, idx = _coal_indexed(3)
            return g.joint_prob_graph(idx, reward_limit=2, event_rate_coefficient=MUTATION,
                                      discrete=disc)
        return b

    def stop():
        return joint(False)().joint_stop_prob_graph()

    c = {f"standard_{m}": (std(m), "times") for m in ("linear", "log", "formula", "callback")}
    c["native_dph"] = (dph, "jumps")
    c["was_dph"] = (wasdph, "jumps")
    c["joint_prob_cont"] = (joint(False), "joint")
    c["joint_prob_disc"] = (joint(True), "joint")
    c["joint_stop_prob"] = (stop, "joint")
    c["cppimport"] = (_cpp_graph, "times")
    return c


def _observations(g, kind):
    import numpy as np
    if kind == "times":
        return np.array([0.5, 1.0, 2.0, 3.5])
    if kind == "jumps":
        return np.array([1.0, 2.0, 3.0, 5.0])
    # outcome rows (reward tuples) are the same for every joint kind; the
    # table exists only on the discrete joint graph
    b, idx = _coal_indexed(3)
    d = b.joint_prob_graph(idx, reward_limit=2, event_rate_coefficient=MUTATION, discrete=True)
    d.update_weights([1.0, MUTATION][: d.param_length()])
    table = d.joint_prob_table()
    rows = table[table.columns[:-1]].to_numpy().tolist()
    return [rows[i % len(rows)] for i in range(4)]


def _rewards(g):
    import numpy as np
    n = g.vertices_length()
    r = np.zeros(n)
    r[1::2] = 1.0
    return r, np.stack([r, 2 * r])


def _run_validate(cfg):
    """svgd_config.validate(cfg): 'ok' or the rule's exception (warnings
    are silenced; R11 and R13 only warn)."""
    import warnings
    from phasic.svgd_config import validate
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            validate(cfg)
            return "ok"
        except Exception as e:  # noqa: BLE001
            return f"{type(e).__name__}: {normalise_message(e)}"


def _svgd_fields(cfg):
    return {k: getattr(cfg, k) for k in ("graph_kind", "is_discrete", "graph_was_dph",
                                         "effective_weight_mode", "rewards_kind",
                                         "has_exposure", "has_epoch_starts", "final_read")}


def record(name, build, kind, wrap):
    from phasic import Graph
    from phasic.svgd import DataPrior
    from phasic.svgd_config import _classify_graph_kind, from_svgd_call
    g = build()
    if wrap:
        g = Graph(g)
    obs = _observations(g, kind)
    out = {"kind": _classify_graph_kind(g), "param_length": int(g.param_length())}
    import numpy as np
    r1, r2 = _rewards(g)
    ones = np.ones(len(obs))
    calls = {"plain": {}, "weight_formula": {"weight_formula": "c0*t0"},
             "callback": {"callback": lambda t, c: c[0] * t[0]},
             "rewards_1d": {"rewards": r1}, "rewards_2d": {"rewards": r2},
             "exposure": {"exposure": ones, "exposure_param_index": 0},
             "exposure_rewards_1d": {"exposure": ones, "exposure_param_index": 0, "rewards": r1}}
    if kind == "joint":
        calls["epoch"] = {"epoch_starts": [0.0, 0.5]}
        calls["epoch_exposure"] = {"epoch_starts": [0.0, 0.5], "exposure": ones,
                                   "exposure_param_index": 0}
    fsc = {}
    for label, kw in calls.items():
        try:
            cfg = from_svgd_call(g, obs, **kw)
            fsc[label] = {**_svgd_fields(cfg), "validate": _run_validate(cfg)}
        except Exception as e:  # noqa: BLE001
            fsc[label] = {"raise": f"{type(e).__name__}: {normalise_message(e)}"}
    out["from_svgd_call"] = fsc
    spies = Spies()
    try:
        r1, r2 = _rewards(g)
        mom = {}
        for label, rw in (("none", None), ("1d", r1), ("2d", r2)):
            res = _run(lambda: g.method_of_moments(obs, rewards=rw))
            mom[label] = {**res, "calls": spies.take()}
        out["method_of_moments"] = mom
        fixed = [(1, MUTATION)] if kind == "joint" else None
        res = _run(lambda: g.probability_matching(obs, fixed=fixed))
        out["probability_matching"] = {**res, "calls": spies.take()}
        spies.meth("method_of_moments")
        spies.meth("probability_matching")
        res = _run(lambda: DataPrior(g, obs))
        out["data_prior"] = {**res, "calls": spies.take()}
    finally:
        spies.restore()
    return out


def _axes(name):
    """Corpus-axis tags (§4.7): the routing record of a graph covers method of
    moments with rewards none/1-D/2-D and the svgd routing (incl. the epoch
    leaf on joint graphs)."""
    mode = name.split("_", 1)[1] if name.startswith("standard_") else "linear"
    kind = {"native_dph": "native_dph", "was_dph": "was_dph"}.get(name, "continuous")
    if name.startswith("joint"):
        kind = ["joint", "epoch"]
    return {"weight_mode": mode, "kind": kind, "rewards": ["none", "1d", "2d"],
            "exposure": ["no", "yes"], "route": "plain"}


def cells():
    out = []
    for name, (build, kind) in corpus().items():
        for wrap in (False, True):
            label = f"{name}{'_wrapped' if wrap else ''}"
            out.append(Cell(label, "exact", {**_axes(name), "graph": name, "wrapped": wrap},
                            lambda b=build, k=kind, w=wrap, n=name: record(n, b, k, w)))
    return out


GROUPS = [Group("routing", cells)]

if __name__ == "__main__":
    sys.exit(run_generator(__file__))
