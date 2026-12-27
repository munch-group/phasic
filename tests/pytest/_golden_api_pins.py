"""API pins (refactor phase 1, §4.8 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md; done-criterion 2).

Groups (platform-independent, exact):
- ``pickling``: pickling a Graph raises TypeError.
- ``wrap``: ``Graph(g)`` semantics for every graph of the routing corpus:
  each attribute the inference layer reads, on the wrap and on the source,
  right after the wrap and after an assignment on either.
- ``cache_roundtrip``: a callback-mode graph through serialize /
  from_serialized and through the on-disk GraphCache (a temporary
  directory), then a likelihood built from it: it raises.
- ``warnings``: each live ``warnings.warn`` site of the census triggered
  once, with every warning it emits (category, normalised message).
- ``pickles``: pickle round trips of StateIndexer and its parts and of the
  SVGD / MCMC result dicts (a tiny fit), recorded as summaries; with
  ``--write-pickles DIR`` the pickles are also written there (the
  committed old pickles, data/pickles/).

The graph-cache key pin is separate (test_gate_api_pins.py computes it
in-process against data/graph_cache_keys.json; ``--cache-keys FILE``
writes that file).

usage: python -E -s tests/pytest/_golden_api_pins.py --out FILE
"""
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _golden_common import Cell, Group, normalise_message, outcome, run_generator  # noqa: E402

GENERATOR = "api_pins"
CLASSES = {}
DEFAULT_PERTURB = 0
HERE = os.path.dirname(os.path.abspath(__file__))
N = 4
START = [N, 0, 0, 0]

WRAP_ATTRS = ("is_discrete", "_weight_mode", "weight_mode", "weight_callback", "weight_formula",
              "get_was_dph", "_joint_prob_base_graph_indexer", "_joint_stop_prob_graph",
              "_indexer", "param_length")


def _cell(name, fn):
    return Cell(name, "exact", {"route": "plain"}, fn)


# ---- pickling ---------------------------------------------------------------
def pickling():
    import pickle
    import _golden_models as M
    from phasic import Graph
    return {"param_graph": outcome(lambda: pickle.dumps(M.coalescent(N))),
            "int_graph": outcome(lambda: pickle.dumps(Graph(1))),
            "wrapped_graph": outcome(lambda: pickle.dumps(Graph(M.coalescent(N))))}


# ---- wrap semantics ---------------------------------------------------------
def _attr(g, a):
    def get():
        v = getattr(g, a)
        if callable(v) and a in ("get_was_dph", "param_length"):
            v = v()
        if v is None or isinstance(v, (bool, int, float, str)):
            return v
        return f"<{type(v).__name__}>"
    return outcome(get)


def _attrs(g):
    return {a: _attr(g, a) for a in WRAP_ATTRS}


def wrap_cell(name, build):
    """Graph(g) for one corpus graph: attributes of wrap and source after the
    wrap, and after an assignment on either (each scenario its own outcome)."""
    def fn():
        from phasic import Graph

        def scenario(assign):
            def run():
                src = build()
                w = Graph(src)
                if assign is not None:
                    side, attr, value = assign
                    target = w if side == "wrap" else src
                    setattr(target, attr, value(target))
                return {"source": _attrs(src), "wrap": _attrs(w)}
            return outcome(run)
        flip = lambda g: not bool(getattr(g, "is_discrete", False))  # noqa: E731
        return {"after_wrap": scenario(None),
                "after_assign_is_discrete_on_wrap": scenario(("wrap", "is_discrete", flip)),
                "after_assign_is_discrete_on_source": scenario(("source", "is_discrete", flip)),
                "after_assign_weight_mode_on_wrap": scenario(("wrap", "weight_mode", lambda g: "log")),
                "after_assign_weight_mode_on_source": scenario(("source", "weight_mode", lambda g: "log"))}
    return fn


def wrap_cells():
    import _golden_routing as R
    return [_cell(name, wrap_cell(name, build)) for name, (build, _kind) in R.corpus().items()]


# ---- callback-mode cache round trip ----------------------------------------
def cache_roundtrip():
    import tempfile
    import jax.numpy as jnp
    import _golden_models as M
    from phasic import Graph
    from phasic.graph_cache import GraphCache

    def cb_graph():
        g = M.two_island(3)
        g.weight_callback = lambda t, c: c[0] * t[0] + c[1] * t[1]
        return g

    def lik(g):
        """'ok' or the raise (values are platform-dependent; not recorded)."""
        def run():
            m = Graph.pmf_from_graph(g)
            return m(jnp.array([1.0, 0.5]), jnp.array([0.5, 1.0]))
        r = outcome(run)
        return "ok" if "ok" in r else r["raise"]

    out = {"before": lik(cb_graph())}

    def ser_rt():
        g = cb_graph()
        h = Graph.from_serialized(g.serialize())
        return {"weight_mode": getattr(h, "_weight_mode", None),
                "weight_callback_is_none": h.weight_callback is None, "pmf": lik(h)}
    out["serialize_from_serialized"] = outcome(ser_rt)

    def disk_rt():
        d = tempfile.mkdtemp(prefix="p1pins_cache_")
        cache = GraphCache(d, create=True)
        g = cb_graph()
        digest = "ab" * 32
        cache.save(g, digest, {"cache_key": "pin", "callback_name": None})
        h = cache.load(digest)
        return {"weight_mode": getattr(h, "_weight_mode", None),
                "weight_callback_is_none": h.weight_callback is None, "pmf": lik(h)}
    out["graph_cache_save_load"] = outcome(disk_rt)
    return out


# ---- warnings ---------------------------------------------------------------
def _caught(fn):
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        res = outcome(fn)
    return {"result": "raise" if "raise" in res else "ok",
            "warnings": sorted({f"{x.category.__name__}: {normalise_message(x.message)}" for x in w})}


def _sub(code, env=None, drop=()):
    """Run code in a fresh interpreter; it prints WARN lines. drop: variables
    removed from the inherited environment."""
    pre = ("import warnings, sys\nwarnings.simplefilter('always')\n"
           "_w = []\nwarnings.showwarning = lambda m, c, *a, **k: _w.append(f'{c.__name__}: {m}')\n")
    post = "\nfor x in _w:\n    print('WARN', x.replace(chr(10), ' '))\n"
    r = subprocess.run([sys.executable, "-E", "-s", "-c", pre + code + post],
                       env={k: v for k, v in dict(os.environ, **(env or {})).items() if k not in drop},
                       capture_output=True, text=True, timeout=300)
    return {"rc": r.returncode,
            "warnings": sorted({normalise_message(x[5:]) for x in r.stdout.splitlines() if x.startswith("WARN ")})}


def warning_triggers():
    import numpy as np
    import _golden_models as M
    import phasic
    import phasic.cache
    import phasic.state_indexing
    import phasic.svgd
    import phasic.svgd_config
    from phasic import Graph

    def jpg_mutation_rate():
        import _golden_routing as R
        g, idx = R._coal_indexed(3)
        return g.joint_prob_graph(idx, reward_limit=2, mutation_rate=0.01)

    def cfg(**kw):
        from phasic.svgd_config import from_svgd_call, validate
        g = kw.pop("graph")
        validate(from_svgd_call(g, kw.pop("obs"), **kw))

    def joint_graph():
        import _golden_routing as R
        return R.corpus()["joint_prob_cont"][0]()

    def joint_obs(g):
        import _golden_routing as R
        return R._observations(g, "joint")

    def nested():
        from types import SimpleNamespace
        from phasic.model_selection import _check_nested_fixed
        a = SimpleNamespace(theta_dim=2, fixed_mask=None)
        _check_nested_fixed(a, a, False)

    def rhat():
        from phasic.mcmc import MCMC
        obj = MCMC.__new__(MCMC)
        obj.is_fitted = True
        obj.n_chains = 1
        obj.theta_dim = 1
        return MCMC.rhat(obj)

    def svgd_obj(**kw):
        import jax.numpy as jnp
        from phasic.svgd import SVGD
        g = M.coalescent(N)
        model = Graph.pmf_and_moments_from_graph(g, nr_moments=2)
        return SVGD(model, jnp.array([0.5, 1.0, 2.0]), theta_dim=1, n_particles=4, n_iterations=2,
                    seed=1, progress=False, **kw)

    def data_prior_no_converge():
        # the estimator's own result decides; force one that did not converge
        from types import SimpleNamespace
        from phasic.svgd import DataPrior
        g = M.coalescent(N)
        g.method_of_moments = lambda *a, **k: SimpleNamespace(
            prior=None, success=False, message="p1 pin: forced non-convergence")
        return DataPrior(g, np.array([0.5, 1.0, 2.0]))

    def branching():
        # start -> a; a -> b, a -> c: a reward on b alone is visited with
        # probability 1/2, so the reward-transformed law has an atom at 0
        g = Graph(1)
        s = g.starting_vertex()
        a, b, c = (g.find_or_create_vertex([k]) for k in (3, 2, 1))
        s.add_edge(a, 1.0)
        a.add_edge(b, 1.0)
        a.add_edge(c, 1.0)
        r = np.zeros(g.vertices_length())
        r[b.index()] = 1.0
        return g, r

    T = {
        "_graph_reward_validation._validate_rewards[warn mode]": lambda: (
            lambda g, r: Graph._validate_rewards(g, r))(*branching()),
        "__init__.<module>[PHASIC_DISABLE_GRAPH_CACHE]": lambda: _sub(
            "import phasic", env={"PHASIC_DISABLE_GRAPH_CACHE": "1"}),
        "__init__._ensure_jax_active[x64 after jax import]": lambda: _sub(
            "import jax, jax.numpy as jnp\nx = jnp.ones(2)\nimport phasic\n"
            "import sys; sys.path.insert(0, %r)\nimport _golden_models as M\n"
            "from phasic import Graph\nm = Graph.pmf_from_graph(M.coalescent(4))\n" % HERE,
            # the launcher exports JAX_ENABLE_X64=1, which would switch x64 on
            # at the jax import and leave nothing to warn about
            drop=("JAX_ENABLE_X64",)),
        "__init__.Graph.__init__[cache_trace kwarg]": lambda: Graph(1, cache_trace=True),
        "__init__.Graph.hierarchical": lambda: M.coalescent(N).hierarchical,
        "__init__.Graph.compute_trace": lambda: M.coalescent(N).compute_trace(),
        "__init__.Graph.joint_prob_graph[mutation_rate]": jpg_mutation_rate,
        "mcmc.MCMC.rhat[one chain]": rhat,
        "model_selection._violate[identical fixed masks]": nested,
        "cache.clear_trace_cache": lambda: phasic.cache.clear_trace_cache(),
        "cache.trace_cache_info": lambda: phasic.cache.trace_cache_info(),
        "state_indexing.StateSpace.__init__": lambda: phasic.state_indexing.StateSpace(
            [phasic.state_indexing.Property("a", max_value=2)], "s"),
        "state_indexing.StateSpace.size": lambda: phasic.state_indexing.StateSpace(
            [phasic.state_indexing.Property("a", max_value=2)], "s").size,
        "svgd._warn_deprecated[_compute_hpd alpha]": lambda: phasic.svgd._compute_hpd(
            np.arange(20.0), alpha=0.1),
        "svgd._compute_hpd[1 sample]": lambda: phasic.svgd._compute_hpd(np.array([1.0])),
        "svgd._compute_hpd[5 samples]": lambda: phasic.svgd._compute_hpd(np.arange(5.0)),
        "svgd.DataPrior.__init__[no convergence]": data_prior_no_converge,
        "svgd.SVGD.__init__[parallel pmap, 1 device]": lambda: svgd_obj(parallel="pmap"),
        "svgd.SVGD.__init__[precompile]": lambda: svgd_obj(precompile=False),
        "svgd_config.assume": lambda: phasic.svgd_config.assume("p1 pin: an assumption"),
        "svgd_config._check_R11_exposure_with_2d_rewards_warns": lambda: (lambda g: cfg(
            graph=g, obs=np.array([0.5, 1.0]), rewards=np.ones((2, g.vertices_length())),
            exposure=np.ones(2), exposure_param_index=0))(M.coalescent(N)),
        "svgd_config._check_R13_fisher_preconditioner_with_joint_prob_warns": lambda: (lambda g: cfg(
            graph=g, obs=joint_obs(g), preconditioner="fisher"))(joint_graph()),
        "svgd_config._check_R27_nr_moments_ignored_on_joint_prob": lambda: (lambda g: cfg(
            graph=g, obs=joint_obs(g), nr_moments=3))(joint_graph()),
    }
    return T


# triggers that run in a fresh interpreter (import-time warnings); they
# return their own record
SUBPROCESS_TRIGGERS = {
    "__init__.<module>[PHASIC_DISABLE_GRAPH_CACHE]",
    "__init__._ensure_jax_active[x64 after jax import]",
}


def site_of(trigger):
    """(file, enclosing qualname) of the warnings.warn site a trigger fires:
    trigger names are '<module>.<qualname>[detail]'."""
    base = trigger.split("[", 1)[0]
    mod, qual = base.split(".", 1)
    return f"{mod}.py", qual


# the message of each trigger's own site (a trigger passing only through some
# other warning, e.g. a numpy overflow, does not count)
EXPECT = {
    "_graph_reward_validation._validate_rewards[warn mode]": "accumulate zero reward",
    "__init__.<module>[PHASIC_DISABLE_GRAPH_CACHE]": "PHASIC_DISABLE_GRAPH_CACHE no longer",
    "__init__._ensure_jax_active[x64 after jax import]": "phasic enabled jax_enable_x64",
    "__init__.Graph.__init__[cache_trace kwarg]": "Graph(cache_trace=...)",
    "__init__.Graph.hierarchical": "'hierarchical' property is deprecated",
    "__init__.Graph.compute_trace": "Graph.compute_trace() is deprecated",
    "__init__.Graph.joint_prob_graph[mutation_rate]": "joint_prob_graph(mutation_rate=...)",
    "mcmc.MCMC.rhat[one chain]": "R-hat requires at least 2 chains",
    "model_selection._violate[identical fixed masks]": "identical fixed_mask",
    "cache.clear_trace_cache": "clear_trace_cache() is deprecated",
    "cache.trace_cache_info": "trace_cache_info() is deprecated",
    "state_indexing.StateSpace.__init__": "StateSpace is deprecated",
    "state_indexing.StateSpace.size": "StateSpace.size is deprecated",
    "svgd._warn_deprecated[_compute_hpd alpha]": "_compute_hpd(alpha=...) is deprecated",
    "svgd._compute_hpd[1 sample]": "requires at least 2 samples",
    "svgd._compute_hpd[5 samples]": "computed from only 5 samples",
    "svgd.DataPrior.__init__[no convergence]": "did not converge",
    "svgd.SVGD.__init__[parallel pmap, 1 device]": "parallel='pmap' requested",
    "svgd.SVGD.__init__[precompile]": "precompile parameter is deprecated",
    "svgd_config.assume": "p1 pin: an assumption",
    "svgd_config._check_R11_exposure_with_2d_rewards_warns": "exposure + 2D rewards",
    "svgd_config._check_R13_fisher_preconditioner_with_joint_prob_warns": "preconditioner='fisher'",
    "svgd_config._check_R27_nr_moments_ignored_on_joint_prob": "is ignored for joint-probability",
}


def warning_cells():
    T = warning_triggers()
    assert SUBPROCESS_TRIGGERS <= set(T) and set(EXPECT) == set(T)

    def checked(name, fn):
        def run():
            rec = fn() if name in SUBPROCESS_TRIGGERS else _caught(fn)
            rec["own_site_seen"] = any(EXPECT[name] in w for w in rec["warnings"])
            if not rec["own_site_seen"]:
                # recorded, not fatal, so one run shows every broken trigger;
                # test_every_trigger_warns rejects it
                print(f"warning trigger {name} did not reach its site: {rec}", file=sys.stderr)
            return rec
        return run
    return [_cell(name, checked(name, fn)) for name, fn in sorted(T.items())]


# ---- pickle round trips -----------------------------------------------------
def _summary(x):
    import numpy as np
    if isinstance(x, dict):
        return {str(k): _summary(v) for k, v in sorted(x.items(), key=lambda kv: str(kv[0]))}
    if isinstance(x, (list, tuple)):
        return [_summary(v) for v in x]
    if hasattr(x, "shape") and hasattr(x, "dtype"):
        a = np.asarray(x)
        return {"type": type(x).__name__, "dtype": str(a.dtype), "shape": list(a.shape),
                "values": a.tolist() if a.size <= 64 else None}
    if isinstance(x, (bool, int, float, str)) or x is None:
        return x
    return f"<{type(x).__name__}>"


def pickle_objects():
    import jax.numpy as jnp
    import _golden_models as M
    from phasic import Graph
    from phasic.state_indexing import Property, PropertySet, StateIndexer
    from phasic.svgd import SVGD
    from phasic.mcmc import MCMC
    prop = Property("descendants", min_value=1, max_value=4)
    pset = PropertySet("lineages", [Property("descendants", min_value=1, max_value=4),
                                    Property("pop", min_value=0, max_value=1)])
    idx = StateIndexer(lineages=[Property("descendants", min_value=1, max_value=4),
                                 Property("pop", min_value=0, max_value=1)])
    objs = {"Property": prop, "PropertySet": pset, "StateIndexer": idx}
    g = M.coalescent(N)
    model = Graph.pmf_and_moments_from_graph(g, nr_moments=2)
    obs = jnp.array([0.5, 1.0, 2.0, 0.7])
    s = SVGD(model, obs, theta_dim=1, n_particles=4, n_iterations=3, seed=1, progress=False,
             learning_rate=0.01)
    s.optimize()
    objs["SVGD.get_results"] = s.get_results()
    mc = MCMC(model, obs, theta_dim=1, n_samples=5, burn_in=2, n_chains=2, seed=1, progress=False)
    mc.run()
    objs["MCMC.get_results"] = mc.get_results()
    return objs


def _probe(name, o):
    """A behavioural summary of an object (what a round trip must keep)."""
    if name == "StateIndexer":
        return {"state_length": int(o.state_length),
                "props_to_index": int(o.lineages.props_to_index(descendants=2, pop=1))}
    if name in ("Property", "PropertySet"):
        return {k: _summary(v) for k, v in sorted(vars(o).items()) if not k.startswith("__")}
    return _summary(o)


def _structure(x):
    """A summary without its float values (the record is platform-independent;
    SVGD / MCMC results are floats from a fit)."""
    if isinstance(x, dict):
        return {k: _structure(v) for k, v in x.items() if k != "values"}
    if isinstance(x, list):
        return [_structure(v) for v in x]
    return "<float>" if isinstance(x, float) else x


def pickles():
    """Round trip of each object: the summary after equals the one before
    (compared here, exactly, in one process), and its structure. With
    P1_WRITE_PICKLES=DIR (absolute) the pickles and their full summaries
    (DIR/<name>.pkl, DIR/<name>.json) are written: the committed old pickles
    of test_gate_api_pins.test_old_pickles_load."""
    import json as _json
    import pickle
    wdir = os.environ.get("P1_WRITE_PICKLES")
    objs = pickle_objects()
    out = {}
    for name, o in objs.items():
        def rt(name=name, o=o):
            from _golden_common import encode
            before = encode(_probe(name, o))
            after = encode(_probe(name, pickle.loads(pickle.dumps(o))))
            return {"equal": before == after, "structure": _structure(_probe(name, o))}
        out[name] = outcome(rt)
        # an object that cannot be pickled (StateIndexer today: its
        # IndexResult class is made at run time) is pinned by its raise
        if wdir and "ok" in out[name]:
            from _golden_common import encode
            os.makedirs(wdir, exist_ok=True)
            with open(os.path.join(wdir, f"{name}.pkl"), "wb") as f:
                pickle.dump(o, f, protocol=4)
            with open(os.path.join(wdir, f"{name}.json"), "w") as f:
                _json.dump(encode(_probe(name, o)), f, indent=1, sort_keys=True)
                f.write("\n")
    return out


# ---- graph-cache keys (used by the test and --cache-keys) ------------------
def cache_key_corpus():
    import _cache_key_corpus as C
    from phasic.state_indexing import Property, StateIndexer

    def ix(n):
        return StateIndexer(lineages=[Property("descendants", min_value=1, max_value=n)])
    return {
        "plain_constant": ("k", C.coal, {}),
        "plain_parameterized": ("k", C.coal_param, {}),
        "other_entry_name": ("k2", C.coal_param, {}),
        "closure_2": ("k", C.make_closure(2.0), {}),
        "closure_3": ("k", C.make_closure(3.0), {}),
        "kwargs_scale_2": ("k", C.coal_kw, {"scale": 2.0}),
        "kwargs_scale_3": ("k", C.coal_kw, {"scale": 3.0}),
        "theta_dim_1": ("k", C.coal_param, {"theta_dim": 1}),
        "indexer_3": ("k", C.coal_param, {"indexer": ix(3)}),
        "indexer_4": ("k", C.coal_param, {"indexer": ix(4)}),
    }


def cache_keys(build="BUILD-PINNED", numpy_version="NUMPY-PINNED"):
    """Digests as Graph(cb, ipv, cache_key=..., **kw) computes them, with the
    build id and numpy version replaced by fixed strings."""
    import numpy
    import phasic
    from phasic import callback_hash as ch
    import _cache_key_corpus as C
    old_b, old_n = ch._phasic_build_id, numpy.__version__
    ch._phasic_build_id = lambda: build
    numpy.__version__ = numpy_version
    try:
        return {name: ch.cache_entry_key(key, phasic._callback([(C.START, 1.0)])(cb), **kw)
                for name, (key, cb, kw) in cache_key_corpus().items()}
    finally:
        ch._phasic_build_id, numpy.__version__ = old_b, old_n


GROUPS = [
    Group("pickling", lambda: [_cell("pickle_graph", pickling)]),
    Group("wrap", wrap_cells),
    Group("cache_roundtrip", lambda: [_cell("callback_mode", cache_roundtrip)]),
    Group("warnings", warning_cells),
    Group("pickles", lambda: [_cell("round_trips", pickles)]),
]

if __name__ == "__main__":
    if "--cache-keys" in sys.argv:
        i = sys.argv.index("--cache-keys")
        path = sys.argv[i + 1]
        doc = json.load(open(path)) if os.path.exists(path) else {}
        doc[f"py{sys.version_info[0]}.{sys.version_info[1]}"] = cache_keys()
        with open(path, "w") as f:
            json.dump(doc, f, indent=1, sort_keys=True)
            f.write("\n")
        print("wrote", path)
        sys.exit(0)
    if "--write-pickles" in sys.argv:
        i = sys.argv.index("--write-pickles")
        os.environ["P1_WRITE_PICKLES"] = os.path.abspath(sys.argv[i + 1])
        del sys.argv[i:i + 2]
    sys.exit(run_generator(__file__))
