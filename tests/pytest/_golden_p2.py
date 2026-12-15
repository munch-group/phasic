"""Golden fixture for refactor phase 2, trace deletion (phase 1, §4.6 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

- ``names``: the public names phase 2 removes or changes (master plan §3
  "Still reachable in public API"), with their current behaviour where
  cheap: presence and kind of each name; ``get_all_cache_stats()``'s keys
  and value types (the values hold cache paths); ``print_trace_cache_info()``
  output shape (normalised lines); ``is_cache_disabled()``; the deprecated
  ``Graph(cache_trace=...)`` keyword's warning and the ``cache_trace`` /
  ``hierarchical`` / ``trace_valid`` properties on a fresh graph.
- ``oracle``: the D17 oracle (``trace_elimination.record_elimination_trace``
  -> ``evaluate_trace`` / ``instantiate_from_trace``) on its acyclic corpus
  (linear and log, continuous and discrete), so phase 2 shows the oracle
  computes the same after its move under tests/.

usage: python -E -s tests/pytest/_golden_p2.py --out FILE
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _golden_common import Cell, Group, normalise_message, outcome, run_generator  # noqa: E402

GENERATOR = "golden_p2"
CLASSES = {}

NAMES = (
    "phasic.get_trace_cache_stats", "phasic.print_trace_cache_info", "phasic.EliminationTrace",
    "phasic.get_all_cache_stats", "phasic.print_all_cache_info", "phasic.clear_caches",
    "phasic.cache.clear_trace_cache", "phasic.cache.trace_cache_info",
    "phasic.cache.clear_all_caches", "phasic.cache.is_cache_disabled",
    "phasic.trace_serialization.is_cache_disabled", "phasic.trace_elimination",
    "phasic.hierarchical_trace_cache", "phasic.trace_serialization", "phasic.trace_cache",
    "phasic.Graph.compute_trace", "phasic.Graph.cache_trace", "phasic.Graph.hierarchical",
    "phasic.Graph.trace_valid",
)


def _resolve(dotted):
    import importlib
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        try:
            obj = importlib.import_module(".".join(parts[:i]))
        except ImportError:
            continue
        for p in parts[i:]:
            obj = getattr(obj, p)
        return obj
    raise ImportError(dotted)


def _kind(obj):
    import inspect
    if inspect.ismodule(obj):
        return "module"
    if isinstance(obj, property):
        return "property"
    if inspect.isclass(obj):
        return "class"
    if callable(obj):
        return "callable"
    return type(obj).__name__


def names_record():
    import contextlib
    import io
    import warnings
    import phasic
    out = {}
    for n in NAMES:
        try:
            obj = _resolve(n)
            if n.startswith("phasic.Graph."):
                obj = phasic.Graph.__dict__.get(n.split(".")[-1], obj)
            out[n] = _kind(obj)
        except Exception as e:  # noqa: BLE001
            out[n] = f"absent: {type(e).__name__}"
    stats = phasic.get_all_cache_stats()
    shape = {k: {kk: type(vv).__name__ for kk, vv in sorted(v.items())}
             for k, v in sorted(stats.items())}
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        phasic.print_trace_cache_info()
    # the directory depends on HOME / PHASIC_CACHE_DIR (normalise_message
    # maps it to <path> or <tmp>); the line itself is what is pinned
    printed = [re.sub(r"^Cache directory: .*$", "Cache directory: <dir>", normalise_message(line))
               for line in buf.getvalue().splitlines()]
    from phasic.trace_serialization import is_cache_disabled
    import _golden_models as M
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        g = M.coalescent(4)
        g_ct = outcome(lambda: type(phasic.Graph(1, cache_trace=True)).__name__)
    dep = sorted({f"{x.category.__name__}: {normalise_message(x.message)}" for x in w})
    props = {}
    for p in ("cache_trace", "hierarchical", "trace_valid"):
        props[p] = outcome(lambda p=p: getattr(g, p))
    return {"names": out, "get_all_cache_stats_shape": shape,
            "print_trace_cache_info": printed, "is_cache_disabled": bool(is_cache_disabled()),
            "graph_cache_trace_kw": g_ct, "graph_cache_trace_kw_warnings": dep,
            "properties_on_fresh_graph": props}


# ---- the D17 oracle on its acyclic corpus --------------------------------
TIMES = [0.5, 1.0, 2.0]
JUMPS = [1, 2, 5]


def _corpus(name):
    import _golden_models as M
    if name.startswith("coalescent"):
        return M.coalescent(int(name.split("_")[1]))
    return M.chain((1.0, 1.0), param=True)


def oracle_cell(name, mode, kind):
    def fn():
        from phasic.trace_elimination import (evaluate_trace, instantiate_from_trace,
                                              record_elimination_trace)
        g = _corpus(name)
        if mode == "log":
            g.weight_mode = "log"
        disc = kind == "dph"
        if disc:
            g.is_discrete = True
        theta = [0.01] if disc else [1.5]   # DPH rows must sum to <= 1 (45 pairs at n=10)
        P = g.param_length()
        theta = (theta * P)[:P]
        use_log = mode == "log"
        res = {"vertices": g.vertices_length()}

        def ev():
            tr = record_elimination_trace(g, theta_dim=P)
            e = evaluate_trace(tr, params=theta, use_log=use_log)
            return {"vertex_rates": e["vertex_rates"],
                    "edge_probs": [list(x) for x in e["edge_probs"]],
                    "vertex_targets": [list(map(int, x)) for x in e["vertex_targets"]],
                    "starting_vertex_idx": int(e["starting_vertex_idx"])}
        res["evaluate_trace"] = outcome(ev)

        def inst():
            tr = record_elimination_trace(g, theta_dim=P)
            h = instantiate_from_trace(tr, params=theta, use_log=use_log)
            if disc:
                h.is_discrete = True
            return {"expectation": h.expectation(), "variance": h.variance(),
                    "moments": h.moments(3, discrete=disc),
                    "density": h.pdf(JUMPS if disc else TIMES)}
        res["instantiate"] = outcome(inst)
        return res
    return fn


def oracle_cells():
    cells = []
    for name in ("coalescent_4", "coalescent_10", "chain"):
        for mode in ("linear", "log"):
            for kind in ("cont", "dph"):
                cells.append(Cell(f"{name}_{mode}_{kind}", {"density": "libm", "*": "elim"},
                                  {"weight_mode": mode, "kind": "continuous" if kind == "cont"
                                   else "native_dph", "rewards": "none", "exposure": "no",
                                   "route": "plain", "model": name},
                                  oracle_cell(name, mode, kind)))
    return cells


GROUPS = [
    Group("names", lambda: [Cell("public_names", "exact", {"route": "plain"}, names_record)]),
    Group("oracle", oracle_cells),
]

if __name__ == "__main__":
    sys.exit(run_generator(__file__))
