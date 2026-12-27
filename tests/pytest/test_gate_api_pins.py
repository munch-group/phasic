"""API pins (refactor phase 1, §4.8 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md; done-criterion 2).

- ``test_api_pins``: reruns ``_golden_api_pins.py`` and compares with
  ``data/api_pins.json`` exactly on every platform: Graph pickling raises,
  Graph(g) wrap semantics, the callback-mode cache round trip, the
  ``warnings.warn`` census (each live site triggered once), the pickle
  round trips of StateIndexer, its parts and the SVGD / MCMC results.
- ``test_graph_cache_keys``: literal digests of the walker's part of the
  graph-cache key (build id and numpy version replaced by fixed strings),
  from ``data/graph_cache_keys.json`` for this Python minor version.
- ``test_cache_key_follows_build_id``: the real key changes with the build
  id and the numpy version.
- ``test_old_pickles_load``: the pickles committed in Batch 1
  (``data/pickles/``) still load and give the summaries written beside them.
"""
import json
import os
import pickle
import sys

import pytest

import _golden_common as gc

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")


def test_api_pins():
    gc.check_fixture(os.path.join(HERE, "_golden_api_pins.py"),
                     os.path.join(DATA, "api_pins.json"), perturb=0, platform_independent=True)


def test_every_trigger_warns():
    """Each trigger of the warning census reaches its own site (its message
    is among the warnings it emits)."""
    doc = json.load(open(os.path.join(DATA, "api_pins.json")))
    silent = sorted(c for c, r in doc["values"]["warnings"].items() if not r["own_site_seen"])
    assert not silent, silent


def _pins():
    import _golden_api_pins as P
    return P


def test_graph_cache_keys():
    keys = json.load(open(os.path.join(DATA, "graph_cache_keys.json")))
    ver = f"py{sys.version_info[0]}.{sys.version_info[1]}"
    if ver not in keys:
        pytest.fail(f"no pinned graph-cache keys for {ver}; generate them on the reference "
                    f"host: python tests/pytest/_golden_api_pins.py --cache-keys "
                    f"tests/pytest/data/graph_cache_keys.json")
    assert _pins().cache_keys() == keys[ver]


def test_cache_key_follows_build_id():
    P = _pins()
    a = P.cache_keys()
    b = P.cache_keys(build="BUILD-OTHER")
    n = P.cache_keys(numpy_version="NUMPY-OTHER")
    assert a and a.keys() == b.keys() == n.keys()
    assert all(a[k] != b[k] and a[k] != n[k] for k in a)


def test_old_pickles_load():
    """The pickles committed in Batch 1 load, and their summaries equal the
    ones written beside them (loading recomputes nothing, so on every
    platform)."""
    P = _pins()
    pdir = os.path.join(DATA, "pickles")
    names = sorted(f[:-4] for f in os.listdir(pdir) if f.endswith(".pkl"))
    assert names == sorted(f[:-5] for f in os.listdir(pdir) if f.endswith(".json")), \
        "every committed pickle needs its summary"
    assert names, "no committed pickles"
    for name in names:
        with open(os.path.join(pdir, f"{name}.pkl"), "rb") as f:
            o = pickle.load(f)
        with open(os.path.join(pdir, f"{name}.json")) as f:
            want = json.load(f)
        got = json.loads(json.dumps(gc.encode(P._probe(name, o))))
        assert got == want, name


def _live_warn_sites():
    """(file, enclosing qualname) of every warnings.warn call in
    src/phasic/*.py, one entry per call (comments and docstrings excluded)."""
    import ast
    import glob
    src = os.path.join(HERE, "..", "..", "src", "phasic")
    out = []
    for f in sorted(glob.glob(os.path.join(src, "*.py"))):
        tree = ast.parse(open(f).read())

        def walk(node, stack, f=f):
            for ch in ast.iter_child_nodes(node):
                st = (stack + [ch.name] if isinstance(ch, (ast.FunctionDef, ast.AsyncFunctionDef,
                                                           ast.ClassDef)) else stack)
                if (isinstance(ch, ast.Call) and isinstance(ch.func, ast.Attribute)
                        and ch.func.attr == "warn" and isinstance(ch.func.value, ast.Name)
                        and ch.func.value.id in ("warnings", "_warnings")):
                    out.append((os.path.basename(f), ".".join(stack) or "<module>"))
                walk(ch, st)
        walk(tree, [])
    return sorted(out)


def test_every_warning_site_has_one_trigger():
    """Source-only: the warning census covers each live warnings.warn call
    exactly once (a new site needs a trigger; a removed one, its removal)."""
    import ast
    import collections
    tree = ast.parse(open(os.path.join(HERE, "_golden_api_pins.py")).read())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "warning_triggers")
    T = next(n for n in ast.walk(fn) if isinstance(n, ast.Assign)
             and getattr(n.targets[0], "id", None) == "T")
    names = [k.value for k in T.value.keys]
    P = _pins()
    want = collections.Counter(_live_warn_sites())
    got = collections.Counter(P.site_of(n) for n in names)
    assert got == want, {"no trigger": sorted((want - got).elements()),
                         "no site": sorted((got - want).elements())}
