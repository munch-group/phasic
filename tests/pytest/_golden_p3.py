"""Golden fixture for refactor phase 3, construction (phase 1, §4.6 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

For the four pybind builders (``_Graph(callback_tuples=)``,
``_Graph(callback_tuples_parameterized=)``, ``extend_graph_callback_tuples``,
``extend_graph_callback_tuples_parameterized``), the public ``Graph(callback,
ipv)`` / ``Graph.extend`` over them, and ``phasic::Graph::from_callback`` /
``extend`` (through the test module ``_cpp_p3_fixture.cpp``):
- the serialized graph (keys, dtypes, shapes, values: edge order included)
  of a corpus of callbacks incl. parameterized IPV edges, zero-probability
  IPV entries and numpy-state callbacks;
- a callback that raises (type, message, printed lines);
- the three IPV validations (``_validate_ipv``, the wrapper's sum check,
  ``from_callback``'s checks): their errors;
- the per-transition wrapper (``__init__.py`` ``_callback``): its ``assert``
  validation, int coercion and its prints.

The phase-3 exception census is a separate fixture
(``_golden_p3_exceptions.py``).

usage: python -E -s tests/pytest/_golden_p3.py --out FILE
"""
import contextlib
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _golden_common import Cell, Group, normalise_message, outcome, run_generator  # noqa: E402

GENERATOR = "golden_p3"
CLASSES = {}
HERE = os.path.dirname(os.path.abspath(__file__))
N = 4


def printed(fn):
    """outcome(fn) plus the lines it printed (normalised)."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = outcome(fn)
    return {"result": res, "stdout": [normalise_message(x) for x in buf.getvalue().splitlines()]}


def ser(g):
    """Serialized graph: per key its type, dtype and shape, and the value."""
    import numpy as np
    d = g.serialize()
    shape = {}
    for k, v in sorted(d.items()):
        if isinstance(v, np.ndarray):
            shape[k] = [type(v).__name__, str(v.dtype), list(v.shape)]
        else:
            shape[k] = [type(v).__name__]
    return {"layout": shape, "value": d}


# ---- Python callbacks -----------------------------------------------------
def coal(state, coeff=False):
    """Kingman coalescent on lineage-count vectors; list states."""
    out = []
    n = len(state)
    for i in range(n):
        for j in range(i, n):
            if i + j + 1 >= n:
                continue
            same = i == j
            s = list(state)
            if (same and s[i] < 2) or (not same and (s[i] < 1 or s[j] < 1)):
                continue
            s[i] -= 1
            s[j] -= 1
            s[i + j + 1] += 1
            w = (s[i] + 1) * (s[i] + 2) / 2 if same else (s[i] + 1) * (s[j] + 1)
            out.append([s, [w]] if coeff else [s, w])
    return out


def coal_param(state):
    return coal(state, coeff=True)


def coal_numpy(dtype):
    def cb(state):
        import numpy as np
        return [[np.asarray(s, dtype=dtype), [w]] for s, (w,) in coal(state, coeff=True)]
    cb.__name__ = f"coal_numpy_{dtype}"
    return cb


def coal_kw(state, scale=1.0):
    return [[s, [w * scale]] for s, (w,) in coal(state, coeff=True)]


START = [N] + [0] * (N - 1)


def python_builders():
    from phasic import Graph
    from phasic.phasic_pybind import Graph as _Graph
    import numpy as np
    out = {}
    out["graph_cb_param"] = outcome(lambda: ser(Graph(coal_param, ipv=START)))
    out["graph_cb_const"] = outcome(lambda: ser(Graph(coal, ipv=START)))
    out["graph_cb_explicit_ipv"] = outcome(lambda: ser(Graph(coal_param, ipv=[[START, 1.0]])))
    alt = [N - 2, 1] + [0] * (N - 2)
    out["graph_cb_zero_prob_ipv"] = outcome(
        lambda: ser(Graph(coal_param, ipv=[[START, 1.0], [alt, 0.0]])))
    out["graph_cb_defect_ipv"] = outcome(
        lambda: ser(Graph(coal_param, ipv=[[START, 0.6], [alt, 0.3]])))
    for dt in ("int64", "int32", "float64"):
        out[f"graph_cb_numpy_{dt}"] = outcome(lambda dt=dt: ser(Graph(coal_numpy(dt), ipv=START)))
    out["graph_cb_numpy_ipv_state"] = outcome(
        lambda: ser(Graph(coal_param, ipv=[[np.asarray(START), 1.0]])))
    out["graph_cb_kwargs_int"] = printed(lambda: ser(Graph(coal_kw, ipv=START, scale=2)))
    out["graph_cb_theta_dim"] = outcome(lambda: ser(Graph(coal_param, ipv=START, theta_dim=1)))

    # the raw pybind builders
    def tuples_cb(state):
        if len(state) == 0:
            return [(np.asarray(START, dtype=np.int32), 1.0)]
        return [(np.asarray(s, dtype=np.int32), float(w)) for s, w in coal(list(state))]
    out["pybind_callback_tuples"] = outcome(lambda: ser(Graph(_Graph(callback_tuples=tuples_cb))))

    def tuples_param_cb(state, ipv_coeff=False):
        if len(state) == 0:
            return [(np.asarray(START, dtype=np.int32), 0.0, [0.5] if ipv_coeff else [])]
        return [(np.asarray(s, dtype=np.int32), 0.0, list(c)) for s, c in coal_param(list(state))]
    out["pybind_callback_tuples_parameterized"] = outcome(
        lambda: ser(Graph(_Graph(callback_tuples_parameterized=tuples_param_cb))))
    out["pybind_parameterized_ipv_edge"] = outcome(
        lambda: ser(Graph(_Graph(callback_tuples_parameterized=lambda s: tuples_param_cb(s, True)))))
    out["pybind_parameterized_param_length"] = outcome(
        lambda: ser(Graph(_Graph(callback_tuples_parameterized=tuples_param_cb, param_length=3))))
    out["pybind_two_dim_state"] = outcome(lambda: _Graph(
        callback_tuples=lambda s: [(np.zeros((2, 2), dtype=np.int32), 1.0)]))

    # extend: Graph.extend over extend_graph_callback_tuples_parameterized,
    # and the constant extend directly
    def capped(cap):
        def cb(state):
            return coal_param(state) if sum(state) >= cap else []
        return cb

    def ext_stored():
        g = Graph(coal_param, ipv=START)
        n0 = g.vertices_length()
        g.extend()
        return {"before": n0, "graph": ser(g)}
    out["extend_stored_no_new_vertices"] = outcome(ext_stored)

    def ext_capped():
        g = Graph(capped(3), ipv=START)
        n0 = g.vertices_length()
        g.extend(coal_param, vertex_index=1)
        return {"before": n0, "graph": ser(g)}
    out["extend_explicit_from_1"] = outcome(ext_capped)

    def ext_no_cb():
        g = Graph(N)
        g.extend()
    out["extend_no_callback"] = outcome(ext_no_cb)

    def ext_const_direct():
        g = _Graph(callback_tuples=lambda s: tuples_cb(s) if len(s) == 0 or sum(s) >= 3 else [])
        n0 = g.vertices_length()
        g.extend_graph_callback_tuples(
            lambda s: [(np.asarray(t, dtype=np.int32), float(w)) for t, w in coal(list(s))], 1)
        return {"before": n0, "graph": ser(Graph(g))}
    out["extend_graph_callback_tuples"] = outcome(ext_const_direct)

    def ext_bad_child():
        g = Graph(capped(3), ipv=START)
        g.extend_graph_callback_tuples_parameterized(lambda s: ["not a list or tuple"], 1)
    out["extend_parameterized_bad_child"] = outcome(ext_bad_child)

    def ext_bad_list():
        g = Graph(capped(3), ipv=START)
        g.extend_graph_callback_tuples_parameterized(lambda s: [[list(s), [1.0], 0]], 1)
    out["extend_parameterized_list_len3"] = outcome(ext_bad_list)
    return out


def raising():
    from phasic import Graph

    def bad(state):
        raise ValueError("p3 golden: callback raised")

    def bad_later(state):
        if sum(state) < N:
            raise KeyError("p3 golden: callback raised at depth")
        return coal_param(state)
    return {"raise_first": printed(lambda: Graph(bad, ipv=START)),
            "raise_later": printed(lambda: Graph(bad_later, ipv=START))}


IPV_CASES = {
    "not_a_list": 5, "dict": {"a": 1}, "empty": [], "mixed_ints_lists": [3, [1, 0]],
    "pair_state_not_list": [[3, 0.5]], "pair_prob_not_number": [[[3, 0], "x"]],
    "triple": [[[3, 0], 0.5, 1]], "sum_gt_one": [[[4, 0, 0, 0], 0.7], [[3, 1, 0, 0], 0.7]],
    "negative": [[[4, 0, 0, 0], -0.5]], "single_int_state": [4, 0, 0, 0],
    "numpy_int_state": "numpy",
}


def ipv_validations():
    import numpy as np
    import phasic
    from phasic import Graph
    out = {}
    for k, ipv in IPV_CASES.items():
        if ipv == "numpy":
            ipv = list(np.asarray(START, dtype=np.int64))
        out[f"graph_{k}"] = outcome(lambda ipv=ipv: ser(Graph(coal_param, ipv=ipv)))
    out["validate_ipv_single_state_disallowed"] = outcome(
        lambda: phasic._validate_ipv(START, allow_single_state=False))
    out["callable_without_ipv"] = outcome(lambda: Graph(coal_param))
    dec = phasic.with_ipv(START)(coal_param)
    out["decorated_with_ipv_too"] = outcome(lambda: Graph(dec, ipv=START))
    out["decorated"] = outcome(lambda: ser(Graph(dec)))
    out["theta_dim_zero"] = outcome(lambda: Graph(coal_param, ipv=START, theta_dim=0))
    out["theta_dim_float"] = outcome(lambda: Graph(coal_param, ipv=START, theta_dim=1.0))
    out["arg_not_int_or_callable"] = outcome(lambda: Graph("x"))
    return out


def wrapper_behaviour():
    import numpy as np
    import phasic
    w = phasic.with_ipv
    S = np.asarray(START, dtype=np.int32)   # the C builder passes numpy int arrays
    out = {}
    out["list_state_input"] = outcome(lambda: w(START)(lambda s: [[[2, 1, 0, 0], [1.0]]])(START))
    out["empty_state_returns_ipv"] = outcome(lambda: w(START)(coal_param)([]))
    out["empty_state_explicit"] = outcome(lambda: w([[START, 0.4], [[2, 1, 0, 0], 0.6]])(coal_param)([]))
    out["none_state_returns_ipv"] = outcome(lambda: w(START)(coal_param)(None))
    out["ipv_sum_gt_one"] = outcome(lambda: w([[START, 0.8], [[2, 1, 0, 0], 0.8]])(coal_param)([]))
    out["int_kwarg_print"] = printed(lambda: w(START)(coal_kw)(S, scale=3))
    out["float_kwarg_no_print"] = printed(lambda: w(START)(coal_kw)(S, scale=3.0))
    out["raise_print"] = printed(lambda: w(START)(lambda s: 1 / 0)(S))
    out["assert_length"] = outcome(lambda: w(START)(lambda s: [[[1, 0], [1.0]]])(S))
    out["assert_self_loop"] = outcome(lambda: w(START)(lambda s: [[list(s), [1.0]]])(S))
    out["absorbing_empty"] = outcome(lambda: w(START)(lambda s: [])(S))
    out["int_coercion_float_state"] = outcome(
        lambda: w(START)(lambda s: [[[2.7, 1.2, 0.0, 0.0], [1.0]]])(S))
    out["int_coercion_numpy_state"] = outcome(
        lambda: w(START)(lambda s: [[np.asarray([2, 1, 0, 0], dtype=np.int16), 2]])(S))
    out["weight_int_to_float"] = outcome(lambda: w(START)(lambda s: [[[2, 1, 0, 0], 3]])(S))
    out["three_tuple"] = outcome(lambda: w(START)(lambda s: [[[2, 1, 0, 0], 5, [1.0, 2.0]]])(S))
    out["numpy_coeffs"] = outcome(
        lambda: w(START)(lambda s: [[[2, 1, 0, 0], np.asarray([1.5])]])(S))
    out["tuple_second_element"] = outcome(lambda: w(START)(lambda s: [[[2, 1, 0, 0], (1.0,)]])(S))
    out["wrapped_and_ipv_attrs"] = outcome(
        lambda: (w(START)(coal_param).__wrapped__ is coal_param, w(START)(coal_param).__ipv__))
    return out


def _cpp():
    import ctypes
    import glob
    import cppimport
    import phasic
    if hasattr(os, "RTLD_GLOBAL"):
        so = glob.glob(os.path.join(os.path.dirname(phasic.__file__), "phasic_pybind*.so"))
        ctypes.CDLL(so[0], mode=os.RTLD_NOW | os.RTLD_GLOBAL)
    return cppimport.imp_from_filepath(os.path.join(HERE, "_cpp_p3_fixture.cpp"), "_cpp_p3_fixture")


def cpp_from_callback():
    from phasic import Graph
    m = _cpp()
    ipv = [(START, 1.0)]
    out = {}

    def fc(kind, ipv=ipv, param_length=0, cap=0):
        return ser(Graph(m.from_callback(N, ipv, kind, param_length, cap)))
    out["const"] = outcome(lambda: fc("const"))
    out["param"] = outcome(lambda: fc("param"))
    out["param_length_3"] = outcome(lambda: fc("param", param_length=3))
    out["two_ipv_entries"] = outcome(lambda: fc("param", ipv=[(START, 0.5), ([2, 1, 0, 0], 0.5)]))
    out["mixed_edge_modes"] = outcome(lambda: fc("mixed"))
    out["callback_raises"] = outcome(lambda: fc("raise"))
    out["ipv_empty"] = outcome(lambda: fc("param", ipv=[]))
    out["ipv_zero_prob"] = outcome(lambda: fc("param", ipv=[(START, 1.0), ([2, 1, 0, 0], 0.0)]))
    out["ipv_negative"] = outcome(lambda: fc("param", ipv=[(START, -1.0)]))
    out["ipv_sum_gt_one"] = outcome(lambda: fc("param", ipv=[(START, 0.7), ([2, 1, 0, 0], 0.7)]))

    def ext_stored():
        g = m.from_callback(N, ipv, "param", 0, 3)
        n0 = g.vertices_length()
        m.extend_stored(g, 1)
        return {"before": n0, "after": g.vertices_length(), "graph": ser(Graph(g))}
    out["extend_stored_capped"] = outcome(ext_stored)

    def ext_with():
        g = m.from_callback(N, ipv, "param", 0, 3)
        n0 = g.vertices_length()
        m.extend_with(g, N, "param", 1)
        return {"before": n0, "graph": ser(Graph(g))}
    out["extend_with_callback"] = outcome(ext_with)
    out["extend_stored_on_python_graph"] = outcome(lambda: m.extend_stored(Graph(N), 1))
    return out


def _cell(name, fn):
    return Cell(name, "exact", {"weight_mode": "linear", "kind": "continuous", "rewards": "none",
                                "exposure": "no", "route": "plain"}, fn)


GROUPS = [
    Group("python", lambda: [_cell("builders", python_builders), _cell("raising", raising),
                             _cell("ipv_validations", ipv_validations),
                             _cell("wrapper", wrapper_behaviour)]),
    Group("cpp", lambda: [_cell("from_callback", cpp_from_callback)]),
]

if __name__ == "__main__":
    sys.exit(run_generator(__file__))
