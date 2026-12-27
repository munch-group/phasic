"""Unit tests of the golden-fixture machinery (refactor phase 1, §4.0):
message normalisation, value encoding, the reference-host classifier, the
mode decision and the comparison, including its mutation checks (a one-ulp
change fails bitwise; twice a class's tolerance fails off the reference
host). Pure Python: nothing here imports phasic."""
import copy
import math

import numpy as np
import pytest

import _golden_common as gc
import _golden_env as ge


# ---- message normalisation ------------------------------------------------

@pytest.mark.parametrize("msg,want", [
    ("Expected vertex with index 1 (state 1) to have outgoing rate <= 1. Is '1.0000000499999999'.",
     "Expected vertex with index 1 (state 1) to have outgoing rate <= 1. Is '<num>'."),
    ("theta[1] = -1e-12 is negative", "theta[1] = <num> is negative"),
    ("bad rate -5e-08 at 0x7f3a2c001230", "bad rate <num> at <addr>"),
    ("cannot open /tmp/phasic_golden_ab12/x.so: no", "cannot open <tmp>: no"),
    ("cannot open /var/folders/zz/abc/T/x.so", "cannot open <tmp>"),
    ("value inf and nan", "value <num> and <num>"),
    ("weight -nan at 1", "weight <num> at 1"),
    ("weight nan at 1", "weight <num> at 1"),
    ("rate -inf", "rate -<num>"),
    ("index 3 of 7", "index 3 of 7"),
    ("rate 0.5.", "rate <num>."),
    ("version v1.2 stays", "version v1.2 stays"),
])
def test_normalise_message(msg, want):
    assert gc.normalise_message(msg) == want


def test_normalise_rules_documented():
    assert all(len(r) == 3 and r[2] for r in gc.NORMALISE_RULES)


# ---- encoding -------------------------------------------------------------

def test_encode():
    assert gc.encode(1.5) == (1.5).hex()
    assert gc.encode(np.float64(0.1)) == (0.1).hex()
    assert gc.encode(np.array([1.0, 2.0])) == [(1.0).hex(), (2.0).hex()]
    assert gc.encode(np.array([[1, 2]])) == [[1, 2]]
    assert gc.encode({"a": (True, 3, "x", None)}) == {"a": [True, 3, "x", None]}
    assert gc.encode(float("nan")) == "nan" and gc.encode(float("-inf")) == "-inf"


def test_outcome():
    assert gc.outcome(lambda: 2.0) == {"ok": (2.0).hex()}
    def boom():
        raise ValueError("bad theta -1e-9")
    assert gc.outcome(boom) == {"raise": "ValueError: bad theta <num>"}


# ---- classifier (§4.0: three cases) ----------------------------------------

def test_classifier_three_cases():
    ref = ge.REFERENCE_HOST
    assert ge.is_reference_host(ref["cluster"], ref["cpu"])
    assert not ge.is_reference_host(ref["cluster"], "AMD EPYC 7763 64-Core Processor")
    assert not ge.is_reference_host("other", ref["cpu"])


# ---- mode decision --------------------------------------------------------

def test_decide_mode():
    a = {"os": "x", "numpy": "2"}
    assert gc.decide_mode(a, dict(a), True) == ("bitwise", [])
    assert gc.decide_mode(a, {**a, "numpy": "3"}, True) == ("regenerate", ["numpy"])
    assert gc.decide_mode(a, {**a, "numpy": "3"}, False) == ("tolerance", ["numpy"])


# ---- comparison and its mutation checks ------------------------------------

def _doc(vals, cls="elim"):
    classes = {**gc.DEFAULT_CLASSES,
               "unbounded": {"r": None, "s": None, "source": "test: a class with no bound"}}
    return {"classes": classes,
            "launch": {"g": {"xla_flags": "f", "device_count": 1, "kept": {}, "force_mpfr": False}},
            "meta": {"g": {c: {"class": cls} for c in vals}},
            "values": {"g": gc.encode(vals)}}


def _bump(h, ulps):
    x = float.fromhex(h)
    for _ in range(abs(ulps)):
        x = math.nextafter(x, math.inf if ulps > 0 else -math.inf)
    return x.hex()


BASE = {"c1": {"mean": 1.25, "moments": np.array([1.0, 3.0, 1e-20]), "n": 3, "route": "ffi"}}


def test_identical_passes_both_modes():
    for mode in ("bitwise", "tolerance"):
        assert gc.compare_docs(_doc(BASE), _doc(BASE), mode)[0] == []


def test_mutation_one_ulp_fails_bitwise():
    exp = _doc(BASE)
    act = copy.deepcopy(exp)
    act["values"]["g"]["c1"]["moments"][1] = _bump(act["values"]["g"]["c1"]["moments"][1], 1)
    fails, _ = gc.compare_docs(exp, act, "bitwise")
    assert len(fails) == 1 and "1 ulp" in fails[0]
    assert gc.compare_docs(exp, act, "tolerance")[0] == []


def test_mutation_twice_tolerance_fails():
    exp = _doc(BASE)
    r = gc.DEFAULT_CLASSES["elim"]["r"]
    act = copy.deepcopy(exp)
    act["values"]["g"]["c1"]["mean"] = (1.25 * (1 + 2 * r)).hex()
    fails, spread = gc.compare_docs(exp, act, "tolerance")
    assert len(fails) == 1 and "relative" in fails[0]
    assert spread["elim"] > r


def test_absolute_term_uses_array_magnitude():
    # a distribution grid: 1e-20 next to 3.0, a change of 1e-16 is within
    # s * m = 1e-15 * 3
    base = {"c1": {"pdf": np.array([1.0, 3.0, 1e-20])}}
    exp = _doc(base)
    act = copy.deepcopy(exp)
    act["values"]["g"]["c1"]["pdf"][2] = (1e-20 + 1e-16).hex()
    assert gc.compare_docs(exp, act, "tolerance")[0] == []
    act["values"]["g"]["c1"]["pdf"][2] = (1e-20 + 1e-14).hex()
    assert len(gc.compare_docs(exp, act, "tolerance")[0]) == 1


@pytest.mark.parametrize("quantity", ["moments", "moments_plain_call", "sojourn", "ewt",
                                      "ffi_moments", "python_continuous_to_discrete"])
def test_wide_arrays_are_purely_relative(quantity):
    # review finding F1: in a moment array spanning 1e-20..1e99 the small
    # entries are checked too (no s * m slack from the 1e99 entry)
    base = {"c1": {quantity: np.array([1e-20, 3.0, 4.2e99])}}
    exp = _doc(base)
    r = gc.DEFAULT_CLASSES["elim"]["r"]
    act = copy.deepcopy(exp)
    act["values"]["g"]["c1"][quantity][0] = (1e-20 * (1 + r / 2)).hex()
    assert gc.compare_docs(exp, act, "tolerance")[0] == []
    act["values"]["g"]["c1"][quantity][0] = (2e-20).hex()
    assert len(gc.compare_docs(exp, act, "tolerance")[0]) == 1
    assert not gc.s_applies(f"/{quantity}[0]") and gc.s_applies("/pdf[0]")


def test_meta_mpfr_and_axes_compared():
    # review finding F5
    exp = _doc(BASE)
    exp["meta"]["g"]["c1"].update({"mpfr": True, "axes": {"weight_mode": "linear"}})
    for k, v in (("mpfr", False), ("axes", {"weight_mode": "log"})):
        act = copy.deepcopy(exp)
        act["meta"]["g"]["c1"][k] = v
        for mode in ("bitwise", "tolerance"):
            fails = gc.compare_docs(exp, act, mode)[0]
            assert len(fails) == 1 and f"meta {k} differs" in fails[0]


def test_signed_zero_off_reference_does_not_crash():
    # review finding F8: 0.0 vs -0.0 compared at a tolerance
    exp = _doc({"c1": {"pdf": np.array([0.0, 1.0])}})
    act = copy.deepcopy(exp)
    act["values"]["g"]["c1"]["pdf"][0] = (-0.0).hex()
    assert gc.compare_docs(exp, act, "tolerance")[0] == []
    assert len(gc.compare_docs(exp, act, "bitwise")[0]) == 1


def test_non_float_changes_fail_in_every_mode():
    for key, new in (("n", 4), ("route", "pybind")):
        act = _doc({"c1": {**BASE["c1"], key: new}})
        for mode in ("bitwise", "tolerance"):
            assert len(gc.compare_docs(_doc(BASE), act, mode)[0]) == 1


def test_structure_and_launch_changes_fail():
    act = _doc({"c1": {**BASE["c1"], "extra": 1.0}})
    assert gc.compare_docs(_doc(BASE), act, "tolerance")[0]
    act = _doc({**BASE, "c2": {"x": 1.0}})
    assert gc.compare_docs(_doc(BASE), act, "tolerance")[0]
    act = _doc(BASE)
    act["launch"]["g"]["xla_flags"] = "other"
    assert gc.compare_docs(_doc(BASE), act, "bitwise")[0]


def test_unbounded_class_reports_and_fails_off_reference():
    exp, act = _doc(BASE, "unbounded"), _doc(BASE, "unbounded")
    act["values"]["g"]["c1"]["mean"] = _bump(act["values"]["g"]["c1"]["mean"], 1)
    fails, spread = gc.compare_docs(exp, act, "tolerance")
    assert fails and "no bound yet" in fails[0] and spread["unbounded"] > 0


def test_ulp_distance():
    assert gc.ulp_distance(1.0, math.nextafter(1.0, 2.0)) == 1
    assert gc.ulp_distance(-0.0, 0.0) == 0
    assert gc.ulp_distance(-5e-324, 5e-324) == 2


def test_per_quantity_class():
    assert gc.class_of("elim", "/a/b[0]") == "elim"
    m = {"pmf": "libm", "*": "elim"}
    assert gc.class_of(m, "/t1/pmf[2]") == "libm"
    assert gc.class_of(m, "/t1/moments[0]") == "elim"
    # the quantity's class decides: pmf in a class with no bound fails,
    # the same change under the elim default would pass
    exp = _doc({"c1": {"pmf": [1.0], "m": [1.0]}})
    exp["meta"]["g"]["c1"]["class"] = {"pmf": "unbounded", "*": "elim"}
    act = copy.deepcopy(exp)
    act["values"]["g"]["c1"]["pmf"][0] = (1.0 + 1e-12).hex()
    fails, spread = gc.compare_docs(exp, act, "tolerance")
    assert fails and "no bound yet" in fails[0] and "unbounded" in spread
    act = copy.deepcopy(exp)
    act["values"]["g"]["c1"]["m"][0] = (1.0 + 1e-12).hex()
    assert gc.compare_docs(exp, act, "tolerance")[0] == []


def test_refusal_text():
    assert gc.refusal_text(ValueError("bad -1e-9")) == "raise:ValueError:bad <num>"
    assert gc.refusal_text(MemoryError()) == "memory-bound"
    assert gc.refusal_text(ValueError("INTERNAL: std::bad_alloc")) == "memory-bound"
    tb = ("INTERNAL: Generated function failed: CpuCallback error: Traceback (most recent call last):\n"
          '  File "/home/u/env/lib/python3.13/site-packages/phasic/__init__.py", line 4321, in f\n'
          "    raise ValueError(x)\n"
          "ValueError: log weight mode requires positive products at index 1, got -1e-12\n")
    class XlaRuntimeError(Exception):
        pass
    assert gc.refusal_text(XlaRuntimeError(tb)) == (
        "raise:XlaRuntimeError:ValueError: log weight mode requires positive products "
        "at index 1, got <num>")
    assert gc.normalise_message('File "/a/b/c.py", line 12, in g') == "File <path>, in g"
    assert gc.normalise_message("loaded /opt/x/lib/y.so ok") == "loaded <path> ok"


def test_spread_file_name_is_distinct_per_group():
    f = gc.spread_file_name
    assert f("g") == "g.json" and f("g", None) == "g.json"
    names = {f("fd", ["jix"]), f("fd", ["dcjp"]), f("fd", ["a/b"]), f("fd")}
    assert len(names) == 4
    assert all("/" not in n for n in names)
