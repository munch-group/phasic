"""Frozen phase-3 exception census (refactor phase 1, §4.6 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

Reruns ``_golden_p3_exceptions.py`` and compares with
``data/golden_p3_exceptions.json`` exactly, on every platform: the census of
C++ throw sites in the source tree (keys without line numbers) with the rule
assigning each one, and per trigger its Python exception type and normalised
message. A new, removed or changed throw site, or a changed exception
mapping, fails here; regenerate with ``scripts/fixtures/golden.py
golden_p3_exceptions`` on the reference host (a cluster job) once the change
is intended.
"""
import os

import _golden_common as gc

HERE = os.path.dirname(os.path.abspath(__file__))


def test_golden_p3_exceptions():
    gc.check_fixture(os.path.join(HERE, "_golden_p3_exceptions.py"),
                     os.path.join(HERE, "data", "golden_p3_exceptions.json"),
                     perturb=0, platform_independent=True)


def test_every_site_assigned():
    """Pure source check (no phasic import): each census site matches
    exactly one rule, so a new throw site cannot go unrecorded."""
    import _golden_p3_exceptions as E
    disp = E.assign(E._census())
    bad = sorted(k for k, v in disp.items() if isinstance(v, str) and v.startswith("UNASSIGNED"))
    assert not bad, "throw sites without exactly one rule:\n" + "\n".join(bad)


def test_census_sees_every_file():
    """Pure source check (review finding F4): every file under src/ and api/
    with a throw site is scanned by the census, and no Python error is set
    without a throw the census counts. A new file (phase 3 splits the
    bindings) fails here until it is added to throw_census.FILES."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "throw_census", os.path.join(HERE, "..", "..", "scripts", "fixtures", "throw_census.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    gaps = m.coverage_gaps()
    assert not gaps, "census gaps:\n" + "\n".join(gaps)


def test_record_holds_no_non_integer_floats():
    """The fixture is compared bitwise on every platform, so it must hold no
    floating-point read-out (one did: the ubuntu A/B run 50162711979 differed
    by 4 ulp). Integers and 0/1 probabilities are exact everywhere."""
    import json
    import re
    with open(os.path.join(HERE, "data", "golden_p3_exceptions.json")) as f:
        text = json.dumps(json.load(f)["values"])
    bad = [h for h in re.findall(r"-?0x[0-9a-f.]+p[+-]\d+", text)
           if float.fromhex(h) != int(float.fromhex(h))]
    assert not bad, bad
