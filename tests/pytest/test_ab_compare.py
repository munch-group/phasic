"""scripts/fixtures/ab_compare.py: the A/B pass rule and its exception file
forms (refactor phase 1, plan §4.12; per-platform form added in Batch 2)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

TOOL = Path(__file__).resolve().parents[2] / "scripts" / "fixtures" / "ab_compare.py"


def _side(d, values):
    d.mkdir()
    (d / "status.json").write_text(json.dumps({"generators": {"g": {"rc": 0}}}))
    (d / "g.json").write_text(json.dumps({"values": values}))
    return d


@pytest.fixture
def sides(tmp_path):
    a = _side(tmp_path / "a", {"x": "0x1.0000000000000p+0", "y": "0x1.0000000000000p+1"})
    b = _side(tmp_path / "b", {"x": "0x1.0000000000002p+0", "y": "0x1.0000000000000p+1"})
    return tmp_path, a, b


def _run(tmp, a, b, exc=None, platform=None):
    cmd = [sys.executable, "-I", str(TOOL), str(a), str(b), "--report", str(tmp / "r.json")]
    if exc is not None:
        (tmp / "e.json").write_text(json.dumps(exc))
        cmd += ["--exceptions", str(tmp / "e.json")]
    if platform:
        cmd += ["--platform", platform]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def _plat(sec):
    return {"change": "t", "source": "s", "approved": "a", "platforms": sec}


def test_unlisted_change_fails(sides):
    rc, out = _run(*sides)
    assert rc == 1 and "changed: g /x ulp=2" in out


def test_entries_form(sides):
    exc = {"change": "t", "entries": [{"generator": "g", "path": "/x", "kind": "changed", "ulp": 2}]}
    assert _run(*sides, exc)[0] == 0
    exc["entries"][0]["ulp"] = 1
    assert _run(*sides, exc)[0] == 1


def test_per_platform_form_selects_its_section(sides):
    exc = _plat({"p1": {"changed": {"g": {"/x": 2}}}, "p2": {"changed": {"g": {"/x": 7}}}})
    assert _run(*sides, exc, "p1")[0] == 0
    assert _run(*sides, exc, "p2")[0] == 1        # wrong ulp for this platform
    assert _run(*sides, exc, "p3")[0] == 1        # no section: no exceptions


def test_per_platform_stale_entry_fails(sides):
    exc = _plat({"p1": {"changed": {"g": {"/x": 2, "/y": 1}}}})
    rc, out = _run(*sides, exc, "p1")
    assert rc == 1 and "stale exception: g /y" in out


@pytest.mark.parametrize("bad, msg", [
    (_plat({"p1": {"changed": {"g": {"/x": 2}}}}), "pass --platform"),
    ({"change": "t", "platforms": {}}, "needs a string 'source'"),
    (_plat({"p1": {"moved": {}}}), "unknown section"),
    (_plat({"p1": {"changed": {"g": {"/x": True}}}}), "integer ulp"),
    ({"change": "t", "entries": [], "platforms": {}, "source": "s", "approved": "a"}, "exactly one of"),
])
def test_malformed_files_refused(sides, bad, msg):
    platform = None if msg == "pass --platform" else "p1"
    rc, out = _run(*sides, bad, platform)
    assert rc != 0 and msg in out


def test_d15_file_is_well_formed():
    p = Path(__file__).parent / "data" / "ab_exceptions" / "d15.json"
    doc = json.loads(p.read_text())
    assert doc["change"] == "d15" and set(doc["platforms"]) == {"macos-latest", "ubuntu-latest"}
    for sec in doc["platforms"].values():
        assert set(sec) <= {"changed", "added", "removed"}
        for paths in sec.get("changed", {}).values():
            assert all(isinstance(u, int) and not isinstance(u, bool) and u > 0 for u in paths.values())


def test_nothing_compared_fails(tmp_path):
    # review finding S5: two refs without a common generator, or a generator
    # without values, must not pass as "no change"
    a = tmp_path / "a"; a.mkdir()
    (a / "status.json").write_text(json.dumps({"generators": {}}))
    b = tmp_path / "b"; b.mkdir()
    (b / "status.json").write_text(json.dumps({"generators": {}}))
    rc, out = _run(tmp_path, a, b)
    assert rc == 1 and "nothing was compared" in out
    e1 = _side(tmp_path / "e1", {})
    e2 = _side(tmp_path / "e2", {})
    rc, out = _run(tmp_path, e1, e2)
    assert rc == 1 and "recorded no values" in out
