#!/usr/bin/env python3
"""Self-test of splitting a test file by test id (cluster plan D-7).

usage: selftest_split.py [--keep] [--only NAME[,NAME...]] [--pre-split FILE]

--pre-split FILE: the suite_files.py without --split to compare against
(default: read from commit PRE_SPLIT of the repository holding this file).
GIT_* variables are removed from every command this test runs, so its git
calls on the synthetic tree can never reach another repository.

Run with a Python that has pytest (the project's pixi environment). Builds a
synthetic git tree (tests/pytest/test_a.py: 12 tests (11 without the slow one), one class, one
parametrized test, a slow-marked test and a seeded random draw;
tests/pytest/test_b.py: 2 tests) and checks, with real pytest processes:

- suite_files.py: without --split the output equals the version before
  --split (commit PRE_SPLIT); with --split the shards hold every part and file exactly
  once; bad specs, a file not in the run and a repeated file are refused;
- gate_split.py: the K parts are disjoint and cover every selected test,
  "-m 'not slow'" is applied before the split, each junit xml holds only its
  part, every report names the same count and hash, missing environment
  refuses;
- run_suite.sh end to end (a fake "pixi run" that runs the command): a split
  run over 2 shards, merged by merge_shards.py, equals an unsplit run under
  compare.py's exact rule (--expect-change with an empty file), including the
  seeded draws; compare.py refuses an unjoined folder;
- merge_shards.py refuses a missing part, a missing report, overlapping or
  incomplete parts, parts that collected different tests, a file run both
  whole and in parts; a crashed part makes the file's row carry its exit;
  the joined exit is 1 when one part fails.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PRE_SPLIT = "29406472"  # the last commit whose suite_files.py has no --split
PRE_FILE = sys.argv[sys.argv.index("--pre-split") + 1] if "--pre-split" in sys.argv else None
PY = sys.executable
FAILS = []

TEST_A = '''
import random
import pytest

@pytest.mark.parametrize("x", [1, 2, 3])
def test_param(x):
    assert x > 0

def test_draw_1():
    print("DRAW", random.random())

def test_draw_2():
    print("DRAW", random.random())

def test_plain_1(): pass
def test_plain_2(): pass
def test_plain_3(): pass

@pytest.mark.slow
def test_slow(): pass

class TestK:
    def test_m1(self): pass
    def test_m2(self): pass

def test_maybe_fail():
    import os
    assert os.environ.get("SPLIT_FAIL") != "1"
'''
TEST_B = '''
def test_b1(): pass
def test_b2(): pass
'''
CONFTEST = '''
import random, zlib
import pytest

def pytest_configure(config):
    config.addinivalue_line("markers", "slow: slow")

@pytest.fixture(autouse=True)
def _seed(request):
    random.seed(zlib.crc32(request.node.nodeid.encode()))
'''


def check(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def run(argv, env=None, cwd=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    e.update(env or {})
    return subprocess.run(argv, capture_output=True, text=True, env=e, cwd=cwd)


class Ctx:
    def __init__(self, keep):
        self.keep = keep
        self.tmp = tempfile.mkdtemp(prefix="selftest-split-")
        self.tree = os.path.join(self.tmp, "tree")
        os.makedirs(os.path.join(self.tree, "tests", "pytest"))
        for name, text in (("test_a.py", TEST_A), ("test_b.py", TEST_B), ("conftest.py", CONFTEST)):
            with open(os.path.join(self.tree, "tests", "pytest", name), "w") as fh:
                fh.write(text)
        with open(os.path.join(self.tree, "pytest.ini"), "w") as fh:
            fh.write("[pytest]\n")
        g = ["git", "-C", self.tree, "-c", "user.name=t", "-c", "user.email=t@t"]
        run(["git", "init", "-q", self.tree])
        run(g + ["add", "-A"]); run(g + ["commit", "-qm", "t"])
        # tools copy: the real scripts plus a test_durations.json for the synthetic file
        self.tools = os.path.join(self.tmp, "tools")
        shutil.copytree(HERE, self.tools, ignore=shutil.ignore_patterns("__pycache__", "slurm"))
        self.durs = {f"tests/pytest/test_a.py::test_param[{x}]": 5.0 for x in (1, 2, 3)}
        self.durs.update({"tests/pytest/test_a.py::test_draw_1": 9.0, "tests/pytest/test_a.py::TestK::test_m1": 4.0})
        with open(os.path.join(self.tools, "test_durations.json"), "w") as fh:
            json.dump(self.durs, fh)
        # fake pixi: "pixi run CMD..." runs CMD with this Python first on PATH
        self.bin = os.path.join(self.tmp, "bin")
        os.makedirs(self.bin)
        with open(os.path.join(self.bin, "pixi"), "w") as fh:
            fh.write(f'#!/bin/bash\n[ "$1" = run ] || exit 9\nshift\nexport PATH="{os.path.dirname(PY)}:$PATH"\nexec "$@"\n')
        os.chmod(os.path.join(self.bin, "pixi"), 0o755)
        self.n = 0

    def path(self, *p):
        return os.path.join(self.tmp, *p)

    def suite(self, out, *opts, env=None):
        e = {"PATH": self.bin + os.pathsep + os.environ["PATH"]}
        e.update(env or {})
        return run(["bash", os.path.join(self.tools, "run_suite.sh"), "--tree", self.tree, "--out", out,
                    "--durations", os.path.join(self.tools, "durations.json"), *opts], env=e)

    def close(self):
        if self.keep:
            print("kept", self.tmp)
        else:
            shutil.rmtree(self.tmp, ignore_errors=True)


def sf(c, *opts, tools=None):
    return run([PY, os.path.join(tools or c.tools, "suite_files.py"), "--tree", c.tree, *opts])


def t_suite_files(c):
    old = c.path("suite_files_old.py")
    if PRE_FILE:
        with open(PRE_FILE) as fh:
            r = subprocess.CompletedProcess([], 0, fh.read(), "")
    else:
        r = run(["git", "-C", HERE, "show", f"{PRE_SPLIT}:scripts/gate/suite_files.py"])
    check(r.returncode == 0 and "--split" not in r.stdout, f"pre-split suite_files.py ({PRE_FILE or PRE_SPLIT}) readable")
    if r.returncode == 0:
        with open(old, "w") as fh:
            fh.write(r.stdout)
        for opts in ((), ("--shard", "1/2"), ("--shard", "2/2", "--file-timeout", "77")):
            a = run([PY, old, "--tree", c.tree, *opts]).stdout
            b = sf(c, *opts).stdout
            check(a == b and a, f"suite_files {' '.join(opts) or '(no options)'} unchanged without --split")
    seen = []
    for i in (1, 2, 3):
        p = sf(c, "--shard", f"{i}/3", "--split", "tests/pytest/test_a.py=4")
        check(p.returncode == 0, f"suite_files shard {i}/3 with --split runs")
        seen += [tuple(l.split("\t")[::2]) if l.count("\t") == 2 else (l.split("\t")[0],) for l in p.stdout.splitlines()]
    want = sorted([("tests/pytest/test_a.py", f"{j}/4") for j in range(1, 5)] + [("tests/pytest/test_b.py",)])
    check(sorted(seen) == want, f"shards hold every part and file once: {sorted(seen)}")
    for bad, why in ((["tests/pytest/test_a.py=1"], "K=1"), (["tests/pytest/test_a.py"], "no =K"),
                     (["tests/pytest/test_x.py=2"], "not in the run"),
                     (["tests/pytest/test_a.py=2", "tests/pytest/test_a.py=3"], "given twice")):
        args = [x for s in bad for x in ("--split", s)]
        p = sf(c, *args)
        check(p.returncode != 0 and p.stdout == "", f"suite_files refuses --split ({why}): {p.stderr.strip()[:80]}")


def plugin_run(c, part, out, extra=(), env=None):
    e = {"PYTHONPATH": os.path.join(c.tools, "pytest_split"), "PHASIC_GATE_SPLIT": part,
         "PHASIC_GATE_SPLIT_DURATIONS": os.path.join(c.tools, "test_durations.json"),
         "PHASIC_GATE_SPLIT_REPORT": out + ".json"}
    e.update(env or {})
    return run([PY, "-m", "pytest", "tests/pytest/test_a.py", "-p", "gate_split", "-p", "no:cacheprovider",
                "-q", "-m", "not slow", f"--junitxml={out}.xml", *extra], env=e, cwd=c.tree)


def t_plugin(c):
    import xml.etree.ElementTree as ET
    kept, totals = [], set()
    for i in (1, 2, 3):
        out = c.path(f"plug{i}")
        p = plugin_run(c, f"{i}/3", out)
        check(p.returncode == 0, f"part {i}/3 runs (rc {p.returncode}) {p.stdout[-200:] if p.returncode else ''}")
        r = json.load(open(out + ".json"))
        totals.add((r["total"], r["sha256"]))
        kept += r["kept"]
        ids = {f"{tc.get('classname')}::{tc.get('name')}" for tc in ET.parse(out + ".xml").getroot().iter("testcase")}
        check(len(ids) == len(r["kept"]), f"part {i}/3 xml holds only its {len(r['kept'])} tests ({len(ids)})")
    check(len(totals) == 1 and next(iter(totals))[0] == 11, f"every report names the same 11 selected tests: {totals}")
    check(len(kept) == len(set(kept)) == 11, f"parts disjoint and covering: {len(kept)} kept, {len(set(kept))} distinct")
    check(not any("test_slow" in k for k in kept), "-m 'not slow' applied before the split")
    check(any("TestK::test_m1" in k for k in kept), "class test node ids kept")
    p = plugin_run(c, "1/3", c.path("plugmiss"), env={"PHASIC_GATE_SPLIT_DURATIONS": ""})
    check(p.returncode != 0 and "PHASIC_GATE_SPLIT_DURATIONS" in p.stdout + p.stderr, "missing durations env refused")
    p = plugin_run(c, "4/3", c.path("plugbad"))
    check(p.returncode != 0 and "bad PHASIC_GATE_SPLIT" in p.stdout + p.stderr, "part outside 1..K refused")


def draws(d, f="tests_pytest_test_a.py.log"):
    with open(os.path.join(d, f)) as fh:
        return sorted(l for l in fh if "DRAW" in l)


def t_end_to_end(c):
    whole = c.path("whole")
    p = c.suite(whole)
    check(p.returncode == 0, f"unsplit run_suite runs: {p.stderr[-200:]}")
    gate = c.path("gate")
    os.makedirs(gate)
    for i in (1, 2):
        p = c.suite(os.path.join(gate, f"suite-s-shard{i}"), "--shard", f"{i}/2", "--split", "tests/pytest/test_a.py=3")
        check(p.returncode == 0, f"split shard {i}/2 runs: {p.stderr[-200:]}")
    rows = [l.split("\t")[0] for i in (1, 2) for l in open(os.path.join(gate, f"suite-s-shard{i}", "status.tsv"))]
    check(sorted(rows) == sorted([f"tests/pytest/test_a.py#part{j}of3" for j in (1, 2, 3)] + ["tests/pytest/test_b.py"]),
          f"status rows are the parts and test_b: {sorted(rows)}")
    empty = c.path("empty.tsv"); open(empty, "w").close()
    p = run([PY, os.path.join(c.tools, "compare.py"), whole, os.path.join(gate, "suite-s-shard1"), "--expect-change", empty])
    check(p.returncode != 0 and "unjoined part" in p.stdout, "compare.py refuses an unjoined folder")
    merged = c.path("merged")
    p = run([PY, os.path.join(c.tools, "merge_shards.py"), gate, merged, "--prefix", "suite-s-", "--shards", "2"])
    check(p.returncode == 0 and "1 joined from parts" in p.stdout, f"merge joins the parts: {p.stdout.strip()} {p.stderr.strip()}")
    st = dict(l.rstrip("\n").split("\t")[:2] for l in open(os.path.join(merged, "status.tsv")))
    check(st == {"tests/pytest/test_a.py": "0", "tests/pytest/test_b.py": "0"}, f"merged status {st}")
    p = run([PY, os.path.join(c.tools, "compare.py"), whole, merged, "--expect-change", empty])
    check(p.returncode == 0 and "GATE PASS" in p.stdout, f"split+merged == unsplit (exact rule): {p.stdout[-300:]}")
    check(draws(whole) == draws(merged) and len(draws(whole)) == 2, "seeded draws identical split and unsplit")
    check(sorted(os.listdir(os.path.join(merged, "parts"))) ==
          sorted(f"tests_pytest_test_a.py#part{j}of3{e}" for j in (1, 2, 3) for e in (".xml", ".log", ".split.json")),
          "parts' files moved to OUT/parts")
    # a failing test inside one part: joined exit 1, compare sees the failure
    gate2 = c.path("gate2"); os.makedirs(gate2)
    for i in (1, 2):
        c.suite(os.path.join(gate2, f"suite-s-shard{i}"), "--shard", f"{i}/2", "--split", "tests/pytest/test_a.py=3",
                env={"SPLIT_FAIL": "1"})
    merged2 = c.path("merged2")
    run([PY, os.path.join(c.tools, "merge_shards.py"), gate2, merged2, "--prefix", "suite-s-", "--shards", "2"])
    st = dict(l.rstrip("\n").split("\t")[:2] for l in open(os.path.join(merged2, "status.tsv")))
    check(st.get("tests/pytest/test_a.py") == "1", f"one failing part makes the joined exit 1: {st}")
    p = run([PY, os.path.join(c.tools, "compare.py"), whole, merged2, "--expect-change", empty])
    check(p.returncode != 0 and "test_maybe_fail" in p.stdout, "compare reports the failing test of a part")
    c.gate = gate


def t_exclude_wide(c):
    # --exclude (plan §6 Batch 3 item 4a): normal shards leave a file out, a wide shard (as
    # shard_job.sh --wide runs it: no --shard, --files) runs only it; merged, the run equals
    # the unsplit one under the exact rule
    a, b = "tests/pytest/test_a.py", "tests/pytest/test_b.py"
    p = sf(c, "--exclude", b)
    check(p.returncode == 0 and [l.split("\t")[0] for l in p.stdout.splitlines()] == [a], f"--exclude drops the file: {p.stdout}")
    for i in (1, 2):
        p = sf(c, "--shard", f"{i}/2", "--exclude", b, "--split", f"{a}=3")
        check(p.returncode == 0 and b not in p.stdout, f"shard {i}/2 with --exclude has no {b}")
    for args, why in ((["--exclude", "tests/pytest/test_x.py"], "not in the run"),
                      (["--exclude", b, "--exclude", b], "given twice"),
                      (["--exclude", a, "--split", f"{a}=2"], "both split and excluded")):
        p = sf(c, *args)
        check(p.returncode != 0 and p.stdout == "", f"suite_files refuses --exclude ({why}): {p.stderr.strip()[:80]}")
    gate = c.path("gate_wide"); os.makedirs(gate)
    for i in (1, 2):
        p = c.suite(os.path.join(gate, f"suite-s-shard{i}"), "--shard", f"{i}/2", "--split", f"{a}=3", "--exclude", b)
        check(p.returncode == 0, f"excluding shard {i}/2 runs: {p.stderr[-200:]}")
    p = run(["bash", os.path.join(c.tools, "run_suite.sh"), "--tree", c.tree, "--out", os.path.join(gate, "suite-s-shard3"),
             "--files", b], env={"PATH": c.bin + os.pathsep + os.environ["PATH"]})
    check(p.returncode == 0, f"wide shard runs: {p.stderr[-200:]}")
    rows = sorted(l.split("\t")[0] for i in (1, 2, 3) for l in open(os.path.join(gate, f"suite-s-shard{i}", "status.tsv")))
    check(rows == sorted([f"{a}#part{j}of3" for j in (1, 2, 3)] + [b]), f"each file or part once over 3 shards: {rows}")
    merged = c.path("merged_wide")
    p = run([PY, os.path.join(c.tools, "merge_shards.py"), gate, merged, "--prefix", "suite-s-", "--shards", "3"])
    check(p.returncode == 0, f"merge of 2 + wide shard: {p.stdout} {p.stderr}")
    empty = c.path("empty.tsv"); open(empty, "w").close()
    whole = c.path("whole")
    if not os.path.isdir(whole):
        c.suite(whole)
    p = run([PY, os.path.join(c.tools, "compare.py"), whole, merged, "--expect-change", empty])
    check(p.returncode == 0 and "GATE PASS" in p.stdout, f"excluded + wide == unsplit (exact rule): {p.stdout[-300:]}")


def fresh_copy(c, name):
    d = c.path(name)
    shutil.copytree(c.gate, d)
    return d


def edit_status(d, shard, fn):
    p = os.path.join(d, f"suite-s-shard{shard}", "status.tsv")
    rows = open(p).read().splitlines(True)
    open(p, "w").writelines(fn(rows))


def merge_refuses(c, d, needle, msg):
    out = d + "-out"
    p = run([PY, os.path.join(c.tools, "merge_shards.py"), d, out, "--prefix", "suite-s-", "--shards", "2"])
    check(p.returncode != 0 and needle in p.stdout + p.stderr, f"{msg}: {(p.stdout + p.stderr).strip()[-120:]}")


def shard_of(d, part):
    for i in (1, 2):
        if any(l.startswith(f"tests/pytest/test_a.py#part{part}of3") for l in open(os.path.join(d, f"suite-s-shard{i}", "status.tsv"))):
            return i


def t_merge_refusals(c):
    n = lambda j: f"tests_pytest_test_a.py#part{j}of3"
    d = fresh_copy(c, "r_missing"); s = shard_of(d, 2)
    edit_status(d, s, lambda rows: [r for r in rows if "#part2of3" not in r])
    merge_refuses(c, d, "need each of 1..K", "refuses a missing part")
    d = fresh_copy(c, "r_report"); s = shard_of(d, 1)
    os.remove(os.path.join(d, f"suite-s-shard{s}", n(1) + ".split.json"))
    merge_refuses(c, d, "no split report", "refuses a part without its report")
    d = fresh_copy(c, "r_overlap"); s1, s2 = shard_of(d, 1), shard_of(d, 2)
    r1 = json.load(open(os.path.join(d, f"suite-s-shard{s1}", n(1) + ".split.json")))
    p2 = os.path.join(d, f"suite-s-shard{s2}", n(2) + ".split.json")
    r2 = json.load(open(p2)); r2["kept"] = r2["kept"][:-1] + r1["kept"][:1]; json.dump(r2, open(p2, "w"))
    merge_refuses(c, d, "distinct", "refuses overlapping parts")
    d = fresh_copy(c, "r_short"); s2 = shard_of(d, 2)
    p2 = os.path.join(d, f"suite-s-shard{s2}", n(2) + ".split.json")
    r2 = json.load(open(p2)); r2["kept"] = r2["kept"][:-1]; json.dump(r2, open(p2, "w"))
    merge_refuses(c, d, "keep 10 tests (10 distinct) of 11", "refuses parts missing a test")
    d = fresh_copy(c, "r_sha"); s3 = shard_of(d, 3)
    p3 = os.path.join(d, f"suite-s-shard{s3}", n(3) + ".split.json")
    r3 = json.load(open(p3)); r3["sha256"] = "0" * 64; json.dump(r3, open(p3, "w"))
    merge_refuses(c, d, "collected different tests", "refuses parts that collected different tests")
    d = fresh_copy(c, "r_whole"); s = shard_of(d, 1)
    edit_status(d, s, lambda rows: rows + ["tests/pytest/test_a.py\t0\t1 passed\n"])
    merge_refuses(c, d, "both whole and in parts", "refuses a file run whole and in parts")
    # a crashed part: the joined row carries its exit; compare reports the file unusable
    d = fresh_copy(c, "r_crash"); s = shard_of(d, 2)
    edit_status(d, s, lambda rows: [r.replace("#part2of3\t0\t", "#part2of3\t137\tKILLED ") for r in rows])
    os.remove(os.path.join(d, f"suite-s-shard{s}", n(2) + ".split.json"))
    out = d + "-out"
    p = run([PY, os.path.join(c.tools, "merge_shards.py"), d, out, "--prefix", "suite-s-", "--shards", "2"])
    st = {l.split("\t")[0]: l.rstrip("\n").split("\t")[1:] for l in open(os.path.join(out, "status.tsv"))} if p.returncode == 0 else {}
    check(st.get("tests/pytest/test_a.py", [""])[0] == "137" and "part2of3" in st.get("tests/pytest/test_a.py", ["", ""])[1],
          f"a crashed part's exit is the file's: {st.get('tests/pytest/test_a.py')}")
    empty = c.path("empty.tsv")
    p = run([PY, os.path.join(c.tools, "compare.py"), c.path("whole"), out, "--expect-change", empty])
    check(p.returncode != 0 and "GATE FAIL" in p.stdout, "compare fails on a file with a crashed part")


CASES = [("suite_files", t_suite_files), ("plugin", t_plugin), ("end_to_end", t_end_to_end),
         ("merge_refusals", t_merge_refusals), ("exclude_wide", t_exclude_wide)]


def main():
    keep = "--keep" in sys.argv
    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
        if "merge_refusals" in only:
            only.add("end_to_end")
    c = Ctx(keep)
    try:
        for name, fn in CASES:
            if only is None or name in only:
                print(f"--- {name}")
                fn(c)
    finally:
        c.close()
    print(f"{'FAILED ' + str(len(FAILS)) if FAILS else 'all ok'}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
