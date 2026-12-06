#!/usr/bin/env python3
"""Self-test of the phase 0a gate tools (plan §5 Batch 1 gates, §11).

usage: selftest_tools.py [--old-compare PATH] [--skip-runcap] [--only NAME[,NAME...]]

NAME: compare, aggregate, ci_matrix, shards, runcap, i, ii, iii, iv, v, vi, vii, viii, ix.
Env SELFTEST_TOOLS: the tools directory under test for the runcap cases and
(i)-(vi) (default: this directory), e.g. the old tools extracted with
`git archive <commit> scripts/gate | tar -x -C DIR` (DIR/scripts/gate), to
show that a case fails on them. SELFTEST_RUNCAP overrides runcap.py alone.

Checks, on synthetic inputs only (no test suite run):
- compare.py: every PASS/FAIL branch on synthetic result directories; with
  --old-compare, line-for-line identical to the old gate_compare.py apart
  from the renamed hint text; plus --subset and --allow-change; plus
  --xfail-class and --expect-change (phase 0c Batch 0.0: exact list, an id
  with spaces, unlisted / missing / wrong changes, malformed lines, refusal
  together with --allow-change);
- aggregate.py: each reason line exactly once per file in precedence order,
  missing DONE / union / duplicate / collection checks, record-only modes,
  fail-closed mode, an all-green suite, and the two former CI probe cycles
  (a plain failing test; a new file absent from durations.json);
- ci_matrix.py: mode resolution and per-mode matrices;
- suite_files.py: shard union == file list (disjoint) for N in {1,3,4,7},
  a file absent from durations is still assigned;
- runcap.py: kills a new-session over-cap grandchild, kills an orphan,
  preserves rc 3 with an orphan, terminates while its child keeps forking,
  kills the whole tree and exits 128+N when it gets SIGINT or SIGTERM itself,
  prints "rlimit not applied" where the OS refuses;
- gate hardening Batch 1 (plans-and-findings/gate-hardening-plan.md §5):
  (i) `ps` broken (a shim exiting 1, no `ps` on PATH, a non-executable `ps`):
  exit 137, "KILLED: watchdog blind", nothing left running; (ii) a time.time()
  jump of +3600 s does not kill a healthy child (monotonic clock); (iii) a
  refused --out inside a linked worktree creates no directory; (iv) rerun.sh
  replaces only the rerun file's status line (regex collision); (v)
  source.txt written at start and end, appended by rerun.sh, printed by
  compare.py; (vi) a hung `ps` makes the scan blind after its timeout, with a
  warning and no crash; and from the Batch 1 implementation review: (vii) a
  new-session descendant seen before `ps` went blind is killed (session-id
  fallback); (viii) with a hung `ps` the blind kill comes after 2 scans;
  (ix) the ps walk ends when a recorded pid was reused.
  Temporary directories are removed at the end.
Exit 1 on any failed check.
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
PY = sys.executable
# tools under test (override to check that a self-test case can fail on an old version)
TOOLS = os.path.abspath(os.environ.get("SELFTEST_TOOLS", HERE))
RUNCAP = os.environ.get("SELFTEST_RUNCAP", os.path.join(TOOLS, "runcap.py"))
FAILS = []
SCRATCH = []
PS_TIMEOUT = 10   # runcap.PS_TIMEOUT (not imported: the tools under test may be another version)


def scratch(prefix):
    """A temporary directory, removed at the end of the run."""
    d = tempfile.mkdtemp(prefix=prefix)
    SCRATCH.append(d)
    return d


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


# ------------------------------------------------------------------ synthetic results
def xml_for(cases):
    tcs = []
    for name, kind in cases:
        inner = {"pass": "", "fail": "<failure message='x'/>", "error": "<error message='x'/>",
                 "skip": "<skipped type='pytest.skip' message='x'/>",
                 "xfail": "<skipped type='pytest.xfail' message='x'/>"}[kind]
        tcs.append(f"<testcase classname='tests.pytest.t' name='{name}' time='1.0'>{inner}</testcase>")
    return f"<?xml version='1.0'?><testsuites><testsuite>{''.join(tcs)}</testsuite></testsuites>"


def make_dir(root, rows, done=True, collected=None, marker=True):
    """rows: list of (file, rc, summary, cases or None(no xml), log_text)."""
    os.makedirs(root, exist_ok=True)
    if marker:
        open(os.path.join(root, ".run_suite_out"), "w").close()
    with open(os.path.join(root, "status.tsv"), "w") as fh:
        for f, rc, summ, cases, logtxt in rows:
            fh.write(f"{f}\t{rc}\t{summ}\n")
            n = f.replace("/", "_")
            if cases is not None:
                with open(os.path.join(root, n + ".xml"), "w") as x:
                    x.write(xml_for(cases))
            with open(os.path.join(root, n + ".log"), "w") as lg:
                lg.write(logtxt or "")
    if done:
        open(os.path.join(root, "DONE"), "w").close()
    if collected is not None:
        with open(os.path.join(root, "collected_files.json"), "w") as fh:
            json.dump(collected, fh)


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


# ------------------------------------------------------------------ compare.py
def test_compare(old):
    tmp = scratch(prefix="selftest_cmp_")
    A = ("tests/pytest/a.py", "0", "2 passed", [("t1", "pass"), ("t2", "pass")], "")
    cases = {
        "identical": ([A], [A], []),
        "regression": ([A], [("tests/pytest/a.py", "1", "1 failed", [("t1", "pass"), ("t2", "fail")], "")], []),
        "disappeared": ([A], [("tests/pytest/a.py", "0", "1 passed", [("t1", "pass")], "")], []),
        "undeclared-new-file": ([A], [A, ("tests/pytest/b.py", "0", "1 passed", [("u", "pass")], "")], []),
        "declared-new-file": ([A], [A, ("tests/pytest/b.py", "0", "1 passed", [("u", "pass")], "")],
                              ["--new-file", "tests/pytest/b.py"]),
        "unusable-one-side": ([A], [("tests/pytest/a.py", "137", "KILLED", None, "")], []),
        "unusable-both": ([("tests/pytest/a.py", "137", "KILLED", None, "")],
                          [("tests/pytest/a.py", "137", "KILLED", None, "")], []),
        "unusable-both-ack": ([("tests/pytest/a.py", "137", "KILLED", None, "")],
                              [("tests/pytest/a.py", "137", "KILLED", None, "")],
                              ["--ack-unusable", "tests/pytest/a.py"]),
        "exit5-file": ([A, ("tests/pytest/e.py", "5", "no tests ran", [], "")],
                       [A, ("tests/pytest/e.py", "5", "no tests ran", [], "")], []),
    }
    expect_pass = {"identical", "declared-new-file", "unusable-both-ack", "exit5-file"}
    for name, (b, c, extra) in cases.items():
        bd, cd = os.path.join(tmp, name, "b"), os.path.join(tmp, name, "c")
        make_dir(bd, b)
        make_dir(cd, c)
        new = run([PY, os.path.join(HERE, "compare.py"), bd, cd] + extra)
        check(f"compare {name}: {'PASS' if name in expect_pass else 'FAIL'}",
              (new.returncode == 0) == (name in expect_pass), new.stdout[-300:])
        if old:
            o = run([PY, old, bd, cd] + extra)
            same = new.stdout.replace("rerun with rerun.sh", "rerun with gate_rerun.sh") == o.stdout
            check(f"compare {name}: identical to gate_compare.py", same and new.returncode == o.returncode)
    bd, cd = os.path.join(tmp, "missing-done", "b"), os.path.join(tmp, "missing-done", "c")
    make_dir(bd, [A])
    make_dir(cd, [A], done=False)
    r = run([PY, os.path.join(HERE, "compare.py"), bd, cd])
    check("compare missing DONE: FAIL", r.returncode == 1)
    # --subset: candidate ran only a.py; baseline has a.py and b.py
    B = ("tests/pytest/b.py", "0", "1 passed", [("u", "pass")], "")
    bd, cd = os.path.join(tmp, "subset", "b"), os.path.join(tmp, "subset", "c")
    make_dir(bd, [A, B])
    make_dir(cd, [A])
    r0 = run([PY, os.path.join(HERE, "compare.py"), bd, cd])
    r1 = run([PY, os.path.join(HERE, "compare.py"), bd, cd, "--subset"])
    check("compare partial run FAILS without --subset", r0.returncode == 1)
    check("compare partial run PASSES with --subset", r1.returncode == 0, r1.stdout[-300:])
    # --allow-change
    bd, cd = os.path.join(tmp, "allow", "b"), os.path.join(tmp, "allow", "c")
    make_dir(bd, [A])
    make_dir(cd, [("tests/pytest/a.py", "1", "1 failed", [("t1", "pass"), ("t2", "fail")], "")])
    r = run([PY, os.path.join(HERE, "compare.py"), bd, cd, "--allow-change", "tests.pytest.t::t2"])
    check("compare --allow-change turns a listed regression into PASS",
          r.returncode == 0 and "allowed changes (1)" in r.stdout, r.stdout[-300:])
    test_compare_expect(tmp)


def test_compare_expect(tmp):
    """--xfail-class and --expect-change (refactor phase 0c, Batch 0.0)."""
    cmp_ = os.path.join(HERE, "compare.py")
    SP = "t sp[kde-MAP and 95% KDE HPD]"          # an id with spaces, as on Linux
    F = "tests/pytest/a.py"
    base = [(F, "0", "x", [("t1", "pass"), (SP, "skip"), ("t3", "xfail"), ("t4", "pass"), ("t6", "skip")], "")]
    cand = [(F, "1", "x", [("t1", "pass"), (SP, "fail"), ("t3", "pass"), ("t4", "xfail"), ("t6", "xfail"),
                           ("t5", "pass")], "")]
    bd, cd = os.path.join(tmp, "expect", "b"), os.path.join(tmp, "expect", "c")
    make_dir(bd, base)
    make_dir(cd, cand)
    I = "tests.pytest.t::"
    full = [f"{I}{SP}\tskipped\tfailed", f"{I}t3\txfailed\tpassed", f"{I}t4\tpassed\txfailed",
            f"{I}t6\tskipped\txfailed"]

    def exp(name, lines):
        p = os.path.join(tmp, "expect", name + ".tsv")
        with open(p, "w") as fh:
            fh.write("# comment line\n\n" + "\n".join(lines) + "\n")
        return run([PY, cmp_, bd, cd, "--expect-change", p])

    # without the new options: skip->xfail is invisible, skip->fail only informational,
    # passed->xfailed is a regression (unchanged behaviour)
    r = run([PY, cmp_, bd, cd])
    check("compare (no new option): unchanged, passed->skipped regression FAILS, no xfailed class",
          r.returncode == 1 and "1 regressions" in r.stdout and " skipped, " not in r.stdout and "skipped/xfailed" in r.stdout, r.stdout[-400:])
    r = run([PY, cmp_, bd, cd, "--xfail-class"])
    check("compare --xfail-class: skipped -> xfailed shown as an outcome change",
          "t6: skipped -> xfailed" in r.stdout and " skipped, " in r.stdout, r.stdout[-400:])
    r = exp("full", full)
    check("compare --expect-change: exact list (id with spaces, skip->fail, xfail->pass, pass->xfail, "
          "skip->xfail; new passing test exempt) PASSES",
          r.returncode == 0 and "expected changes that happened: 4 of 4" in r.stdout, r.stdout[-500:])
    r = exp("missing", full[:3])
    check("compare --expect-change: an unlisted skip->xfail FAILS",
          r.returncode == 1 and "1 outcome changes not in --expect-change" in r.stdout
          and "t6\tskipped\txfailed" in r.stdout, r.stdout[-400:])
    r = exp("extra", full + [f"{I}t1\tpassed\tfailed"])
    check("compare --expect-change: a listed change that does not happen FAILS",
          r.returncode == 1 and "1 listed changes did not happen" in r.stdout, r.stdout[-400:])
    r = exp("wrongto", full[:1] + [f"{I}t3\txfailed\tfailed"] + full[2:])
    check("compare --expect-change: a listed change with the wrong TO FAILS",
          r.returncode == 1 and "not in --expect-change" in r.stdout and "did not happen" in r.stdout,
          r.stdout[-400:])
    r = exp("spaces", [l.replace("\t", " ") for l in full])
    check("compare --expect-change: space-separated lines are malformed and FAIL",
          r.returncode == 1 and "malformed" in r.stdout, r.stdout[-400:])
    p = os.path.join(tmp, "expect", "full.tsv")
    r = run([PY, cmp_, bd, cd, "--expect-change", p, "--allow-change", f"{I}t4"])
    check("compare --expect-change with --allow-change is refused (exit 2)",
          r.returncode == 2 and "mutually exclusive" in r.stdout, r.stdout[-300:])


# ------------------------------------------------------------------ aggregate.py
def agg(mode, art, expected, gl, exit5, extra=()):
    return run([PY, os.path.join(HERE, "aggregate.py"), "--mode", mode, "--artifacts", art,
                "--expected-shards", str(expected), "--git-list", gl, "--exit5", exit5] + list(extra))


def test_aggregate():
    tmp = scratch(prefix="selftest_agg_")
    files = {
        "ok": ("tests/pytest/ok.py", "0", "1 passed", [("t", "pass")], ""),
        "failed": ("tests/pytest/failed.py", "1", "1 failed", [("t", "fail")], ""),
        "killed": ("tests/pytest/killed.py", "137", "[runcap] KILLED: timeout 60s", None,
                   "[runcap] KILLED: timeout 60s\n"),
        "selfkill": ("tests/pytest/selfkill.py", "247", "", None, ""),
        "rc1-green": ("tests/pytest/rc1green.py", "1", "1 passed", [("t", "pass")], ""),
        "rc0-fail": ("tests/pytest/rc0fail.py", "0", "1 passed", [("t", "fail")], ""),
        "exit5-ok": ("tests/pytest/test_mcmc.py", "5", "no tests ran", [], ""),
        "exit5-bad": ("tests/pytest/empty.py", "5", "no tests ran", [], ""),
        "modskip": ("tests/pytest/modskip.py", "5", "1 skipped", [("m", "skip")], ""),
    }
    expect = {"failed": "failed", "killed": "killed", "selfkill": "unusable", "rc1-green": "unusable",
              "rc0-fail": "unusable", "exit5-bad": "exit5-not-allowed", "modskip": "module-skipped"}
    allf = [v[0] for v in files.values()]
    gl = os.path.join(tmp, "git.txt")
    with open(gl, "w") as fh:
        fh.write("\n".join(allf) + "\n")
    exit5 = os.path.join(tmp, "exit5.txt")
    with open(exit5, "w") as fh:
        fh.write("tests/pytest/test_mcmc.py\n")
    coll = {"collected": [f for f in allf if f not in ("tests/pytest/test_mcmc.py", "tests/pytest/empty.py",
                                                      "tests/pytest/modskip.py")],
            "module_skipped": ["tests/pytest/modskip.py"], "errored": []}
    art = os.path.join(tmp, "a1")
    rows = list(files.values())
    make_dir(os.path.join(art, "suite-suite-s1-shard1"), rows[:5], collected=coll)
    make_dir(os.path.join(art, "suite-suite-s1-shard2"), rows[5:])
    r = agg("suite", art, 2, gl, exit5)
    out = r.stdout.splitlines()
    check("aggregate prints the resolved mode first", out and out[0] == "mode: suite")
    for key, reason in expect.items():
        f = files[key][0]
        lines = [l for l in out if l.endswith(f) and not l.startswith("collection")]
        check(f"aggregate {key}: exactly one line '{reason}'", lines == [f"{reason}: {f}"], str(lines))
    for key in ("ok", "exit5-ok"):
        check(f"aggregate {key}: no line", not any(l.endswith(files[key][0]) and not l.startswith("collection")
                                                 for l in out))
    coll_lines = [l for l in out if l.startswith("collection")]
    check("aggregate: only the empty file is a collection mismatch",
          coll_lines == ["collection-mismatch: tests/pytest/empty.py"], str(coll_lines))
    check("aggregate suite with problems exits 1", r.returncode == 1)

    # all green, plus the former cycle 4: a file absent from durations is assigned and runs
    art2 = os.path.join(tmp, "a2")
    okrows = [("tests/pytest/ok.py", "0", "1 passed", [("t", "pass")], ""),
              ("tests/pytest/newfile.py", "0", "1 passed", [("t", "pass")], "")]
    gl2 = os.path.join(tmp, "git2.txt")
    with open(gl2, "w") as fh:
        fh.write("tests/pytest/ok.py\ntests/pytest/newfile.py\n")
    durs = os.path.join(tmp, "dur.json")
    with open(durs, "w") as fh:
        json.dump({"tests/pytest/ok.py": 10.0}, fh)
    assigned = []
    for i in (1, 2):
        p = run([PY, os.path.join(HERE, "suite_files.py"), "--tree", REPO, "--shard", f"{i}/2",
                 "--durations", durs, "--files", "tests/pytest/ok.py", "tests/pytest/newfile.py"])
        assigned += [l.split("\t")[0] for l in p.stdout.splitlines() if l]
    check("suite_files assigns a file absent from durations (former cycle 4)",
          sorted(assigned) == ["tests/pytest/newfile.py", "tests/pytest/ok.py"], str(assigned))
    c2 = {"collected": ["tests/pytest/ok.py", "tests/pytest/newfile.py"], "module_skipped": [], "errored": []}
    make_dir(os.path.join(art2, "suite-suite-s1-shard1"), okrows[:1], collected=c2)
    make_dir(os.path.join(art2, "suite-suite-s1-shard2"), okrows[1:])
    r = agg("suite", art2, 2, gl2, exit5)
    check("aggregate all-green suite exits 0", r.returncode == 0, r.stdout[-300:])

    # missing DONE, missing shard, duplicate, file in no shard
    art3 = os.path.join(tmp, "a3")
    make_dir(os.path.join(art3, "suite-suite-s1-shard1"), okrows[:1], collected=c2, done=False)
    r = agg("suite", art3, 2, gl2, exit5)
    check("aggregate reports missing DONE and missing shard",
          "missing-shard: suite-suite-s1-shard1" in r.stdout and "missing-shard: suite-suite-s1-shard2" in r.stdout
          and r.returncode == 1, r.stdout[-400:])
    art4 = os.path.join(tmp, "a4")
    make_dir(os.path.join(art4, "suite-suite-s1-shard1"), okrows, collected=c2)
    make_dir(os.path.join(art4, "suite-suite-s1-shard2"), okrows[:1])
    r = agg("suite", art4, 2, gl2, exit5)
    check("aggregate reports a file in two shards", "union-mismatch: tests/pytest/ok.py (in" in r.stdout)
    art5 = os.path.join(tmp, "a5")
    make_dir(os.path.join(art5, "suite-suite-s1-shard1"), okrows[:1], collected=c2)
    make_dir(os.path.join(art5, "suite-suite-s1-shard2"), [])
    r = agg("suite", art5, 2, gl2, exit5)
    check("aggregate reports a file in no shard", "union-mismatch: tests/pytest/newfile.py (in no shard)" in r.stdout)
    # derisk and sweep only record; unknown mode fails closed
    art6 = os.path.join(tmp, "a6")
    for s in (0, 1):
        for i in (1, 2):
            make_dir(os.path.join(art6, f"suite-derisk-s{s}-shard{i}"),
                     [rows[1]] if i == 1 else [okrows[0]], collected=c2 if (s, i) == (1, 1) else None)
    r = agg("derisk", art6, 4, gl2, exit5)
    check("aggregate derisk records without failing", r.returncode == 0 and "failed:" in r.stdout, r.stdout[-300:])
    # a wholly missing seeding group is reported by its own shard names (review m8)
    art6b = os.path.join(tmp, "a6b")
    for i in (1, 2):
        make_dir(os.path.join(art6b, f"suite-derisk-s1-shard{i}"), [okrows[0]] if i == 1 else [],
                 collected=c2 if i == 1 else None)
    r = agg("derisk", art6b, 4, gl2, exit5)
    check("aggregate derisk names the missing seeding group's shards",
          "missing-shard: suite-derisk-s0-shard1" in r.stdout
          and "missing-shard: suite-derisk-s0-shard2" in r.stdout
          and "missing-shard: suite-derisk-s1-shard3" not in r.stdout, r.stdout[-300:])
    art6c = os.path.join(tmp, "a6c")
    make_dir(os.path.join(art6c, "suite-suite-s1-shard1"), okrows, collected=c2)
    make_dir(os.path.join(art6c, "suite-suite-s0-shard1"), okrows)
    r = agg("suite", art6c, 1, gl2, exit5)
    check("aggregate suite fails on a shard of a seeding group it does not have",
          r.returncode != 0 and "unexpected-shard: suite-suite-s0-shard1" in r.stdout, r.stdout[-300:])
    art7 = os.path.join(tmp, "a7")
    os.makedirs(os.path.join(art7, "sweep-x"))
    with open(os.path.join(art7, "sweep-x", "summary.tsv"), "w") as fh:
        fh.write("tests/pytest/a.py::t\t19\t20\n")
    exp = os.path.join(tmp, "sweep_expected.txt")
    with open(exp, "w") as fh:
        fh.write("tests/pytest/a.py::t\ntests/pytest/b.py::u\n")
    r = agg("sweep", art7, 0, gl2, exit5, ["--sweep-expected", exp])
    check("aggregate sweep records rates and missing tables without failing",
          r.returncode == 0 and "19/20 passed" in r.stdout and "missing table: tests/pytest/b.py::u" in r.stdout,
          r.stdout[-300:])
    r = agg("", art2, 2, gl2, exit5)
    check("aggregate empty mode fails closed", r.returncode == 1 and "unusable-mode" in r.stdout)
    r = agg("bogus", art2, 2, gl2, exit5)
    check("aggregate unknown mode fails closed", r.returncode == 1)


# ------------------------------------------------------------------ ci_matrix.py
def test_ci_matrix():
    sys.path.insert(0, HERE)
    import ci_matrix as cm
    s = cm.compute("", 4)
    check("ci_matrix empty mode -> suite", s["mode"] == "suite")
    check("ci_matrix suite: seeded shards only",
          s["suite_matrix"]["include"] == [{"shard": i, "seeding": 1} for i in range(1, 5)])
    d = cm.compute("derisk", 3)
    check("ci_matrix derisk: seeding {0,1} x shards", len(d["suite_matrix"]["include"]) == 6
          and d["expected_shards"] == 6)
    sw = cm.compute("sweep", 3, os.path.join(HERE, "sweep_tests.txt"))
    check("ci_matrix sweep: one job per listed test, no shards",
          len(sw["sweep_matrix"]["include"]) == 6 and not sw["run_suite"] and sw["run_sweep"])
    tmp = scratch(prefix="selftest_cim_")
    empty = os.path.join(tmp, "empty.txt")
    open(empty, "w").close()
    se = cm.compute("sweep", 3, empty)
    check("ci_matrix sweep with an empty list: no sweep job", not se["run_sweep"])
    rr = cm.compute("rerun", 3, nodeids="a::b c::d", reps=3, rlimit="off")
    check("ci_matrix rerun: one job with node ids, reps, rlimit",
          rr["rerun_matrix"]["include"] == [{"nodeids": "a::b c::d", "reps": 3, "rlimit": "off"}])
    p = run([PY, os.path.join(HERE, "ci_matrix.py"), "--mode", "nope", "--shards", "2"])
    check("ci_matrix unknown mode exits 2", p.returncode == 2)


# ------------------------------------------------------------------ shards
def test_shards():
    allf = run(["git", "-C", REPO, "ls-files", "--", ":(glob)tests/pytest/**/test_*.py"]).stdout.split()
    found = run(["find", os.path.join(REPO, "tests", "pytest"), "-name", "test_*.py"]).stdout.split()
    check("git list count equals find count", len(allf) == len(found), f"{len(allf)} vs {len(found)}")
    for n in (1, 3, 4, 7):
        got = []
        for i in range(1, n + 1):
            p = run([PY, os.path.join(HERE, "suite_files.py"), "--tree", REPO, "--shard", f"{i}/{n}",
                     "--durations", os.path.join(HERE, "durations.json")])
            got += [l.split("\t")[0] for l in p.stdout.splitlines() if l]
        check(f"shards N={n}: disjoint and union == git list",
              len(got) == len(set(got)) and sorted(got) == sorted(allf))


# ------------------------------------------------------------------ runcap
ALLOC = "b=bytearray(600*2**20); b[::4096]=b'x'*len(b[::4096]); time.sleep(60)"


def runcap(code, mb=300, timeout=40, rlimit=False):
    """Watchdog cases run with --no-rlimit, so on Linux (where RLIMIT_DATA binds)
    the allocation is stopped by the RSS watchdog, not by a MemoryError."""
    t0 = time.time()
    p = run([PY, RUNCAP, "--mb", str(mb), "--timeout", str(timeout)]
            + ([] if rlimit else ["--no-rlimit"]) + ["--", PY, "-c", code])
    return p, time.time() - t0


def test_runcap():
    p, _ = runcap("import subprocess,sys,time\n"
                  f"subprocess.Popen([sys.executable,'-c',\"import time; {ALLOC}\"],start_new_session=True)\n"
                  "time.sleep(60)\n")
    check("runcap kills a new-session over-cap grandchild", p.returncode == 137 and "KILLED: RSS" in p.stderr,
          p.stderr[-200:])
    p, _ = runcap("import subprocess,sys,time\n"
                  "subprocess.Popen([sys.executable,'-c',\"import time; time.sleep(2); "
                  "b=bytearray(600*2**20); time.sleep(60)\"])\ntime.sleep(1.0)\n")
    check("runcap kills an orphan (seen before its parent exited)",
          p.returncode == 0 and "leftover descendant" in p.stderr, p.stderr[-200:])
    p, _ = runcap("import subprocess,sys\nsubprocess.Popen([sys.executable,'-c','import time; time.sleep(3)'])\n"
                  "sys.exit(3)\n")
    check("runcap preserves exit code 3 with an orphan present", p.returncode == 3)
    p, dt = runcap("import subprocess,sys,time\n"
                   "for _ in range(400):\n"
                   "    subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); time.sleep(0.02)\n",
                   mb=4000, timeout=3)
    time.sleep(1)
    left = run(["ps", "-A", "-o", "command="]).stdout.count("time.sleep(30)")
    check("runcap kill loop terminates while the child keeps forking, nothing left",
          p.returncode == 137 and dt < 60 and left == 0, f"rc {p.returncode} {dt:.0f}s left {left}")
    for sig in (signal.SIGINT, signal.SIGTERM):
        # a unique sleep duration tags the tree (a plain `sleep` child survives an
        # interrupted runcap without the fix: it is in its own session)
        dur = f"{57 + int(sig)}.{os.getpid() % 1000:03d}"
        tag = f"sleep {dur}"
        errf = tempfile.TemporaryFile()
        rp = subprocess.Popen([PY, RUNCAP, "--mb", "4000", "--timeout", "120", "--no-rlimit", "--",
                               "sh", "-c", f"sleep {dur} & sleep {dur}; wait"],
                              stdout=subprocess.DEVNULL, stderr=errf)
        time.sleep(3)
        rp.send_signal(sig)
        # wait(), not communicate(): survivors would hold a pipe open and make
        # communicate() wait for them, hiding them from the count below
        try:
            rp.wait(timeout=60)
        except subprocess.TimeoutExpired:
            rp.kill()
            rp.wait()
        time.sleep(1)
        errf.seek(0)
        err = errf.read().decode(errors="replace")
        left = sum(1 for l in run(["ps", "-A", "-o", "command="]).stdout.splitlines() if l.strip() == tag)
        check(f"runcap kills its whole tree and exits 128+N on its own {sig.name}",
              rp.returncode == 128 + int(sig) and f"KILLED: signal {int(sig)}" in err and left == 0,
              f"rc {rp.returncode} left {left} {err[-160:]}")
        errf.close()
        for line in run(["ps", "-A", "-o", "pid=,command="]).stdout.splitlines():
            if line.split(None, 1)[1:] == [tag]:
                try:
                    os.kill(int(line.split()[0]), signal.SIGKILL)
                except ProcessLookupError:
                    pass
    p, _ = runcap(f"import time\n{ALLOC}\n", mb=300, timeout=40, rlimit=True)
    if sys.platform == "darwin":
        check("runcap reports 'rlimit not applied' on macOS", "rlimit not applied" in p.stderr)
    else:
        check("runcap's RLIMIT_DATA binds on Linux (allocation over the cap fails in the child)",
              "rlimit not applied" not in p.stderr and p.returncode not in (0, 137)
              and "MemoryError" in p.stderr, f"rc {p.returncode} {p.stderr[-200:]}")


# ------------------------------------------------------------------ gate hardening, Batch 1
def write_exe(path, text, mode=0o755):
    with open(path, "w") as fh:
        fh.write(text)
    os.chmod(path, mode)


def survivors(tag):
    """pids whose command line is exactly `tag` (seen with the real ps)."""
    out = []
    for line in run(["ps", "-A", "-o", "pid=,command="]).stdout.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[1].strip() == tag:
            out.append(int(parts[0]))
    return out


def kill_survivors(tag):
    for pid in survivors(tag):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def run_bg(cmd, env, timeout):
    """Run cmd with stderr to a file and wait() (survivors holding a pipe would
    make communicate() wait for them). Returns (rc, stderr, seconds)."""
    errf = tempfile.TemporaryFile()
    t0 = time.monotonic()
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=errf, stdin=subprocess.DEVNULL)
    try:
        p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
    dt = time.monotonic() - t0
    errf.seek(0)
    err = errf.read().decode(errors="replace")
    errf.close()
    return p.returncode, err, dt


def git_c(repo, *args):
    return run(["git", "-C", repo, "-c", "user.name=selftest", "-c", "user.email=selftest@invalid",
                "-c", "commit.gpgsign=false", *args])


def tools_repo(tmp):
    """A throwaway git repo: the tools under test in scripts/gate, one test file."""
    repo = os.path.join(tmp, "repo")
    shutil.copytree(TOOLS, os.path.join(repo, "scripts", "gate"),
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    os.makedirs(os.path.join(repo, "tests", "pytest"))
    with open(os.path.join(repo, "tests", "pytest", "test_x.py"), "w") as fh:
        fh.write("def test_x():\n    pass\n")
    run(["git", "init", "-q", repo])
    git_c(repo, "add", "scripts", "tests")
    git_c(repo, "commit", "-q", "-m", "selftest")
    return repo


PIXI_SHIM = """#!/bin/sh
# selftest pixi shim: 'pixi run python -c ...' prints $SELFTEST_FAKE_PHASIC (the
# provenance lookup); 'pixi run python -m pytest FILE ... --junitxml=X' writes one
# passing testcase to X, appends a line to $SELFTEST_TOUCH if set, prints a summary
[ "$1" = run ] && shift
for a in "$@"; do [ "$a" = "-c" ] && { echo "$SELFTEST_FAKE_PHASIC"; exit 0; }; done
xml=""; f=""; prev=""
for a in "$@"; do
  case "$a" in --junitxml=*) xml="${a#--junitxml=}";; esac
  [ "$prev" = pytest ] && f="$a"
  prev="$a"
done
[ -n "$SELFTEST_TOUCH" ] && echo touched >> "$SELFTEST_TOUCH"
printf '<?xml version="1.0"?><testsuites><testsuite><testcase classname="shim" name="%s" time="0.01"/></testsuite></testsuites>\\n' "$f" > "$xml"
echo "1 passed in 0.01s"
"""


def pixi_env(tmp, **extra):
    shim = os.path.join(tmp, "pixishim")
    os.makedirs(shim, exist_ok=True)
    write_exe(os.path.join(shim, "pixi"), PIXI_SHIM)
    env = dict(os.environ, PATH=shim + os.pathsep + os.environ.get("PATH", ""))
    env.pop("SELFTEST_TOUCH", None)
    env.update(extra)
    return env


def case_i():
    """(i) ps broken: fail closed, nothing left running."""
    tmp = scratch(prefix="selftest_i_")
    variants = [("a ps shim that exits 1", "#!/bin/sh\nexit 1\n", 0o755),
                ("no ps on PATH", None, None),
                ("a ps that is not executable", "#!/bin/sh\nexit 0\n", 0o644)]
    for k, (name, text, mode) in enumerate(variants):
        d = os.path.join(tmp, f"bin{k}")
        os.makedirs(d)
        if text is not None:
            write_exe(os.path.join(d, "ps"), text, mode)
        dur = f"31.{os.getpid() % 1000:03d}{k}"
        tag = f"/bin/sleep {dur}"
        rc, err, dt = run_bg([PY, RUNCAP, "--mb", "4000", "--timeout", "120", "--no-rlimit", "--",
                              "/bin/sh", "-c", f"{tag} & {tag}; wait"], dict(os.environ, PATH=d), 90)
        time.sleep(1)
        left = len(survivors(tag))
        check(f"(i) runcap with {name}: exit 137, 'KILLED: watchdog blind', nothing left",
              rc == 137 and "KILLED: watchdog blind" in err and left == 0 and "Traceback" not in err,
              f"rc {rc} {dt:.0f}s left {left} {err[-300:]!r}")
        kill_survivors(tag)


SITECUSTOMIZE = """import sys, time as _t
_real, _m0 = _t.time, _t.monotonic()
def _jumping():
    # +3600 s once 1 s of real time has passed (a constant offset would not trip a wall-clock timeout)
    return _real() + (3600.0 if _t.monotonic() - _m0 > 1.0 else 0.0)
_t.time = _jumping
sys.stderr.write("[selftest] time.time() jumps +3600 s after 1 s\\n")
"""


def case_ii():
    """(ii) a wall-clock jump does not count toward the timeout."""
    tmp = scratch(prefix="selftest_ii_")
    with open(os.path.join(tmp, "sitecustomize.py"), "w") as fh:
        fh.write(SITECUSTOMIZE)
    env = dict(os.environ, PYTHONPATH=tmp + os.pathsep + os.environ.get("PYTHONPATH", ""))
    rc, err, dt = run_bg([PY, RUNCAP, "--mb", "4000", "--timeout", "10", "--no-rlimit", "--",
                          "/bin/sleep", "2"], env, 60)
    m = re.search(r"\[runcap\] exit 0, peak RSS \d+ MB, (\d+)s", err)
    check("(ii) time.time() jumping +3600 s: child 'sleep 2' with timeout 10 exits 0, reported < 10 s",
          "jumps +3600" in err and rc == 0 and "KILLED" not in err and m is not None and int(m.group(1)) < 10,
          f"rc {rc} {err[-300:]!r}")


def case_iii():
    """(iii) a refused --out inside a linked worktree creates nothing."""
    tmp = scratch(prefix="selftest_iii_")
    repo = tools_repo(tmp)
    wt = os.path.join(tmp, "wt")
    git_c(repo, "worktree", "add", "-q", "--detach", wt)
    out = os.path.join(wt, "newparent", "out")
    r = run(["bash", os.path.join(repo, "scripts", "gate", "run_suite.sh"), "--tree", repo, "--out", out,
             "--files", "tests/pytest/test_x.py"])
    check("(iii) run_suite refuses --out inside a linked worktree and creates no directory",
          r.returncode == 2 and "refusing --out inside the linked worktree" in r.stderr
          and not os.path.exists(os.path.join(wt, "newparent")),
          f"rc {r.returncode} newparent exists {os.path.exists(os.path.join(wt, 'newparent'))} {r.stderr[-200:]!r}")


def case_iv():
    """(iv) rerun.sh replaces only the rerun file's status line."""
    tmp = scratch(prefix="selftest_iv_")
    repo = tools_repo(tmp)
    out = os.path.join(tmp, "out")
    rows = [("tests/pytest/test_a.py", "1", "1 failed", [("t", "fail")], ""),
            ("tests/pytest/test_aXpy", "0", "2 passed", [("t", "pass")], ""),
            ("tests/pytest/test_b.py", "0", "1 passed", [("t", "pass")], "")]
    make_dir(out, rows)
    r = run(["bash", os.path.join(repo, "scripts", "gate", "rerun.sh"), "--out", out, "tests/pytest/test_a.py"],
            env=pixi_env(tmp, SELFTEST_FAKE_PHASIC=""))
    with open(os.path.join(out, "status.tsv")) as fh:
        lines = fh.read().splitlines()
    a = [l for l in lines if l.split("\t")[0] == "tests/pytest/test_a.py"]
    check("(iv) rerun.sh replaces only the rerun file's line (regex collision test_a.py / test_aXpy)",
          r.returncode == 0 and len(lines) == 3 and "tests/pytest/test_aXpy\t0\t2 passed" in lines
          and "tests/pytest/test_b.py\t0\t1 passed" in lines and len(a) == 1
          and a[0].startswith("tests/pytest/test_a.py\t0\t1 passed"),
          f"rc {r.returncode} lines {lines} {r.stderr[-200:]!r}")


def case_v():
    """(v) source.txt: start and end records, rerun record, printed by compare.py."""
    tmp = scratch(prefix="selftest_v_")
    repo = tools_repo(tmp)
    head = git_c(repo, "rev-parse", "HEAD").stdout.strip()
    fake = os.path.join(tmp, "fakeenv", "phasic")
    os.makedirs(fake)
    init = os.path.join(fake, "__init__.py")
    with open(init, "w") as fh:
        fh.write("# fake installed package\n")
    out = os.path.join(tmp, "out")
    # the shim's fake test run edits the "installed" package: the end record must flag it
    r = run(["bash", os.path.join(repo, "scripts", "gate", "run_suite.sh"), "--tree", repo, "--out", out],
            env=pixi_env(tmp, SELFTEST_FAKE_PHASIC=fake, SELFTEST_TOUCH=init))
    src_path = os.path.join(out, "source.txt")
    src = open(src_path).read() if os.path.exists(src_path) else ""
    check("(v) run_suite writes source.txt at start and end (commit, clean tree, installed, change flagged)",
          r.returncode == 0 and os.path.exists(os.path.join(out, "DONE"))
          and src.count("record: start") == 1 and src.count("record: end") == 1
          and src.count(f"commit: {head}") == 2 and "tree-diff: sha256:" in src and " clean" in src
          and f"installed: {fake} sha256:" in src and "changed since start: installed" in src,
          f"rc {r.returncode} {src[-500:]!r} {r.stderr[-200:]!r}")
    r2 = run(["bash", os.path.join(repo, "scripts", "gate", "rerun.sh"), "--out", out, "tests/pytest/test_x.py"],
             env=pixi_env(tmp, SELFTEST_FAKE_PHASIC=fake))
    src = open(src_path).read() if os.path.exists(src_path) else ""
    check("(v) rerun.sh appends a rerun record with its files",
          r2.returncode == 0 and src.count("record: rerun") == 1 and "files: tests/pytest/test_x.py" in src
          and src.count(f"commit: {head}") == 3, f"rc {r2.returncode} {src[-400:]!r}")
    c = run([PY, os.path.join(TOOLS, "compare.py"), out, out])
    check("(v) compare.py prints both directories' source.txt",
          c.returncode == 0 and c.stdout.count("source of ") == 2 and c.stdout.count(f"commit: {head}") == 6,
          c.stdout[:400])
    bare = os.path.join(tmp, "bare")
    make_dir(bare, [("tests/pytest/a.py", "0", "1 passed", [("t1", "pass")], "")])
    c = run([PY, os.path.join(TOOLS, "compare.py"), bare, bare])
    check("(v) compare.py prints no source lines for a directory without source.txt",
          c.returncode == 0 and "source of " not in c.stdout, c.stdout[:300])


def case_vi():
    """(vi) a hung ps: blind after its timeout, a warning, no crash."""
    tmp = scratch(prefix="selftest_vi_")
    d = os.path.join(tmp, "bin")
    os.makedirs(d)
    dur = f"30.{os.getpid() % 1000:03d}"
    write_exe(os.path.join(d, "ps"), f"#!/bin/sh\n/bin/sleep {dur}\n")
    rc, err, dt = run_bg([PY, RUNCAP, "--mb", "4000", "--timeout", "120", "--no-rlimit", "--",
                          "/bin/sleep", "3"], dict(os.environ, PATH=d), 150)
    time.sleep(1)
    left = len(survivors(f"/bin/sleep {dur}"))
    check("(vi) hung ps: 'WARNING: watchdog blind (ps did not finish within 10s)', exit 0, "
          f"no traceback, under {4.5 * PS_TIMEOUT:.0f} s, no hung ps left",
          rc == 0 and "WARNING: watchdog blind (ps did not finish within 10s)" in err
          and "Traceback" not in err and "KILLED" not in err and dt < 4.5 * PS_TIMEOUT and left == 0,
          f"rc {rc} {dt:.0f}s left {left} {err[-300:]!r}")
    kill_survivors(f"/bin/sleep {dur}")


def case_vii():
    """(vii) review m1: a new-session descendant seen before ps went blind is
    killed by the session-id fallback."""
    tmp = scratch(prefix="selftest_vii_")
    d = os.path.join(tmp, "bin")
    os.makedirs(d)
    real_ps = shutil.which("ps")
    cnt = os.path.join(tmp, "count")
    # the real ps for the first 6 scans (about 3 s), then a ps that exits 1
    write_exe(os.path.join(d, "ps"),
              f"#!/bin/sh\nread n < '{cnt}' 2>/dev/null || n=0\nn=$((n+1))\necho $n > '{cnt}'\n"
              f"[ $n -le 6 ] && exec {real_ps} \"$@\"\nexit 1\n")
    dur_s, dur_g = f"42.{os.getpid() % 1000:03d}1", f"42.{os.getpid() % 1000:03d}2"
    code = ("import subprocess,time\n"
            f"subprocess.Popen(['/bin/sleep','{dur_s}'],start_new_session=True)\n"
            f"subprocess.Popen(['/bin/sleep','{dur_g}'])\n"
            "time.sleep(60)\n")
    rc, err, dt = run_bg([PY, RUNCAP, "--mb", "4000", "--timeout", "120", "--no-rlimit", "--", PY, "-c", code],
                         dict(os.environ, PATH=d), 90)
    time.sleep(1)
    ls, lg = len(survivors(f"/bin/sleep {dur_s}")), len(survivors(f"/bin/sleep {dur_g}"))
    check("(vii) blind kill also kills a new-session descendant seen before ps went blind",
          rc == 137 and "KILLED: watchdog blind" in err and ls == 0 and lg == 0,
          f"rc {rc} {dt:.0f}s left new-session {ls} in-group {lg} {err[-300:]!r}")
    kill_survivors(f"/bin/sleep {dur_s}")
    kill_survivors(f"/bin/sleep {dur_g}")


def case_viii():
    """(viii) review m2: with a hung ps the fail-closed kill comes after 2 hung
    scans, not 10."""
    tmp = scratch(prefix="selftest_viii_")
    d = os.path.join(tmp, "bin")
    os.makedirs(d)
    write_exe(os.path.join(d, "ps"), f"#!/bin/sh\n/bin/sleep 29.{os.getpid() % 1000:03d}\n")
    dur = f"200.{os.getpid() % 1000:03d}"
    rc, err, dt = run_bg([PY, RUNCAP, "--mb", "4000", "--timeout", "300", "--no-rlimit", "--",
                          "/bin/sleep", dur], dict(os.environ, PATH=d), 200)
    time.sleep(1)
    left = len(survivors(f"/bin/sleep {dur}")) + len(survivors(f"/bin/sleep 29.{os.getpid() % 1000:03d}"))
    check(f"(viii) hung ps: 'KILLED: watchdog blind' within {3.5 * PS_TIMEOUT:.0f} s (2 hung scans), nothing left",
          rc == 137 and "KILLED: watchdog blind" in err and dt < 3.5 * PS_TIMEOUT and left == 0,
          f"rc {rc} {dt:.0f}s left {left} {err[-300:]!r}")
    kill_survivors(f"/bin/sleep {dur}")
    kill_survivors(f"/bin/sleep 29.{os.getpid() % 1000:03d}")


M3_SCRIPT = r'''
import importlib.util, os, subprocess, sys
spec = importlib.util.spec_from_file_location("rc", sys.argv[1]); rc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rc)
child = subprocess.Popen(["/bin/sleep", sys.argv[2]], start_new_session=True)
me = os.getpid(); FAKE = 4000001   # never a real pid; never signalled (its start time "changed")
procs = {child.pid: (me, 1, 1, "t-child"), FAKE: (child.pid, 1, 1, "t-new")}
seen = {child.pid: "t-child", FAKE: "t-old"}
new_api = hasattr(rc, "terminate")
rc.scan = (lambda exclude, c=None: (dict(procs), None)) if new_api else (lambda exclude: dict(procs))
rc.kill_tree(me, child if new_api else child.pid, seen)
child.wait()
print("walk returned")
'''


def case_ix():
    """(ix) review m3: the ps walk ends when a recorded pid was reused (start
    time changed) instead of looping forever."""
    tmp = scratch(prefix="selftest_ix_")
    script = os.path.join(tmp, "m3.py")
    with open(script, "w") as fh:
        fh.write(M3_SCRIPT)
    dur = f"33.{os.getpid() % 1000:03d}"
    try:
        p = run([PY, script, RUNCAP, dur], timeout=20)
        ok, detail = p.returncode == 0 and "walk returned" in p.stdout, p.stderr[-300:]
    except subprocess.TimeoutExpired:
        ok, detail = False, "kill_tree did not return within 20 s"
    kill_survivors(f"/bin/sleep {dur}")
    check("(ix) the ps walk returns when a recorded pid's start time changed (pid reuse)", ok, detail)


HARDENING = {"i": case_i, "ii": case_ii, "iii": case_iii, "iv": case_iv, "v": case_v, "vi": case_vi,
             "vii": case_vii, "viii": case_viii, "ix": case_ix}


def main():
    old = None
    if "--old-compare" in sys.argv:
        old = sys.argv[sys.argv.index("--old-compare") + 1]
    only = None
    if "--only" in sys.argv:
        only = set(sys.argv[sys.argv.index("--only") + 1].split(","))
        unknown = only - {"compare", "aggregate", "ci_matrix", "shards", "runcap"} - set(HARDENING)
        if unknown:
            sys.exit(f"selftest_tools: unknown --only name(s) {sorted(unknown)}")
    want = lambda name: only is None or name in only
    print(f"tools under test: {TOOLS} (runcap {RUNCAP})")
    if want("compare"):
        test_compare(old)
    if want("aggregate"):
        test_aggregate()
    if want("ci_matrix"):
        test_ci_matrix()
    if want("shards"):
        test_shards()
    if "--skip-runcap" not in sys.argv:
        if want("runcap"):
            test_runcap()
        for name, fn in HARDENING.items():
            if want(name):
                fn()
    for d in SCRATCH:
        shutil.rmtree(d, ignore_errors=True)
    print(f"\n{len(FAILS)} failed check(s)" + (": " + ", ".join(FAILS) if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
