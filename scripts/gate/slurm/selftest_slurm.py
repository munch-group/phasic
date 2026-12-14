#!/usr/bin/env python3
"""Synthetic self-test of the cluster gate runner (cluster plan §6 Batch 2).

usage: selftest_slurm.py [--only NAME,...] [--keep]

Tests merge_shards.py, slurm/shard_job.sh, slurm/gate_submit.sh and
slurm/gate_collect.sh without Slurm and without pytest: fake sbatch, squeue,
sacct, scancel, walls-limits and walls-job-log come first on PATH, and the
tools are copied into a temporary tools folder (a git repository with one
commit, as gate_submit.sh copies the committed scripts/gate into the gate)
whose run_suite.sh is a fake that records its arguments and environment.
compare.py and resources.py are the real ones. GIT_* variables are removed from every command's
environment, so no git command here can reach another repository.
Exit code 0 when every case passes. Env SELFTEST_SLURM_TOOLS=DIR tests the
scripts/gate folder DIR instead of the one holding this file.
"""
import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import traceback

GATE_DIR = os.environ.get("SELFTEST_SLURM_TOOLS") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FAKES = {
    # sbatch: log argv (sbatch.N.argv). With --group FILE (as walls >= 0.4.3): keep a copy of FILE
    # (sbatch.N.group) and print one id per line, 1001 upward across calls; with --test-only print
    # a line per group line and exit FAKE_SBATCH_TESTONLY_RC (0). Exit FAKE_SBATCH_FAIL_RC (75)
    # with a walls refusal at call FAKE_SBATCH_FAIL_AT, submitting nothing.
    "sbatch": "#!" + sys.executable + r'''
import os, shlex, sys
d = os.environ["FAKE_DIR"]
n = int(open(d + "/sbatch.n").read()) + 1 if os.path.exists(d + "/sbatch.n") else 1
open(d + "/sbatch.n", "w").write(f"{n}\n")
open(f"{d}/sbatch.{n}.argv", "w").write("".join(a + "\0" for a in sys.argv[1:]))
if os.environ.get("FAKE_SBATCH_FAIL_AT") == str(n):
    print("walls: refused (later): fake", file=sys.stderr); sys.exit(int(os.environ.get("FAKE_SBATCH_FAIL_RC", "75")))
a = sys.argv[1:]
if "--group" in a:
    text = open(a[a.index("--group") + 1]).read()
    open(f"{d}/sbatch.{n}.group", "w").write(text)
    lines = [l for l in text.split("\n") if l.strip() and not l.lstrip().startswith("#")]
    if "--test-only" in a:
        for k, l in enumerate(lines, 1):
            print(f"line {k} of the group: sbatch: Job 1 to start", file=sys.stderr)
        sys.exit(int(os.environ.get("FAKE_SBATCH_TESTONLY_RC", "0")))
    if os.environ.get("FAKE_SBATCH_GROUP_OUT"):
        print(os.environ["FAKE_SBATCH_GROUP_OUT"]); sys.exit(0)
    first = int(open(d + "/ids").read()) if os.path.exists(d + "/ids") else 1001
    for k in range(len(lines)):
        print(first + k)
    open(d + "/ids", "w").write(str(first + len(lines)))
    sys.exit(0)
print(1000 + n)
''',
    "squeue": r'''#!/bin/bash
printf '%s\n' "$@" > $FAKE_DIR/squeue.argv
[ -f $FAKE_DIR/squeue.rc ] && exit $(cat $FAKE_DIR/squeue.rc)
cat $FAKE_DIR/squeue.out 2>/dev/null; exit 0
''',
    "sacct": r'''#!/bin/bash
echo "fake-sacct $*"
''',
    "scancel": r'''#!/bin/bash
echo "$@" >> $FAKE_DIR/scancel.log
''',
    "walls-limits": r'''#!/bin/bash
cat $FAKE_DIR/limits; exit $(cat $FAKE_DIR/limits.rc 2>/dev/null || echo 0)
''',
    "walls-job-log": r'''#!/bin/bash
echo "$1" >> $FAKE_DIR/joblog.log; echo "fake log of $1: DUE TO TIME LIMIT"
''',
}

FAKE_RUN_SUITE = r'''#!/bin/bash
# fake run_suite.sh: record argv and env; make an --out folder like the real one
d=$FAKE_DIR; out=""; prev=""
for a in "$@"; do [ "$prev" = --out ] && out=$a; prev=$a; done
k=$(basename "$out")
printf '%s\0' "$@" > $d/run_suite.$k.argv
env > $d/run_suite.$k.env
mkdir -p "$out"; : > "$out/status.tsv"; echo DONE > "$out/DONE"
exit ${FAKE_RUN_SUITE_RC:-0}
'''

LIMITS_OK = "format=1\nmax_jobs=16\nlive_jobs=0\njobs_left=16\nsubmissions_left=100\nmax_array=16\n"


class Ctx:
    def __init__(self, keep):
        self.root = tempfile.mkdtemp(prefix="selftest_slurm_")
        self.keep = keep
        self.fake = os.path.join(self.root, "fake")
        self.bin = os.path.join(self.root, "bin")
        self.tools = os.path.join(self.root, "tools")
        os.makedirs(self.fake)
        os.makedirs(self.bin)
        g = os.path.join(self.tools, "scripts", "gate")
        os.makedirs(os.path.join(g, "slurm"))
        for f in ("merge_shards.py", "compare.py", "resources.py"):
            shutil.copy(os.path.join(GATE_DIR, f), g)
        for f in ("shard_job.sh", "gate_submit.sh", "gate_collect.sh", "gate_match.py"):
            shutil.copy(os.path.join(GATE_DIR, "slurm", f), os.path.join(g, "slurm"))
        self.write(os.path.join(g, "run_suite.sh"), FAKE_RUN_SUITE, 0o755)
        self.write(os.path.join(g, "durations.json"), "{}")
        for name, text in FAKES.items():
            self.write(os.path.join(self.bin, name), text, 0o755)
        self.write(os.path.join(self.fake, "limits"), LIMITS_OK)
        self.trees = {}
        for t in ("treeA", "treeB"):
            p = os.path.join(self.root, t, ".pixi", "envs", "default", "bin")
            os.makedirs(p)
            self.write(os.path.join(p, "python"), "#!/bin/sh\n", 0o755)
            self.trees[t] = os.path.join(self.root, t)
        self.git("init", "-q")
        self.commit_tools("tools")

    def git(self, *args):
        # no automatic maintenance: git >= 2.47 detaches it into the background after a commit
        r = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "maintenance.auto=false",
                            "-c", "gc.auto=0", "-C", self.tools, *args],
                           capture_output=True, text=True, env=self.env())
        check(r.returncode == 0, f"git {args}: {r.stderr}")
        return r.stdout

    def commit_tools(self, msg):
        self.git("add", "-A")
        self.git("commit", "-qm", msg)
        return self.git("rev-parse", "HEAD").strip()

    @staticmethod
    def write(path, text, mode=None):
        with open(path, "w") as fh:
            fh.write(text)
        if mode is not None:
            os.chmod(path, mode)

    def env(self, **kw):
        e = {k: v for k, v in os.environ.items() if not k.startswith(("SLURM_", "GIT_"))}
        e["PATH"] = self.bin + os.pathsep + e.get("PATH", "")
        e["FAKE_DIR"] = self.fake
        e.update({k: str(v) for k, v in kw.items()})
        return e

    def script(self, name):
        return os.path.join(self.tools, "scripts", "gate", "slurm", name)

    @staticmethod
    def snap(gate):
        """The gate's copy of the tools, which its jobs run."""
        return os.path.join(gate, "tools")

    @staticmethod
    def snap_script(gate, name):
        return os.path.join(gate, "tools", "scripts", "gate", "slurm", name)

    def run(self, argv, **env):
        return subprocess.run(argv, capture_output=True, text=True, env=self.env(**env), cwd=self.root)

    def read(self, name):
        p = os.path.join(self.fake, name)
        return open(p).read() if os.path.exists(p) else None

    def argv(self, name):
        t = self.read(name)
        return None if t is None else t.split("\0")[:-1]

    def close(self):
        if not self.keep:
            shutil.rmtree(self.root, ignore_errors=True)


def check(cond, msg):
    if not cond:
        raise AssertionError(msg)


# --- helpers for run_suite-style folders -------------------------------------

def src_txt(tag="t", commit="c1", installed="i1", tree="/tree", diff="sha256:0 clean", changed=None):
    """A run_suite.sh source.txt (provenance.py records) with a start and an end record."""
    rec = f"tree: {tree}\ncommit: {commit}\nbranch: b\ntree-diff: {diff}\ninstalled: {installed}\n"
    end = f"changed since start: {changed}\n" if changed else "unchanged since start\n"
    return f"record: start {tag}\n{rec}record: end {tag}\n{rec}{end}"


def make_shard(d, files, done=True, source=""):
    """files: {test file: {test name: outcome}}; outcome passed/failed/skipped.
    source: the source.txt text ("" = a valid default record, None = no source.txt)."""
    os.makedirs(d, exist_ok=True)
    rows = []
    for f, tests in files.items():
        n = f.replace("/", "_")
        cases = []
        for t, o in tests.items():
            inner = {"passed": "", "failed": "<failure message='x'/>", "skipped": "<skipped message='s'/>"}[o]
            cases.append(f"<testcase classname='{n[:-3]}' name='{t}' time='0.1'>{inner}</testcase>")
        with open(os.path.join(d, n + ".xml"), "w") as fh:
            fh.write("<testsuites><testsuite>" + "".join(cases) + "</testsuite></testsuites>")
        with open(os.path.join(d, n + ".log"), "w") as fh:
            fh.write("log\n")
        rc = "1" if "failed" in tests.values() else "0"
        rows.append(f"{f}\t{rc}\t{len(tests)} passed\n")
    with open(os.path.join(d, "status.tsv"), "w") as fh:
        fh.writelines(rows)
    if done:
        Ctx.write(os.path.join(d, "DONE"), "DONE\n")
    if source is not None:
        Ctx.write(os.path.join(d, "source.txt"), source or src_txt())


def merge(c, *args):
    return c.run([sys.executable, os.path.join(c.tools, "scripts", "gate", "merge_shards.py"), *args])


# --- merge_shards.py ---------------------------------------------------------

def t_merge_basic(c):
    src = os.path.join(c.root, "g")
    make_shard(os.path.join(src, "suite-base-shard2"), {"tests/pytest/test_b.py": {"t1": "passed"}}, source=src_txt("two"))
    make_shard(os.path.join(src, "suite-base-shard1"), {"tests/pytest/test_a.py": {"t1": "passed"}}, source=src_txt("one"))
    out = os.path.join(src, "base")
    r = merge(c, src, out, "--prefix", "suite-base-", "--shards", "2")
    check(r.returncode == 0, f"merge failed: {r.stderr}")
    st = open(os.path.join(out, "status.tsv")).read().splitlines()
    check([l.split("\t")[0] for l in st] == ["tests/pytest/test_a.py", "tests/pytest/test_b.py"], f"rows {st}")
    check(open(os.path.join(out, "source.txt")).read() == src_txt("one"), "source.txt not from shard1")
    both = open(os.path.join(out, "source-shards.txt")).read()
    check("===== suite-base-shard1\n" + src_txt("one") in both and "===== suite-base-shard2\n" + src_txt("two") in both,
          f"source-shards.txt {both!r}")
    check(os.path.exists(os.path.join(out, "tests_pytest_test_b.py.xml")), "xml not copied")
    check(open(os.path.join(out, "DONE")).read().startswith("merged from 2 shards"), "DONE text")


def t_merge_missing_shard(c):
    src = os.path.join(c.root, "g")
    make_shard(os.path.join(src, "suite-base-shard1"), {"tests/pytest/test_a.py": {"t1": "passed"}})
    make_shard(os.path.join(src, "suite-base-shard3"), {"tests/pytest/test_c.py": {"t1": "passed"}})
    r = merge(c, src, os.path.join(src, "base"), "--prefix", "suite-base-", "--shards", "3")
    check(r.returncode != 0 and "suite-base-shard2" in r.stderr, f"missing shard not refused: {r.stderr}")
    check(not os.path.exists(os.path.join(src, "base")), "output created on refusal")
    r = merge(c, src, os.path.join(src, "base"), "--prefix", "suite-base-", "--shards", "1")
    check(r.returncode != 0 and "extra" in r.stderr and "suite-base-shard3" in r.stderr, f"extra shard: {r.stderr}")


def t_merge_no_done(c):
    src = os.path.join(c.root, "g")
    make_shard(os.path.join(src, "suite-base-shard1"), {"tests/pytest/test_a.py": {"t1": "passed"}}, done=False)
    r = merge(c, src, os.path.join(src, "base"), "--prefix", "suite-base-", "--shards", "1")
    check(r.returncode != 0 and "no DONE" in r.stderr, f"no DONE not refused: {r.stderr}")


def t_merge_duplicate_file(c):
    src = os.path.join(c.root, "g")
    make_shard(os.path.join(src, "suite-base-shard1"), {"tests/pytest/test_a.py": {"t1": "passed"}})
    make_shard(os.path.join(src, "suite-base-shard2"), {"tests/pytest/test_a.py": {"t1": "passed"}})
    r = merge(c, src, os.path.join(src, "base"), "--prefix", "suite-base-", "--shards", "2")
    check(r.returncode != 0 and "in both" in r.stderr, f"duplicate not refused: {r.stderr}")


def t_merge_shard11(c):
    src = os.path.join(c.root, "g")
    for i in range(1, 12):
        make_shard(os.path.join(src, f"suite-base-shard{i}"), {f"tests/pytest/test_{i:02d}.py": {"t": "passed"}},
                   source=src_txt(f"shard{i}"))
    out = os.path.join(src, "base")
    r = merge(c, src, out, "--prefix", "suite-base-", "--shards", "11")
    check(r.returncode == 0, r.stderr)
    # regression guard: shard 1 sorts before shards 10 and 11 by name, not by number
    check(open(os.path.join(out, "source.txt")).read() == src_txt("shard1"), "source.txt not from shard1")


def t_merge_provenance(c):
    # one side's shards must have tested one build: a tree changed while the tasks ran is refused
    files = {"tests/pytest/test_a.py": {"t1": "passed"}}
    cases = [("commit", src_txt(commit="c2")), ("installed", src_txt(installed="i2")),
             ("tree-diff", src_txt(diff="sha256:1 dirty (1 changed path(s), 0 untracked file(s) under tests/ scripts/)")),
             ("tree", src_txt(tree="/other")), ("changed while", src_txt(changed="commit, installed")),
             ("no source.txt", None)]
    for k, (what, second) in enumerate(cases):
        src = os.path.join(c.root, f"g{k}")
        make_shard(os.path.join(src, "suite-base-shard1"), files)
        make_shard(os.path.join(src, "suite-base-shard2"), {"tests/pytest/test_b.py": {"t1": "passed"}}, source=second)
        out = os.path.join(src, "base")
        r = merge(c, src, out, "--prefix", "suite-base-", "--shards", "2")
        check(r.returncode != 0 and what in r.stderr and "suite-base-shard2" in r.stderr, f"{what}: {r.returncode} {r.stderr}")
        check(not os.path.exists(out), f"{what}: output created on refusal")
    # changed only in shard 1's end record is refused too (not just later shards)
    src = os.path.join(c.root, "g9")
    make_shard(os.path.join(src, "suite-base-shard1"), files, source=src_txt(changed="installed"))
    r = merge(c, src, os.path.join(src, "base"), "--prefix", "suite-base-", "--shards", "1")
    check(r.returncode != 0 and "changed while" in r.stderr, f"shard 1 changed: {r.stderr}")
    # without --prefix (the old rule, sides mixed) there is no provenance check
    src = os.path.join(c.root, "g10")
    make_shard(os.path.join(src, "suite-base-shard1"), files)
    make_shard(os.path.join(src, "suite-cand-shard2"), {"tests/pytest/test_b.py": {"t1": "passed"}}, source=src_txt(commit="c2"))
    r = merge(c, src, os.path.join(src, "x"))
    check(r.returncode == 0, f"no-prefix merge checked provenance: {r.stderr}")


def t_merge_prefix_selects_side(c):
    src = os.path.join(c.root, "g")
    make_shard(os.path.join(src, "suite-base-shard1"), {"tests/pytest/test_a.py": {"t1": "passed"}})
    make_shard(os.path.join(src, "suite-cand-shard1"), {"tests/pytest/test_a.py": {"t1": "failed"}})
    out = os.path.join(src, "base")
    r = merge(c, src, out, "--prefix", "suite-base-", "--shards", "1")
    check(r.returncode == 0, r.stderr)
    check(len(open(os.path.join(out, "status.tsv")).read().splitlines()) == 1, "other side merged too")


def t_merge_refusals(c):
    src = os.path.join(c.root, "g")
    make_shard(os.path.join(src, "suite-base-shard1"), {"tests/pytest/test_a.py": {"t1": "passed"}})
    r = merge(c, src, os.path.join(src, "x"), "--shards", "1")
    check(r.returncode != 0 and "needs --prefix" in r.stderr, f"--shards without --prefix: {r.stderr}")
    os.makedirs(os.path.join(src, "full"))
    Ctx.write(os.path.join(src, "full", "keep"), "x")
    r = merge(c, src, os.path.join(src, "full"), "--prefix", "suite-base-")
    check(r.returncode != 0 and "not empty" in r.stderr, f"non-empty out: {r.stderr}")
    # the old rule without --prefix still works
    r = merge(c, src, os.path.join(src, "old"))
    check(r.returncode == 0, f"no-prefix merge: {r.stderr}")


# --- shard_job.sh --------------------------------------------------------------

def run_shard(c, task="2", rc=0, extra=()):
    gate = os.path.join(c.root, "gate")
    env = dict(SLURM_ARRAY_JOB_ID=77, SLURM_JOB_ID=78, SLURM_CPUS_PER_TASK=2, SLURM_JOB_END_TIME=1,
               PHASIC_SOURCE_DIR="/x", PHASIC_CACHE_DIR="/y", HOME=os.path.join(c.root, "home"), FAKE_RUN_SUITE_RC=rc)
    if task is not None:
        env["SLURM_ARRAY_TASK_ID"] = task
    r = c.run(["bash", c.script("shard_job.sh"), c.tools, c.trees["treeA"], gate, "base", "3", *extra], **env)
    return r, gate


def t_shard_env_and_args(c):
    r, gate = run_shard(c, extra=("--mb", "100", "--files", "tests/pytest/test_a.py"))
    check(r.returncode == 0, f"shard_job failed: {r.stdout}{r.stderr}")
    argv = c.argv("run_suite.suite-base-shard2.argv")
    want = ["--tree", c.trees["treeA"], "--shard", "2/3", "--durations",
            os.path.join(c.tools, "scripts", "gate", "durations.json"),
            "--out", os.path.join(gate, "suite-base-shard2"), "--mb", "100", "--files", "tests/pytest/test_a.py"]
    check(argv == want, f"run_suite argv {argv}")
    env = dict(l.split("=", 1) for l in c.read("run_suite.suite-base-shard2.env").splitlines() if "=" in l)
    check(env["PATH"].split(":")[0] == os.path.join(c.trees["treeA"], ".pixi", "envs", "default", "bin"),
          f"PATH first {env['PATH'].split(':')[0]}")
    home = env.get("HOME", "")
    check(re.fullmatch(r"/tmp/home-77_2\.\w{6}", home) is not None, f"HOME {home}")
    check(not os.path.exists(home), f"HOME {home} not removed at exit")
    check("PHASIC_CACHE_DIR" not in env, "PHASIC_CACHE_DIR not unset (tests expect ~/.phasic_cache)")
    check("PHASIC_SOURCE_DIR" not in env, "PHASIC_SOURCE_DIR not unset")
    check(env.get("PIXI_FROZEN") == "true" and env.get("PIXI_NO_INSTALL") == "true",
          f"pixi run may update the environment: PIXI_FROZEN={env.get('PIXI_FROZEN')} PIXI_NO_INSTALL={env.get('PIXI_NO_INSTALL')}")
    slurm = sorted(k for k in env if k.startswith("SLURM_"))
    check(slurm == ["SLURM_CPUS_PER_TASK"], f"SLURM vars left: {slurm}")
    m = open(os.path.join(gate, "done", "base-2")).read()
    check(m.startswith("rc=0 job=77_2 "), f"marker {m!r}")


def t_shard_failure_rc(c):
    r, gate = run_shard(c, rc=4)
    check(r.returncode == 4, f"exit {r.returncode}")
    check(open(os.path.join(gate, "done", "base-2")).read().startswith("rc=4 "), "marker rc")


def t_shard_not_array(c):
    r, gate = run_shard(c, task=None)
    check(r.returncode == 2 and "not an array task" in r.stderr, f"{r.returncode} {r.stderr}")
    check(not os.path.exists(os.path.join(gate, "done")), "marker written for a non-array run")
    r, gate = run_shard(c, task="4")
    check(r.returncode == 2 and "outside 1..3" in r.stderr, f"task outside: {r.stderr}")


# --- gate_submit.sh -------------------------------------------------------------

def submit(c, *extra, gate=None, sides=("base=treeA", "cand=treeB"), shards="3", **env):
    gate = gate or os.path.join(c.root, "gate")
    argv = ["bash", c.script("gate_submit.sh"), "--gate", gate, "--shards", shards]
    for s in sides:
        n, t = s.split("=")
        argv += ["--side", f"{n}={c.trees.get(t, t)}"]
    return c.run(argv + list(extra), **env), gate


def group_lines(c, n):
    """The group file of sbatch call n, each line split as walls splits it."""
    text = c.read(f"sbatch.{n}.group")
    return None if text is None else [shlex.split(l) for l in text.splitlines() if l.strip()]


def t_submit_two_sides(c):
    r, gate = submit(c, "--cpus", "4", "--", "--mb", "100")
    check(r.returncode == 0, f"submit failed: {r.stderr}")
    check(r.stdout.split("\n")[:2] == ["base 1001", "cand 1002"], f"stdout {r.stdout!r}")
    check(c.read("sbatch.n") == "1\n", "one sbatch call for the whole gate")
    check(c.argv("sbatch.1.argv") == ["--group", os.path.join(gate, "group.txt"), "--parsable"],
          f"sbatch argv {c.argv('sbatch.1.argv')}")
    lines = group_lines(c, 1)
    check(len(lines) == 2, f"group lines {lines}")
    for a, side, tree in ((lines[0], "base", "treeA"), (lines[1], "cand", "treeB")):
        for opt in ("--array=1-3", "--export=NONE", "--cpus-per-task=4", "--mem=12G",
                    "--time=01:30:00", f"--output={gate}/logs/{side}-%a.out", "-J", f"gate-{side}"):
            check(opt in a, f"group line for {side} lacks {opt}: {a}")
        for opt in ("--parsable", "--wait", "--test-only", "--group"):
            check(opt not in a, f"group line for {side} has {opt}, which walls refuses on a line")
        i = a.index(c.snap_script(gate, "shard_job.sh"))
        check(a[i + 1:] == [c.snap(gate), c.trees[tree], gate, side, "3", "--mb", "100"], f"script args {a[i + 1:]}")
    t = open(os.path.join(gate, "gate.tsv")).read()
    check("job\tbase\t1001\n" in t and "job\tcand\t1002\n" in t and "shards\t3\n" in t, f"gate.tsv {t}")
    check(f"side\tbase\t{c.trees['treeA']}\t" in t and t.split(f"side\tbase\t")[1].split("\n")[0].split("\t")[2:] == ["3", "none"],
          f"side line with its shard count and no pixi.lock: {t}")


def t_submit_per_side_shards_and_quoting(c):
    # a round in one group: base and cand at --shards, serial at its own count; a gate path
    # and a run_suite option with a space and quotes must reach walls' shlex split intact
    gate = os.path.join(c.root, "my gate's dir")
    r, gate = submit(c, "--", "--files", "tests/pytest/a b.py", gate=gate,
                     sides=("base=treeA", "cand=treeB", "serial=treeA@2"), shards="6")
    check(r.returncode == 0, f"submit failed: {r.stderr}")
    check(r.stdout.split("\n")[:3] == ["base 1001", "cand 1002", "serial 1003"], f"stdout {r.stdout!r}")
    lines = group_lines(c, 1)
    check([[w for w in a if w.startswith("--array=")] for a in lines] == [["--array=1-6"], ["--array=1-6"], ["--array=1-2"]],
          f"arrays {lines}")
    a = lines[2]
    i = a.index(c.snap_script(gate, "shard_job.sh"))
    check(a[i + 1:] == [c.snap(gate), c.trees["treeA"], gate, "serial", "2", "--files", "tests/pytest/a b.py"],
          f"serial script args {a[i + 1:]}")
    check(f"--output={gate}/logs/serial-%a.out" in a, f"output {a}")
    t = open(os.path.join(gate, "gate.tsv")).read()
    check(t.split("side\tserial\t")[1].split("\n")[0].split("\t")[2] == "2" and "job\tserial\t1003\n" in t, t)
    # @N only as digits at the end: a tree path holding '@' is a path
    at = os.path.join(c.root, "tree@x")
    shutil.copytree(c.trees["treeA"], at)
    r, _ = submit(c, gate=os.path.join(c.root, "g2"), sides=(f"base={at}",), shards="1")
    check(r.returncode == 0 and f"side\tbase\t{at}\t" in open(os.path.join(c.root, "g2", "gate.tsv")).read(),
          f"tree with '@': {r.stderr}")


def t_submit_durations(c):
    # --durations FILE: copied into the gate as durations.json, whose absolute path is appended
    # after the pass-through options (run_suite.sh takes the last value); gate.tsv records the
    # copy and its source; a missing file is refused before anything
    d = os.path.join(c.root, "durs.json")
    open(d, "w").write('{"x": 1}')
    rel = os.path.relpath(d, c.root)
    r, gate = submit(c, "--durations", rel, "--", "--mb", "100", gate=os.path.join(c.root, "gd"))
    check(r.returncode == 0, f"submit with --durations failed: {r.stderr}")
    cp = os.path.join(gate, "durations.json")
    for a in group_lines(c, 1):
        i = a.index(c.snap_script(gate, "shard_job.sh"))
        check(a[i + 6:] == ["--mb", "100", "--durations", cp], f"durations copy appended last: {a[i + 6:]}")
    check(open(cp).read() == '{"x": 1}', "durations copied into the gate")
    open(d, "w").write("{}")
    check(open(cp).read() == '{"x": 1}', "the gate's durations follow the source file")
    check(f"durations\t{cp}\t{d}\n" in open(os.path.join(gate, "gate.tsv")).read(), "gate.tsv records the durations copy")
    r, gate = submit(c, "--durations", os.path.join(c.root, "nope.json"), gate=os.path.join(c.root, "gd2"))
    check(r.returncode == 2 and "no file" in r.stderr and not os.path.exists(gate), f"missing durations refused: {r.stderr}")
    r, gate = submit(c, "--", "--durations", d, gate=os.path.join(c.root, "gd3"))
    check(r.returncode == 2 and "set by the job" in r.stderr, "--durations after -- still refused")
    # without --durations the group lines carry none
    r, gate = submit(c, gate=os.path.join(c.root, "gd4"))
    check(all("--durations" not in a for a in group_lines(c, 2)), "no --durations by default")


def t_submit_constraint(c):
    r, gate = submit(c, "--constraint", "gen5", gate=os.path.join(c.root, "gc"))
    check(r.returncode == 0, f"submit with --constraint failed: {r.stderr}")
    for a in group_lines(c, 1):
        check("--constraint=gen5" in a and a.index("--constraint=gen5") < a.index(c.snap_script(gate, "shard_job.sh")),
              f"constraint is an sbatch option of every line: {a}")
    check("constraint\tgen5\n" in open(os.path.join(gate, "gate.tsv")).read(), "gate.tsv records the constraint")
    for bad in ("", "gen5 --mem=1", "gen5;x"):
        r, g = submit(c, "--constraint", bad, gate=os.path.join(c.root, "gcx"))
        check(r.returncode == 2 and not os.path.exists(g), f"bad constraint {bad!r} refused: {r.stderr}")
    r, gate = submit(c, gate=os.path.join(c.root, "gc2"))
    check(all(not w.startswith("--constraint") for a in group_lines(c, 2) for w in a), "no constraint by default")


def t_submit_existing_gate(c):
    gate = os.path.join(c.root, "gate")
    os.makedirs(gate)
    r, _ = submit(c, gate=gate)
    check(r.returncode == 2 and "exists" in r.stderr, r.stderr)
    check(c.read("sbatch.n") is None, "sbatch called")


def t_submit_refused_by_walls(c):
    # walls refuses the whole group (here: "later"): nothing to cancel, exit code passed on,
    # gate.tsv says failed, and collect refuses the gate
    r, gate = submit(c, FAKE_SBATCH_FAIL_AT=1, FAKE_SBATCH_FAIL_RC=75)
    check(r.returncode == 75 and "walls: refused (later)" in r.stderr, f"exit {r.returncode}: {r.stderr}")
    check(c.read("scancel.log") is None, "scancel called after a group refusal")
    t = open(os.path.join(gate, "gate.tsv")).read()
    check("failed\tgroup\tsbatch exit 75" in t and "\njob\t" not in t, t)
    r = c.run(["bash", c.script("gate_collect.sh"), gate])
    check(r.returncode == 2 and "not fully submitted" in r.stderr, r.stderr)


def t_submit_unreadable_ids(c):
    # sbatch exit 0 but not one id per side: the jobs may exist, so what sbatch said is kept
    r, gate = submit(c, FAKE_SBATCH_GROUP_OUT="1001\nweird")
    check(r.returncode == 1 and "1 job id(s) for 2 side(s)" in r.stderr, f"{r.returncode} {r.stderr}")
    t = open(os.path.join(gate, "gate.tsv")).read()
    check("failed\tgroup\tunreadable ids: 1001 weird\n" in t and "\njob\t" not in t, t)


def t_submit_linked_worktree(c):
    # a gate folder inside a linked worktree of the tools checkout is refused (deleted with it)
    if shutil.which("git") is None:
        raise AssertionError("git not found")
    c.git("worktree", "add", "-q", os.path.join(c.root, "wt"))
    r, gate = submit(c, gate=os.path.join(c.root, "wt", "gate"))
    check(r.returncode == 2 and "linked worktree" in r.stderr, f"{r.returncode} {r.stderr}")
    check(c.read("sbatch.n") is None and not os.path.exists(gate), "submitted or created inside a worktree")
    r, gate = submit(c, gate=os.path.join(c.root, "gate"))
    check(r.returncode == 0, f"gate outside the worktree refused: {r.stderr}")


def t_submit_test_only(c):
    gate = os.path.join(c.root, "gate")
    r, _ = submit(c, "--test-only", gate=gate)
    check(r.returncode == 0 and "line 2 of the group" in r.stderr, f"{r.returncode} {r.stderr}")
    a = c.argv("sbatch.1.argv")
    check(a[0:2] == ["--test-only", "--group"] and len(a) == 3, f"argv {a}")
    check(len(group_lines(c, 1)) == 2, "test-only group file")
    check(all(c.script("shard_job.sh") in l for l in group_lines(c, 1)),
          "test-only lines name the checkout's shard_job.sh (no copy is made)")
    check(not os.path.exists(gate), "test-only created the gate folder")
    check(not os.path.exists(a[2]), "test-only left its group file behind")
    r, _ = submit(c, "--test-only", gate=gate, FAKE_SBATCH_TESTONLY_RC=76)
    check(r.returncode == 76 and not os.path.exists(gate), f"test-only exit {r.returncode}")


def t_submit_bad_args(c):
    r, _ = submit(c, sides=("base=treeA", "base=treeB"))
    check(r.returncode == 2 and "twice" in r.stderr, r.stderr)
    r, _ = submit(c, sides=("Base=treeA",))
    check(r.returncode == 2 and "[a-z0-9]" in r.stderr, r.stderr)
    nobuilt = os.path.join(c.root, "nobuilt")
    os.makedirs(nobuilt)
    r, _ = submit(c, sides=(f"base={nobuilt}",))
    check(r.returncode == 2 and "no built pixi environment" in r.stderr, r.stderr)
    r, _ = submit(c, shards="0")
    check(r.returncode == 2 and "--shards" in r.stderr, r.stderr)
    r, _ = submit(c, sides=("base=treeA@0",))
    check(r.returncode == 2 and "shard count" in r.stderr, r.stderr)
    for n in ("done", "logs"):
        r, _ = submit(c, sides=(f"{n}=treeA",))
        check(r.returncode == 2 and "folder of the gate" in r.stderr, f"side name {n}: {r.stderr}")
    for o in (["--tree", "/x"], ["--tree=/x"], ["--out", "/x"], ["--shard", "1/2"], ["--durations", "d"], ["--list"]):
        r, _ = submit(c, "--", "--mb", "100", *o)
        check(r.returncode == 2 and "set by the job itself" in r.stderr, f"pass-through {o}: {r.stderr}")
    check(c.read("sbatch.n") is None, "sbatch called")


# --- gate_collect.sh ------------------------------------------------------------

def submitted_gate(c, outcomes_b, outcomes_c, shards=2, skip=()):
    """A gate as gate_submit.sh + finished shard jobs leave it."""
    r, gate = submit(c, shards=str(shards))
    check(r.returncode == 0, r.stderr)
    for side, outs in (("base", outcomes_b), ("cand", outcomes_c)):
        for i in range(1, shards + 1):
            if (side, i) in skip:
                continue
            files = {f: t for k, (f, t) in enumerate(sorted(outs.items())) if k % shards == i - 1}
            make_shard(os.path.join(gate, f"suite-{side}-shard{i}"), files)
            os.makedirs(os.path.join(gate, "done"), exist_ok=True)
            Ctx.write(os.path.join(gate, "done", f"{side}-{i}"), "rc=0 job=x host=y end=z\n")
    return gate


SUITE = {"tests/pytest/test_a.py": {"t1": "passed", "t2": "passed"},
         "tests/pytest/test_b.py": {"t1": "passed"},
         "tests/pytest/test_c.py": {"t1": "skipped"}}


def collect(c, gate, *extra):
    return c.run(["bash", c.script("gate_collect.sh"), gate, *extra])


def t_collect_live(c):
    gate = submitted_gate(c, SUITE, SUITE)
    c.write(os.path.join(c.fake, "squeue.out"), "999\n1002\n")
    r = collect(c, gate)
    check(r.returncode == 3 and "cand:1002" in r.stderr, f"{r.returncode} {r.stderr}")
    check(c.read("squeue.argv") == "-h\n-o\n%F\n", f"squeue args {c.read('squeue.argv')!r} (%F: array ids of pending and running tasks)")
    check(not os.path.exists(os.path.join(gate, "base")), "merged while live")
    c.write(os.path.join(c.fake, "squeue.rc"), "1")
    r = collect(c, gate)
    check(r.returncode == 3 and "squeue failed" in r.stderr, r.stderr)


def t_collect_missing(c):
    gate = submitted_gate(c, SUITE, SUITE, skip={("cand", 2)})
    r = collect(c, gate)
    check(r.returncode == 1 and "MISSING: side cand shard 2" in r.stdout, f"{r.returncode} {r.stdout} {r.stderr}")
    check("DUE TO TIME LIMIT" in r.stdout and c.read("joblog.log") == "1002_2\n", "walls-job-log not shown")
    check(not os.path.exists(os.path.join(gate, "base")), "merged with a shard missing")
    # a marker with a non-zero rc counts as missing too
    Ctx.write(os.path.join(gate, "done", "cand-2"), "rc=4 job=x host=y end=z\n")
    make_shard(os.path.join(gate, "suite-cand-shard2"), {})
    r = collect(c, gate)
    check(r.returncode == 1 and "rc=4" in r.stdout, r.stdout)


def t_collect_marker_without_done(c):
    # a done-marker with rc=0 but no DONE in the shard folder is a missing shard
    gate = submitted_gate(c, SUITE, SUITE)
    os.remove(os.path.join(gate, "suite-cand-shard1", "DONE"))
    r = collect(c, gate)
    check(r.returncode == 1 and "MISSING: side cand shard 1" in r.stdout and "DONE no" in r.stdout,
          f"{r.returncode} {r.stdout}")


def t_collect_untracked(c):
    gate = submitted_gate(c, SUITE, SUITE)
    Ctx.write(os.path.join(gate, "suite-cand-shard2", "untracked.txt"), "untracked: tests/pytest/test_new.py\n")
    Ctx.write(os.path.join(gate, "suite-base-shard1", "untracked.txt"), "")
    r = collect(c, gate)
    check(r.returncode == 2 and "test_new.py" in r.stdout and "untracked" in r.stderr, f"{r.returncode} {r.stdout} {r.stderr}")
    check(not os.path.exists(os.path.join(gate, "base")), "merged despite untracked test files")


def t_collect_uses_gate_tools(c):
    # collect merges and compares with the gate's copy: a broken compare.py in the checkout
    # (edited after the submit) does not change the verdict
    gate = submitted_gate(c, SUITE, SUITE)
    Ctx.write(os.path.join(c.tools, "scripts", "gate", "compare.py"), "import sys; print('BROKEN'); sys.exit(9)\n")
    r = collect(c, gate)
    check(r.returncode == 0 and "GATE PASS" in r.stdout and "BROKEN" not in r.stdout, f"{r.returncode} {r.stdout} {r.stderr}")
    check(f"== tools: the gate's copy {c.snap(gate)} (commit " in r.stdout and "WARNING" not in r.stderr, r.stdout + r.stderr)
    # a copy without compare.py is refused, not replaced by the checkout's
    os.remove(os.path.join(c.snap(gate), "scripts", "gate", "compare.py"))
    r = collect(c, gate)
    check(r.returncode == 2 and "lacks" in r.stderr, f"{r.returncode} {r.stderr}")


def t_collect_tools_warning_old_gate(c):
    # a gate from before the copy (no snapshot line) uses the scripts beside gate_collect.sh
    gate = submitted_gate(c, SUITE, SUITE)
    t = os.path.join(gate, "gate.tsv")
    Ctx.write(t, "".join(l for l in open(t).read().splitlines(True) if not l.startswith("snapshot\t")))
    shutil.rmtree(c.snap(gate))
    r = collect(c, gate)
    check(r.returncode == 0 and "WARNING" not in r.stderr and "GATE PASS" in r.stdout, f"warning with the same tools: {r.stderr}")
    Ctx.write(t, open(t).read().replace(f"tools\t{c.tools}\t", "tools\t/elsewhere\t"))
    r = collect(c, gate)
    check(r.returncode == 0 and "WARNING" in r.stderr and "/elsewhere" in r.stderr, f"no tools warning: {r.stderr}")


def t_submit_snapshot(c):
    # the jobs run scripts/gate as committed at the tools checkout's HEAD, copied into GATE/tools
    head = c.git("rev-parse", "HEAD").strip()
    r, gate = submit(c, gate=os.path.join(c.root, "gs"))
    check(r.returncode == 0, f"submit failed: {r.stderr}")
    snap = c.snap(gate)
    check(open(os.path.join(snap, "COMMIT")).read() == head + "\n", "COMMIT file")
    # the side line records the sha256 of the tree's pixi.lock
    Ctx.write(os.path.join(c.trees["treeA"], "pixi.lock"), "lock\n")
    r2, g2 = submit(c, gate=os.path.join(c.root, "gs0"), sides=("base=treeA",))
    import hashlib
    check(r2.returncode == 0 and open(os.path.join(g2, "gate.tsv")).read().split("side\tbase\t")[1].split("\n")[0]
          .split("\t")[3] == hashlib.sha256(b"lock\n").hexdigest(), "pixi.lock hash on the side line")
    os.remove(os.path.join(c.trees["treeA"], "pixi.lock"))
    t = open(os.path.join(gate, "gate.tsv")).read()
    check(f"tools\t{c.tools}\t{head}\n" in t and f"snapshot\t{snap}\t{head}\n" in t, f"gate.tsv {t}")
    for rel in ("scripts/gate/slurm/shard_job.sh", "scripts/gate/run_suite.sh", "scripts/gate/compare.py"):
        a, b = os.path.join(c.tools, rel), os.path.join(snap, rel)
        check(open(a).read() == open(b).read(), f"copy of {rel} differs")
    check(os.access(os.path.join(snap, "scripts/gate/run_suite.sh"), os.X_OK), "exec bit kept")
    # only scripts/gate is copied
    check(sorted(os.listdir(snap)) == ["COMMIT", "scripts"] and os.listdir(os.path.join(snap, "scripts")) == ["gate"],
          f"copy holds {os.listdir(snap)}")
    # a job runs the copy: run the group line's script as Slurm would
    a = group_lines(c, 1)[0]
    i = a.index(c.snap_script(gate, "shard_job.sh"))
    env = dict(SLURM_ARRAY_TASK_ID=1, SLURM_ARRAY_JOB_ID=5, SLURM_CPUS_PER_TASK=2, HOME=os.path.join(c.root, "home"))
    r = c.run(["bash", *a[i:]], **env)
    check(r.returncode == 0 and f"tools {snap} ({head[:8]})" in r.stdout, f"shard from the copy: {r.stdout} {r.stderr}")
    argv = c.argv("run_suite.suite-base-shard1.argv")
    check(argv[argv.index("--durations") + 1] == os.path.join(snap, "scripts", "gate", "durations.json"),
          f"default durations from the copy: {argv}")
    # editing the checkout after the submit does not reach the gate's copy
    rs = os.path.join(c.tools, "scripts", "gate", "run_suite.sh")
    Ctx.write(rs, "#!/bin/bash\nexit 42\n", 0o755)
    check(open(os.path.join(snap, "scripts/gate/run_suite.sh")).read() == FAKE_RUN_SUITE, "copy changed with the checkout")
    # uncommitted and untracked changes under scripts/gate are refused, before anything is made
    r, g = submit(c, gate=os.path.join(c.root, "gs2"))
    check(r.returncode == 2 and "uncommitted changes" in r.stderr and "run_suite.sh" in r.stderr
          and not os.path.exists(g), f"modified file: {r.returncode} {r.stderr}")
    r, g = submit(c, "--test-only", gate=os.path.join(c.root, "gs2"))
    check(r.returncode == 2 and "uncommitted changes" in r.stderr, f"test-only with a modified file: {r.stderr}")
    c.git("checkout", "--", "scripts/gate/run_suite.sh")
    Ctx.write(os.path.join(c.tools, "scripts", "gate", "new.py"), "")
    r, g = submit(c, gate=os.path.join(c.root, "gs3"))
    check(r.returncode == 2 and "new.py" in r.stderr and not os.path.exists(g), f"untracked file: {r.stderr}")
    # changes outside scripts/gate do not matter; a new commit is what the next gate copies
    Ctx.write(os.path.join(c.tools, "elsewhere.txt"), "x")
    new = c.commit_tools("add new.py")
    r, g = submit(c, gate=os.path.join(c.root, "gs4"))
    check(r.returncode == 0 and os.path.exists(os.path.join(c.snap(g), "scripts", "gate", "new.py"))
          and open(os.path.join(c.snap(g), "COMMIT")).read() == new + "\n", f"after commit: {r.stderr}")
    Ctx.write(os.path.join(c.tools, "elsewhere.txt"), "changed")
    r, g = submit(c, gate=os.path.join(c.root, "gs5"))
    check(r.returncode == 0, f"a change outside scripts/gate refused: {r.stderr}")
    check(not os.path.exists(os.path.join(c.snap(g), "elsewhere.txt")), "copied files outside scripts/gate")


def t_collect_pass_and_recollect(c):
    gate = submitted_gate(c, SUITE, SUITE)
    r = collect(c, gate)
    check(r.returncode == 0 and "GATE PASS" in r.stdout, f"{r.returncode} {r.stdout} {r.stderr}")
    check(os.path.exists(os.path.join(gate, "base", "DONE")) and os.path.exists(os.path.join(gate, "cand", "DONE")),
          "merge folders")
    empty = os.path.join(c.root, "empty.tsv")
    Ctx.write(empty, "")
    r = collect(c, gate, "--", "--expect-change", empty)
    check(r.returncode == 0 and "GATE PASS" in r.stdout, f"re-collect with exact rule: {r.stdout} {r.stderr}")


def t_collect_fail(c):
    cand = json.loads(json.dumps(SUITE))
    cand["tests/pytest/test_b.py"]["t1"] = "failed"
    gate = submitted_gate(c, SUITE, cand)
    r = collect(c, gate)
    check(r.returncode == 1 and "GATE FAIL" in r.stdout, f"{r.returncode} {r.stdout}")
    # exact rule: a skipped -> passed change also fails
    cand = json.loads(json.dumps(SUITE))
    cand["tests/pytest/test_c.py"]["t1"] = "passed"
    shutil.rmtree(gate)
    for f in ("sbatch.n", "ids"):
        os.remove(os.path.join(c.fake, f))
    gate = submitted_gate(c, SUITE, cand)
    empty = os.path.join(c.root, "empty.tsv")
    Ctx.write(empty, "")
    r = collect(c, gate, "--", "--expect-change", empty)
    check(r.returncode == 1 and "GATE FAIL" in r.stdout, f"exact rule let a change pass: {r.stdout}")
    r = collect(c, gate)
    check(r.returncode == 0, "default rule should accept skipped -> passed")


def t_collect_one_side(c):
    r, gate = submit(c, sides=("serial=treeA",), shards="1")
    check(r.returncode == 0, r.stderr)
    make_shard(os.path.join(gate, "suite-serial-shard1"), SUITE)
    os.makedirs(os.path.join(gate, "done"))
    Ctx.write(os.path.join(gate, "done", "serial-1"), "rc=0 job=x host=y end=z\n")
    r = collect(c, gate)
    check(r.returncode == 0 and "no comparison" in r.stdout, r.stdout + r.stderr)
    check(len(open(os.path.join(gate, "serial", "status.tsv")).read().splitlines()) == 3, "serial merge")


def t_collect_three_sides(c):
    # a round as one gate: base, cand (3 shards) and serial (1 shard); base is compared with each
    r, gate = submit(c, sides=("base=treeA", "cand=treeB", "serial=treeA@1"), shards="3")
    check(r.returncode == 0, r.stderr)
    serial = json.loads(json.dumps(SUITE))
    os.makedirs(os.path.join(gate, "done"))
    for side, n, outs in (("base", 3, SUITE), ("cand", 3, SUITE), ("serial", 1, serial)):
        for i in range(1, n + 1):
            files = {f: t for k, (f, t) in enumerate(sorted(outs.items())) if k % n == i - 1}
            make_shard(os.path.join(gate, f"suite-{side}-shard{i}"), files)
            Ctx.write(os.path.join(gate, "done", f"{side}-{i}"), "rc=0 job=x host=y end=z\n")
    r = collect(c, gate)
    check(r.returncode == 0 and r.stdout.count("GATE PASS") == 2 and "base vs serial: compare exit 0" in r.stdout,
          f"{r.returncode} {r.stdout} {r.stderr}")
    check(len(open(os.path.join(gate, "serial", "status.tsv")).read().splitlines()) == 3, "serial merge of 1 shard")
    # a change on the third side only fails the collect
    shutil.rmtree(os.path.join(gate, "suite-serial-shard1"))
    serial["tests/pytest/test_b.py"]["t1"] = "failed"
    make_shard(os.path.join(gate, "suite-serial-shard1"), serial)
    r = collect(c, gate)
    check(r.returncode == 1 and "base vs cand: compare exit 0" in r.stdout and "base vs serial: compare exit 1" in r.stdout,
          f"{r.returncode} {r.stdout}")
    # and a change on the middle side fails it even though the last comparison passes
    shutil.rmtree(os.path.join(gate, "suite-serial-shard1"))
    make_shard(os.path.join(gate, "suite-serial-shard1"), SUITE)
    shutil.rmtree(os.path.join(gate, "suite-cand-shard2"))
    make_shard(os.path.join(gate, "suite-cand-shard2"), {"tests/pytest/test_b.py": {"t1": "failed"}})
    r = collect(c, gate)
    check(r.returncode == 1 and "base vs cand: compare exit 1" in r.stdout and "base vs serial: compare exit 0" in r.stdout,
          f"middle side failing: {r.returncode} {r.stdout}")


def t_collect_old_gate_tsv(c):
    # a gate.tsv from before per-side shard counts (side lines of 4 columns) still collects
    gate = submitted_gate(c, SUITE, SUITE)
    t = os.path.join(gate, "gate.tsv")
    lines = open(t).read().splitlines()
    Ctx.write(t, "".join("\t".join(l.split("\t")[:4]) + "\n" if l.startswith("side\t") else l + "\n" for l in lines))
    r = collect(c, gate)
    check(r.returncode == 0 and "GATE PASS" in r.stdout, f"{r.returncode} {r.stdout} {r.stderr}")


# --- setup A: a stored base ------------------------------------------------------

def finish(c, gate, side, shards, outs):
    """Fake the finished shard jobs of one side."""
    os.makedirs(os.path.join(gate, "done"), exist_ok=True)
    for i in range(1, shards + 1):
        files = {f: t for k, (f, t) in enumerate(sorted(outs.items())) if k % shards == i - 1}
        make_shard(os.path.join(gate, f"suite-{side}-shard{i}"), files)
        Ctx.write(os.path.join(gate, "done", f"{side}-{i}"), "rc=0 job=x host=y end=z\n")


def stored_base(c, *opts, name="gb"):
    """A collected one-side base gate (3 shards); returns its merged side folder."""
    r, gate = submit(c, *opts, gate=os.path.join(c.root, name), sides=("base=treeA",))
    check(r.returncode == 0, f"base submit: {r.stderr}")
    finish(c, gate, "base", 3, SUITE)
    r = collect(c, gate)
    check(r.returncode == 0 and "no comparison" in r.stdout, f"base collect: {r.stdout} {r.stderr}")
    return os.path.join(gate, "base")


def n_sbatch(c):
    return int((c.read("sbatch.n") or "0").strip())


def t_base_pass_and_fail(c):
    d = os.path.join(c.root, "d1.json"); Ctx.write(d, '{"a": 1}')
    d2 = os.path.join(c.root, "d2.json"); Ctx.write(d2, '{"a": 1}')   # same content, other path
    base = stored_base(c, "--constraint", "gen5", "--durations", d, "--", "--mb", "100")
    r, gate = submit(c, "--constraint", "gen5", "--durations", d2, "--base", base + "/", "--", "--mb", "100",
                     gate=os.path.join(c.root, "gc"), sides=("cand=treeB",))
    check(r.returncode == 0, f"matching candidate refused: {r.stdout} {r.stderr}")
    check("DIFF" not in r.stdout and "same  constraint" in r.stdout, r.stdout)
    check(f"base\t{base}\n" in open(os.path.join(gate, "gate.tsv")).read(), "gate.tsv records the base")
    finish(c, gate, "cand", 3, SUITE)
    r = collect(c, gate)
    check(r.returncode == 0 and "GATE PASS" in r.stdout and f"compare stored base {base} vs cand" in r.stdout,
          f"{r.returncode} {r.stdout} {r.stderr}")
    check("resources (report only)" in r.stdout, f"no resource report against the stored base: {r.stdout}")
    # a changed outcome fails, also under the exact rule
    cand = json.loads(json.dumps(SUITE)); cand["tests/pytest/test_c.py"]["t1"] = "passed"
    r, gate = submit(c, "--constraint", "gen5", "--durations", d, "--base", base, "--", "--mb", "100",
                     gate=os.path.join(c.root, "gc2"), sides=("cand=treeB",))
    check(r.returncode == 0, r.stderr)
    finish(c, gate, "cand", 3, cand)
    empty = os.path.join(c.root, "empty.tsv"); Ctx.write(empty, "")
    r = collect(c, gate, "--", "--expect-change", empty)
    check(r.returncode == 1 and "GATE FAIL" in r.stdout, f"{r.returncode} {r.stdout}")
    # settings changed after the submit are caught again at collect
    t = os.path.join(gate, "gate.tsv")
    Ctx.write(t, open(t).read().replace("sizes\tcpus=2 ", "sizes\tcpus=4 "))
    r = collect(c, gate)
    check(r.returncode == 2 and "does not match the base" in r.stderr and "DIFF  sizes" in r.stdout,
          f"collect re-check: {r.returncode} {r.stdout} {r.stderr}")


def t_base_mismatches_refused(c):
    base = stored_base(c, "--constraint", "gen5", "--", "--mb", "100")
    other = os.path.join(c.root, "other.json"); Ctx.write(other, "{}")
    cases = [
        ("sizes", ["--cpus", "4", "--constraint", "gen5"], ("cand=treeB",), "3"),
        ("constraint", [], ("cand=treeB",), "3"),
        ("constraint", ["--constraint", "gen6"], ("cand=treeB",), "3"),
        ("durations", ["--constraint", "gen5", "--durations", other], ("cand=treeB",), "3"),
        ("shards", ["--constraint", "gen5"], ("cand=treeB",), "4"),
    ]
    for k, (key, opts, sides, shards) in enumerate(cases):
        before = n_sbatch(c)
        g = os.path.join(c.root, f"m{k}")
        r, _ = submit(c, *opts, "--base", base, "--", "--mb", "100", gate=g, sides=sides, shards=shards)
        check(r.returncode == 2 and f"DIFF  {key}" in r.stdout and "nothing submitted" in r.stderr,
              f"{key} {opts}: {r.returncode} {r.stdout} {r.stderr}")
        check(n_sbatch(c) == before and not os.path.exists(g), f"{key}: submitted or folder left")
    # run_suite options differ
    r, g = submit(c, "--constraint", "gen5", "--base", base, "--", "--mb", "200", gate=os.path.join(c.root, "m5"),
                  sides=("cand=treeB",))
    check(r.returncode == 2 and "DIFF  run_suite" in r.stdout, r.stdout)
    # the tree's pixi.lock differs
    Ctx.write(os.path.join(c.trees["treeB"], "pixi.lock"), "lock v2\n")
    r, g = submit(c, "--constraint", "gen5", "--base", base, "--", "--mb", "100", gate=os.path.join(c.root, "m6"),
                  sides=("cand=treeB",))
    check(r.returncode == 2 and "DIFF  lock" in r.stdout, r.stdout)
    os.remove(os.path.join(c.trees["treeB"], "pixi.lock"))
    # the tools differ (a new commit changing compare.py)
    Ctx.write(os.path.join(c.tools, "scripts", "gate", "compare.py"),
              open(os.path.join(c.tools, "scripts", "gate", "compare.py")).read() + "\n# changed\n")
    c.commit_tools("change compare")
    r, g = submit(c, "--constraint", "gen5", "--base", base, "--", "--mb", "100", gate=os.path.join(c.root, "m7"),
                  sides=("cand=treeB",))
    check(r.returncode == 2 and "DIFF  tools" in r.stdout and "same  sizes" in r.stdout, r.stdout)


def t_base_unusable(c):
    # a base without a constraint cannot serve setup A, even to a candidate without one
    base = stored_base(c, name="gn")
    r, g = submit(c, "--base", base, gate=os.path.join(c.root, "u1"), sides=("cand=treeB",))
    check(r.returncode == 2 and "DIFF  constraint" in r.stdout and "needs a constraint" in r.stdout
          and "same  run_suite" in r.stdout, r.stdout)
    # an uncollected base is refused before anything is made
    r, gb = submit(c, "--constraint", "gen5", gate=os.path.join(c.root, "gu"), sides=("base=treeA",))
    check(r.returncode == 0, r.stderr)
    os.makedirs(os.path.join(gb, "base"))
    r, g = submit(c, "--constraint", "gen5", "--base", os.path.join(gb, "base"), gate=os.path.join(c.root, "u2"),
                  sides=("cand=treeB",))
    check(r.returncode == 2 and "not a collected side" in r.stderr and not os.path.exists(g), r.stderr)
    r, g = submit(c, "--base", os.path.join(c.root, "nowhere"), gate=os.path.join(c.root, "u3"), sides=("cand=treeB",))
    check(r.returncode == 2 and "no folder" in r.stderr, r.stderr)
    # a base from before the tools copy
    base = stored_base(c, "--constraint", "gen5", name="go")
    t = os.path.join(os.path.dirname(base), "gate.tsv")
    Ctx.write(t, "".join(l for l in open(t).read().splitlines(True) if not l.startswith("snapshot\t")))
    r, g = submit(c, "--constraint", "gen5", "--base", base, gate=os.path.join(c.root, "u4"), sides=("cand=treeB",))
    check(r.returncode == 2 and "no tools copy" in r.stderr and not os.path.exists(g), r.stderr)


# --- --wide: an extra shard with more CPUs for files that need them ---------------------

WA, WB = "tests/pytest/test_w1.py", "tests/pytest/test_w2.py"


def t_submit_wide(c):
    r, gate = submit(c, "--wide", WA, "--wide", WB, "--", "--mb", "100", "--split", "tests/pytest/test_s.py=2")
    check(r.returncode == 0, f"submit with --wide failed: {r.stderr}")
    check(r.stdout.split("\n")[:4] == ["base 1001", "base-wide 1002", "cand 1003", "cand-wide 1004"], f"stdout {r.stdout!r}")
    lines = group_lines(c, 1)
    check(len(lines) == 4, f"two lines per side: {lines}")
    sj = c.snap_script(gate, "shard_job.sh")
    for k, (side, tree) in enumerate((("base", "treeA"), ("cand", "treeB"))):
        a, w = lines[2 * k], lines[2 * k + 1]
        i = a.index(sj)
        check(a[i + 1:] == [c.snap(gate), c.trees[tree], gate, side, "3", "--mb", "100", "--split", "tests/pytest/test_s.py=2",
                            "--exclude", WA, "--exclude", WB], f"normal line args {a[i + 1:]}")
        check("--array=1-3" in a and "--cpus-per-task=2" in a, f"normal line {a}")
        for opt in ("--array=4-4", "--cpus-per-task=4", "--mem=12G", "--time=01:30:00", "--export=NONE",
                    f"--output={gate}/logs/{side}-%a.out", f"gate-{side}-wide"):
            check(opt in w, f"wide line lacks {opt}: {w}")
        i = w.index(sj)
        check(w[i + 1:] == [c.snap(gate), c.trees[tree], gate, side, "3", "--wide", "--mb", "100", "--files", WA, WB],
              f"wide line args (no --split) {w[i + 1:]}")
    t = open(os.path.join(gate, "gate.tsv")).read()
    check(f"wide\t4\t{WA} {WB}\n" in t and "jobwide\tbase\t1002\n" in t and "job\tcand\t1003\n" in t
          and "jobwide\tcand\t1004\n" in t, f"gate.tsv {t}")
    r, gate = submit(c, "--wide", WA, "--wide-cpus", "8", "--constraint", "gen5", gate=os.path.join(c.root, "gw2"))
    w = group_lines(c, 2)[1]
    check(r.returncode == 0 and "--cpus-per-task=8" in w and "--constraint=gen5" in w, f"--wide-cpus / constraint: {w}")
    # without --wide: one line per side, no --exclude
    r, gate = submit(c, gate=os.path.join(c.root, "gw3"))
    check(len(group_lines(c, 3)) == 2 and all("--exclude" not in l for l in group_lines(c, 3)), "no wide line by default")
    before = n_sbatch(c)
    for args, why in ((["--wide", WA, "--", "--files", WA], "--files"),
                      (["--wide", WA, "--", "--split", f"{WA}=2"], "also given to --split"),
                      (["--wide", WA, "--wide", WA], "given twice"),
                      (["--wide", WA, "--wide-cpus", "0"], "positive number"),
                      (["--wide", WA, "--", "--exclude", WB], "--exclude")):
        r, g = submit(c, *args, gate=os.path.join(c.root, "gwx"))
        check(r.returncode == 2 and why in r.stderr and not os.path.exists(g), f"--wide refusal ({why}): {r.stderr}")
    check(n_sbatch(c) == before, "a refused --wide submitted")


def t_shard_wide(c):
    gate = os.path.join(c.root, "gate")
    env = dict(SLURM_ARRAY_JOB_ID=90, SLURM_CPUS_PER_TASK=4, HOME=os.path.join(c.root, "home"), SLURM_ARRAY_TASK_ID=4)
    r = c.run(["bash", c.script("shard_job.sh"), c.tools, c.trees["treeA"], gate, "base", "3", "--wide",
               "--mb", "100", "--files", WA, WB], **env)
    check(r.returncode == 0 and "4/3 (wide)" in r.stdout, f"wide shard: {r.stdout} {r.stderr}")
    argv = c.argv("run_suite.suite-base-shard4.argv")
    check(argv == ["--tree", c.trees["treeA"], "--out", os.path.join(gate, "suite-base-shard4"), "--mb", "100",
                   "--files", WA, WB], f"wide run_suite argv (no --shard, no --durations) {argv}")
    check(open(os.path.join(gate, "done", "base-4")).read().startswith("rc=0 job=90_4 "), "wide marker")
    env["SLURM_ARRAY_TASK_ID"] = 3
    r = c.run(["bash", c.script("shard_job.sh"), c.tools, c.trees["treeA"], gate, "base", "3", "--wide"], **env)
    check(r.returncode == 2 and "must be task 4" in r.stderr, f"wide as task 3: {r.stderr}")
    env["SLURM_ARRAY_TASK_ID"] = 4
    r = c.run(["bash", c.script("shard_job.sh"), c.tools, c.trees["treeA"], gate, "base", "3"], **env)
    check(r.returncode == 2 and "outside 1..3" in r.stderr, f"task 4 without --wide: {r.stderr}")


WSUITE = dict(SUITE, **{WA: {"t1": "passed"}, WB: {"t1": "passed", "t2": "passed"}})


def wide_gate(c, cand=None, skip=()):
    r, gate = submit(c, "--wide", WA, "--wide", WB, shards="3")
    check(r.returncode == 0, r.stderr)
    os.makedirs(os.path.join(gate, "done"))
    for side, outs in (("base", WSUITE), ("cand", cand or WSUITE)):
        normal = {f: t for f, t in outs.items() if f not in (WA, WB)}
        for i in range(1, 4):
            if (side, i) in skip:
                continue
            files = {f: t for k, (f, t) in enumerate(sorted(normal.items())) if k % 3 == i - 1}
            make_shard(os.path.join(gate, f"suite-{side}-shard{i}"), files)
            Ctx.write(os.path.join(gate, "done", f"{side}-{i}"), "rc=0 job=x host=y end=z\n")
        if (side, 4) not in skip:
            make_shard(os.path.join(gate, f"suite-{side}-shard4"), {f: outs[f] for f in (WA, WB)})
            Ctx.write(os.path.join(gate, "done", f"{side}-4"), "rc=0 job=x host=y end=z\n")
    return gate


def t_collect_wide(c):
    gate = wide_gate(c)
    r = collect(c, gate)
    check(r.returncode == 0 and "GATE PASS" in r.stdout, f"{r.returncode} {r.stdout} {r.stderr}")
    check(len(open(os.path.join(gate, "base", "status.tsv")).read().splitlines()) == 5, "merge holds the wide files")
    check("wide 1002" in r.stdout, f"resources line names the wide job: {r.stdout}")
    # a regression in a wide file fails the gate
    shutil.rmtree(gate)
    for f in ("sbatch.n", "ids"):
        os.remove(os.path.join(c.fake, f))
    cand = json.loads(json.dumps(WSUITE)); cand[WB]["t2"] = "failed"
    gate = wide_gate(c, cand=cand)
    r = collect(c, gate)
    check(r.returncode == 1 and "GATE FAIL" in r.stdout and "test_w2" in r.stdout, f"{r.returncode} {r.stdout}")
    # a missing wide shard is reported with the wide job's task id; a live wide job blocks
    shutil.rmtree(gate)
    for f in ("sbatch.n", "ids"):
        os.remove(os.path.join(c.fake, f))
    gate = wide_gate(c, skip={("cand", 4)})
    r = collect(c, gate)
    check(r.returncode == 1 and "MISSING: side cand shard 4 (task 1004_4)" in r.stdout, f"{r.stdout}")
    c.write(os.path.join(c.fake, "squeue.out"), "1004\n")
    r = collect(c, gate)
    check(r.returncode == 3 and "cand-wide:1004" in r.stderr, f"live wide job: {r.returncode} {r.stderr}")


def t_base_wide_mismatch(c):
    base = stored_base(c, "--constraint", "gen5")
    r, g = submit(c, "--constraint", "gen5", "--wide", WA, "--base", base, gate=os.path.join(c.root, "bw"),
                  sides=("cand=treeB",))
    check(r.returncode == 2 and "DIFF  wide" in r.stdout and not os.path.exists(g), f"{r.stdout} {r.stderr}")
    r, g = submit(c, "--constraint", "gen5", "--base", base, gate=os.path.join(c.root, "bw2"), sides=("cand=treeB",))
    check(r.returncode == 0 and "same  wide" in r.stdout, f"{r.stdout} {r.stderr}")


def t_compare_resource_skips(c):
    # compare.py lists tests skipped on both sides with a resource message (informational)
    def run_dir(name, msgs):
        d = os.path.join(c.root, name); os.makedirs(d)
        cases = "".join(f"<testcase classname='tests.pytest.test_r' name='{n}' time='0.1'><skipped message='{m}'/></testcase>"
                        for n, m in msgs.items())
        Ctx.write(os.path.join(d, "tests_pytest_test_r.py.xml"), f"<testsuites><testsuite>{cases}</testsuite></testsuites>")
        Ctx.write(os.path.join(d, "status.tsv"), "tests/pytest/test_r.py\t0\tok\n")
        Ctx.write(os.path.join(d, "DONE"), "DONE\n")
        return d
    msgs = {"t_omp": "Need &gt;=4 OMP threads; got 2", "t_dev": "pmap needs &gt;=2 devices; got 1",
            "t_other": "requires network", "t_thread_word": "threadsafe mode off"}
    b, cc = run_dir("rb", msgs), run_dir("rc", msgs)
    r = c.run([sys.executable, os.path.join(c.tools, "scripts", "gate", "compare.py"), b, cc])
    check(r.returncode == 0 and "lack of resources (2)" in r.stdout and "t_omp" in r.stdout and "t_dev" in r.stdout
          and "t_other" not in r.stdout and "t_thread_word" not in r.stdout, r.stdout)
    r = c.run([sys.executable, os.path.join(c.tools, "scripts", "gate", "compare.py"), b, run_dir("rd", {})])
    check("lack of resources" not in r.stdout, f"only tests skipped on BOTH sides: {r.stdout}")


# --- --scale (plan §6 Batch 4) -------------------------------------------------

SA, SB, SCC = "tests/pytest/test_scale_a.py", "tests/pytest/test_scale_b.py", "tests/pytest/test_scale_c.py"


def t_submit_scale(c):
    r, gate = submit(c, "--wide", WA, "--scale", f"2:8G:6000:{SA},{SB}", "--scale", f"1:40G:38000:{SCC}",
                     "--constraint", "gen5", "--", "--mb", "100", "--split", "tests/pytest/test_s.py=2")
    check(r.returncode == 0, f"submit with --scale failed: {r.stderr}")
    want = ["base 1001", "base-wide 1002", "base-scale1 1003", "base-scale2 1004",
            "cand 1005", "cand-wide 1006", "cand-scale1 1007", "cand-scale2 1008"]
    check(r.stdout.split("\n")[:8] == want, f"stdout {r.stdout!r}")
    lines = group_lines(c, 1)
    check(len(lines) == 8, f"four lines per side: {len(lines)}")
    sj = c.snap_script(gate, "shard_job.sh")
    for k, (side, tree) in enumerate((("base", "treeA"), ("cand", "treeB"))):
        a, w, s1, s2 = lines[4 * k:4 * k + 4]
        i = a.index(sj)
        check(a[i + 1:] == [c.snap(gate), c.trees[tree], gate, side, "3", "--mb", "100", "--split", "tests/pytest/test_s.py=2",
                            "--exclude", WA, "--exclude", SA, "--exclude", SB, "--exclude", SCC], f"normal line args {a[i + 1:]}")
        check(w[w.index(sj) + 1:] == [c.snap(gate), c.trees[tree], gate, side, "3", "--wide", "--mb", "100", "--files", WA],
              f"wide line {w}")
        for line, task, cpus, mem, mb, files, j in ((s1, 5, 2, "8G", "6000", [SA, SB], 1), (s2, 6, 1, "40G", "38000", [SCC], 2)):
            for opt in (f"--array={task}-{task}", f"--cpus-per-task={cpus}", f"--mem={mem}", "--time=01:30:00",
                        "--constraint=gen5", "--export=NONE", f"--output={gate}/logs/{side}-%a.out", f"gate-{side}-scale{j}"):
                check(opt in line, f"scale line {j} lacks {opt}: {line}")
            check(line[line.index(sj) + 1:] == [c.snap(gate), c.trees[tree], gate, side, "3", "--scale",
                                                "--mb", "100", "--mb", mb, "--files", *files],
                  f"scale line {j} args (no --split; its --mb last) {line[line.index(sj) + 1:]}")
    t = open(os.path.join(gate, "gate.tsv")).read()
    for row in (f"scale\t1\t2\t8G\t6000\t{SA} {SB}\n", f"scale\t2\t1\t40G\t38000\t{SCC}\n",
                "jobscale\tbase\t1\t1003\n", "jobscale\tbase\t2\t1004\n", "jobscale\tcand\t1\t1007\n",
                "jobscale\tcand\t2\t1008\n", "jobwide\tcand\t1006\n", "job\tcand\t1005\n"):
        check(row in t, f"gate.tsv lacks {row!r}: {t}")
    # without --wide the scale job follows the normal shards directly
    r, gate = submit(c, "--scale", f"2:8G:8192:{SA}", gate=os.path.join(c.root, "gs2"))   # MB = MEM is allowed
    l = group_lines(c, 2)
    check(r.returncode == 0 and len(l) == 4 and "--array=4-4" in l[1] and "gate-base-scale1" in l[1], f"no wide: {l}")
    check(r.stdout.split("\n")[:4] == ["base 1009", "base-scale1 1010", "cand 1011", "cand-scale1 1012"], r.stdout)
    before = n_sbatch(c)
    for args, why in ((["--scale", f"2:8G:6000:{SA}", "--", "--files", SA], "--files"),
                      (["--scale", f"2:8G:6000:{SA}", "--", "--exclude", WB], "--exclude"),
                      (["--scale", f"2:8G:6000:{SA}", "--", "--split", f"{SA}=2"], "also given to --split"),
                      (["--scale", f"2:8G:6000:{SA},{SA}"], "given twice"),
                      (["--scale", f"2:8G:6000:{SA}", "--scale", f"1:4G:3000:{SA}"], "given twice"),
                      (["--wide", SA, "--scale", f"2:8G:6000:{SA}"], "also given to --wide"),
                      (["--scale", f"0:8G:6000:{SA}"], "must be C:MEM:MB"),
                      (["--scale", f"2:8:6000:{SA}"], "must be C:MEM:MB"),
                      (["--scale", f"2:8G:x:{SA}"], "must be C:MEM:MB"),
                      (["--scale", "2:8G:6000:"], "must be C:MEM:MB"),
                      (["--scale", f"2:8G:6000:{SA},"], "empty file name"),
                      (["--scale", f"2:8G:9000:{SA}"], "exceeds the job's memory"),
                      (["--scale", f"2:4000M:4001:{SA}"], "exceeds the job's memory"),
                      (["--scale", "2:8G:6000:tests/pytest/test_*.py"], "only letters"),
                      (["--scale", "2:8G:6000:tests/pytest/a b.py"], "only letters"),
                      (["--scale"], "takes C:MEM:MB")):
        r, g = submit(c, *args, gate=os.path.join(c.root, "gsx"))
        check(r.returncode == 2 and why in r.stderr and not os.path.exists(g), f"--scale refusal ({why}): {args} {r.stderr}")
    check(n_sbatch(c) == before, "a refused --scale submitted")


def t_shard_scale(c):
    gate = os.path.join(c.root, "gate")
    env = dict(SLURM_ARRAY_JOB_ID=91, SLURM_CPUS_PER_TASK=2, HOME=os.path.join(c.root, "home"), SLURM_ARRAY_TASK_ID=5)
    r = c.run(["bash", c.script("shard_job.sh"), c.tools, c.trees["treeA"], gate, "base", "3", "--scale",
               "--mb", "6000", "--files", SA, SB], **env)
    check(r.returncode == 0 and "5/3 (scale)" in r.stdout, f"scale shard: {r.stdout} {r.stderr}")
    argv = c.argv("run_suite.suite-base-shard5.argv")
    check(argv == ["--tree", c.trees["treeA"], "--out", os.path.join(gate, "suite-base-shard5"), "--mb", "6000",
                   "--files", SA, SB], f"scale run_suite argv {argv}")
    e = dict(l.split("=", 1) for l in c.read("run_suite.suite-base-shard5.env").splitlines() if "=" in l)
    check(e.get("PHASIC_SCALE_TESTS") == "1", f"PHASIC_SCALE_TESTS={e.get('PHASIC_SCALE_TESTS')}")
    check(sorted(k for k in e if k.startswith("SLURM_")) == ["SLURM_CPUS_PER_TASK"], "SLURM vars left")
    check(open(os.path.join(gate, "done", "base-5")).read().startswith("rc=0 job=91_5 "), "scale marker")
    env["SLURM_ARRAY_TASK_ID"] = 3
    r = c.run(["bash", c.script("shard_job.sh"), c.tools, c.trees["treeA"], gate, "base", "3", "--scale"], **env)
    check(r.returncode == 2 and "after 3" in r.stderr, f"scale as task 3: {r.stderr}")
    # the normal and wide shards do not set it
    run_shard(c, task="2")
    e = dict(l.split("=", 1) for l in c.read("run_suite.suite-base-shard2.env").splitlines() if "=" in l)
    check("PHASIC_SCALE_TESTS" not in e, "a normal shard sets PHASIC_SCALE_TESTS")


SSUITE = dict(WSUITE, **{SA: {"t1": "passed"}, SB: {"t1": "passed", "t2": "xfailed"}})


def scale_gate(c, cand=None, skip=(), logs=None):
    """A --wide + --scale gate (3 shards, wide = 4, scale = 5) as finished jobs leave it."""
    r, gate = submit(c, "--wide", WA, "--wide", WB, "--scale", f"2:8G:6000:{SA},{SB}", shards="3")
    check(r.returncode == 0, r.stderr)
    os.makedirs(os.path.join(gate, "done"))
    for side, outs in (("base", SSUITE), ("cand", cand or SSUITE)):
        normal = {f: t for f, t in outs.items() if f not in (WA, WB, SA, SB)}
        groups = {i: {f: t for k, (f, t) in enumerate(sorted(normal.items())) if k % 3 == i - 1} for i in (1, 2, 3)}
        groups[4] = {f: outs[f] for f in (WA, WB)}
        groups[5] = {f: outs[f] for f in (SA, SB)}
        for i, files in groups.items():
            if (side, i) in skip:
                continue
            files = {f: {t: ("skipped" if o == "xfailed" else o) for t, o in v.items()} for f, v in files.items()}
            make_shard(os.path.join(gate, f"suite-{side}-shard{i}"), files)
            for f, text in (logs or {}).get(side, {}).items():
                if f in groups[i]:
                    Ctx.write(os.path.join(gate, f"suite-{side}-shard{i}", f.replace("/", "_") + ".log"), text)
            Ctx.write(os.path.join(gate, "done", f"{side}-{i}"), "rc=0 job=x host=y end=z\n")
    return gate


def t_collect_scale(c):
    gate = scale_gate(c, logs={"base": {SA: "x\n[runcap] exit 0, peak RSS 1000 MB, 100s, peak VSZ 2000 MB\n"},
                               "cand": {SA: "x\n[runcap] exit 0, peak RSS 4000 MB, 110s, peak VSZ 5000 MB\n"}})
    r = collect(c, gate)
    check(r.returncode == 0 and "GATE PASS" in r.stdout, f"{r.returncode} {r.stdout} {r.stderr}")
    check(len(open(os.path.join(gate, "cand", "status.tsv")).read().splitlines()) == 7, "merge holds wide and scale files")
    check("wide 1002, scale 1003" in r.stdout, f"resources line names the scale job: {r.stdout}")
    check("peak memory changes (1):" in r.stdout and f"{SA}: peak RSS 1000 -> 4000 MB (+3000 MB)" in r.stdout,
          f"resource report: {r.stdout}")
    # a missing scale shard is reported with the scale job's task id; a live scale job blocks
    shutil.rmtree(gate)
    for f in ("sbatch.n", "ids"):
        os.remove(os.path.join(c.fake, f))
    gate = scale_gate(c, skip={("cand", 5)})
    r = collect(c, gate)
    check(r.returncode == 1 and "MISSING: side cand shard 5 (task 1006_5)" in r.stdout, f"{r.stdout}")
    c.write(os.path.join(c.fake, "squeue.out"), "1006\n")
    r = collect(c, gate)
    check(r.returncode == 3 and "cand-scale1:1006" in r.stderr, f"live scale job: {r.returncode} {r.stderr}")
    # a gate.tsv that names a scale spec but lacks a side's scale id is refused
    os.remove(os.path.join(c.fake, "squeue.out"))
    t = os.path.join(gate, "gate.tsv")
    Ctx.write(t, "".join(l for l in open(t) if not l.startswith("jobscale\tcand")))
    r = collect(c, gate)
    check(r.returncode == 2 and "no scale job 1 id for side cand" in r.stderr, r.stderr)


def t_collect_scale_ran_nothing(c):
    # a scale file whose tests all skipped (env var lost) refuses the gate, on either side
    gate = scale_gate(c)
    st = os.path.join(gate, "suite-cand-shard5", "status.tsv")
    Ctx.write(st, open(st).read().replace(f"{SA}\t0\t1 passed", f"{SA}\t0\t1 skipped in 0.01s"))
    r = collect(c, gate)
    check(r.returncode == 2 and f"SCALE FILE RAN NO TESTS: side cand shard 5: {SA}" in r.stdout
          and not os.path.exists(os.path.join(gate, "cand")), f"{r.returncode} {r.stdout} {r.stderr}")
    Ctx.write(st, open(st).read().replace(f"{SA}\t0\t1 skipped in 0.01s", f"{SA}\t5\tno tests ran in 0.01s"))
    r = collect(c, gate)
    check(r.returncode == 2 and "RAN NO TESTS" in r.stdout, f"no tests ran: {r.stdout}")
    # a crashed scale file is left to compare.py (it is reported there as unusable)
    Ctx.write(st, open(st).read().replace(f"{SA}\t5\tno tests ran in 0.01s", f"{SA}\t137\tKILLED"))
    r = collect(c, gate)
    check("RAN NO TESTS" not in r.stdout and "GATE FAIL" in r.stdout, f"crash: {r.stdout}")


def t_collect_scale_specs(c):
    # two scale specs, no --wide, per-side shard counts: tasks and job ids map per side
    r, gate = submit(c, "--scale", f"2:8G:6000:{SA}", "--scale", f"1:4G:3000:{SB}", sides=("base=treeA@2", "cand=treeB"))
    check(r.returncode == 0, r.stderr)
    check(r.stdout.split("\n")[:6] == ["base 1001", "base-scale1 1002", "base-scale2 1003",
                                       "cand 1004", "cand-scale1 1005", "cand-scale2 1006"], r.stdout)
    lines = group_lines(c, 1)
    check("--array=3-3" in lines[1] and "--array=4-4" in lines[2] and "--array=4-4" in lines[4]
          and "--array=5-5" in lines[5], f"tasks: {[l[0] for l in lines]}")
    outs = {f: t for f, t in SUITE.items()}
    os.makedirs(os.path.join(gate, "done"))
    for side, n in (("base", 2), ("cand", 3)):
        groups = {i: {f: t for k, (f, t) in enumerate(sorted(outs.items())) if k % n == i - 1} for i in range(1, n + 1)}
        groups[n + 1] = {SA: {"t1": "passed"}}
        groups[n + 2] = {SB: {"t1": "passed"}}
        for i, files in groups.items():
            if (side, i) == ("cand", 5):
                continue
            make_shard(os.path.join(gate, f"suite-{side}-shard{i}"), files)
            Ctx.write(os.path.join(gate, "done", f"{side}-{i}"), "rc=0 job=x host=y end=z\n")
    r = collect(c, gate)
    check(r.returncode == 1 and "MISSING: side cand shard 5 (task 1006_5)" in r.stdout
          and "MISSING: side base" not in r.stdout, r.stdout)
    make_shard(os.path.join(gate, "suite-cand-shard5"), {SB: {"t1": "passed"}})
    Ctx.write(os.path.join(gate, "done", "cand-5"), "rc=0 job=x host=y end=z\n")
    c.write(os.path.join(c.fake, "squeue.out"), "1003\n")
    r = collect(c, gate)
    check(r.returncode == 3 and "base-scale2:1003" in r.stderr, f"live: {r.stderr}")
    os.remove(os.path.join(c.fake, "squeue.out"))
    r = collect(c, gate)
    check(r.returncode == 0 and "GATE PASS" in r.stdout and "scale 1002,1003" in r.stdout
          and "scale 1005,1006" in r.stdout, f"{r.returncode} {r.stdout} {r.stderr}")
    check(len(open(os.path.join(gate, "base", "status.tsv")).read().splitlines()) == 5, "merge holds both scale files")


def t_base_scale_mismatch(c):
    r, bg = submit(c, "--constraint", "gen5", "--scale", f"2:8G:6000:{SA}", gate=os.path.join(c.root, "gb"),
                   sides=("base=treeA",))
    check(r.returncode == 0, f"base submit: {r.stderr}")
    finish(c, bg, "base", 3, SUITE)
    make_shard(os.path.join(bg, "suite-base-shard4"), {SA: {"t1": "passed"}})
    Ctx.write(os.path.join(bg, "done", "base-4"), "rc=0 job=x host=y end=z\n")
    r = collect(c, bg)
    check(r.returncode == 0 and "no comparison" in r.stdout, f"base collect: {r.stdout} {r.stderr}")
    base = os.path.join(bg, "base")
    r, g = submit(c, "--constraint", "gen5", "--base", base, gate=os.path.join(c.root, "bs"), sides=("cand=treeB",))
    check(r.returncode == 2 and "DIFF  scale" in r.stdout and not os.path.exists(g), f"{r.stdout} {r.stderr}")
    r, g = submit(c, "--constraint", "gen5", "--scale", f"2:16G:6000:{SA}", "--base", base,
                  gate=os.path.join(c.root, "bs2"), sides=("cand=treeB",))
    check(r.returncode == 2 and "DIFF  scale" in r.stdout, f"other memory: {r.stdout}")
    r, g = submit(c, "--constraint", "gen5", "--scale", f"2:8G:6000:{SA}", "--base", base,
                  gate=os.path.join(c.root, "bs3"), sides=("cand=treeB",))
    check(r.returncode == 0 and "same  scale" in r.stdout, f"{r.stdout} {r.stderr}")


def t_collect_no_resources(c):
    # a tools copy without resources.py: the comparison still runs, with a note, same exit code
    gate = submitted_gate(c, SUITE, SUITE)
    os.remove(os.path.join(c.snap(gate), "scripts", "gate", "resources.py"))
    r = collect(c, gate)
    check(r.returncode == 0 and "GATE PASS" in r.stdout and "no resources.py in the tools" in r.stdout, r.stdout)


def t_resources(c):
    def run_dir(name, logs):
        d = os.path.join(c.root, name); os.makedirs(d)
        Ctx.write(os.path.join(d, "status.tsv"), "".join(f"{f}\t0\tok\n" for f in logs))
        for f, text in logs.items():
            if text is not None:
                Ctx.write(os.path.join(d, f.replace("/", "_") + ".log"), text)
        return d
    L = "[runcap] exit {rc}, peak RSS {mb} MB, {s}s, peak VSZ 1 MB\n"
    b = run_dir("rb", {"t/a.py": L.format(rc=0, mb=1000, s=100), "t/b.py": L.format(rc=0, mb=10000, s=100),
                       "t/c.py": L.format(rc=0, mb=100, s=10) + "x\n" + L.format(rc=0, mb=300, s=20),
                       "t/d.py": "no line\n", "t/e.py": L.format(rc=0, mb=5000, s=500),
                       "t/f.py": L.format(rc=0, mb=10000, s=1000)})
    cd = run_dir("rc", {"t/a.py": L.format(rc=0, mb=1250, s=140), "t/b.py": L.format(rc=0, mb=13000, s=400),
                        "t/c.py": L.format(rc=0, mb=900, s=10) + L.format(rc=0, mb=100, s=20),
                        "t/d.py": L.format(rc=0, mb=5, s=1), "t/e.py": "[runcap] KILLED: rss 9000 MB > 8000 MB\n",
                        "t/f.py": L.format(rc=0, mb=10450, s=1400), "t/g.py": L.format(rc=0, mb=1, s=1)})
    r = c.run([sys.executable, os.path.join(c.tools, "scripts", "gate", "resources.py"), b, cd])
    o = r.stdout
    check(r.returncode == 0, f"exit {r.returncode}")
    check("peak memory changes (2):" in o and "t/b.py: peak RSS 10000 -> 13000 MB (+3000 MB)" in o
          and "t/c.py: peak RSS 300 -> 900 MB (+600 MB)" in o and "t/a.py: peak RSS" not in o
          and "t/f.py: peak RSS" not in o, f"memory (t/a: +250 MB is under 300 MB; t/f: +450 MB is under 5% of 10000): {o}")
    check(o.index("t/b.py: peak RSS") < o.index("t/c.py: peak RSS"), "largest change first")
    check("time changes (1):" in o and "t/b.py: 100 -> 400 s (+300 s)" in o and "t/f.py: 1000" not in o,
          f"time (t/f: +400 s is under 50% of 1000): {o}")
    check("t/d.py: no runcap line in base" in o and "t/e.py: KILLED in candidate (rss 9000 MB > 8000 MB)" in o
          and "t/g.py: only in candidate" in o, f"notes: {o}")
    check("t/e.py: peak RSS" not in o and "t/e.py: 500" not in o, f"a killed file is not compared: {o}")
    check("max(300 MB, 0.05 x base)" in o, f"default memory thresholds: {o}")
    r = c.run([sys.executable, os.path.join(c.tools, "scripts", "gate", "resources.py"), b, cd, "--mb-abs", "5000"])
    check("peak memory changes (0):" in r.stdout, f"--mb-abs: {r.stdout}")
    r = c.run([sys.executable, os.path.join(c.tools, "scripts", "gate", "resources.py"), b, os.path.join(c.root, "none")])
    check(r.returncode == 2 and "no status.tsv" in r.stderr, f"unreadable: {r.returncode} {r.stderr}")


CASES = [v for k, v in sorted(globals().items()) if k.startswith("t_")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    only = set(a.only.split(",")) if a.only else None
    failed = 0
    for f in CASES:
        name = f.__name__[2:]
        if only and name not in only:
            continue
        c = Ctx(a.keep)
        try:
            f(c)
            print(f"PASS {name}")
        except Exception as e:
            failed += 1
            print(f"FAIL {name}: {e}")
            if not isinstance(e, AssertionError):
                traceback.print_exc()
        finally:
            c.close()
    print(f"{'ALL PASS' if not failed else f'{failed} FAILED'} ({GATE_DIR})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
