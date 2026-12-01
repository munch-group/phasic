#!/usr/bin/env python3
"""Self-test of nbsmoke.py (phase 0a plan §5 Batch 1 nbsmoke gate, §11.9).

usage: nbsmoke_selftest.py --env PYTHON

Builds a throwaway source tree of small notebooks (nothing under docs/ is
used) and runs nbsmoke.py with --env PYTHON as the candidate library and a
shim interpreter (PYTHON with NBSMOKE_SELFTEST_BASELINE=1) as the baseline.
PYTHON's environment needs nbformat, nbclient, nbconvert and ipykernel.
Checks: passing notebook (reading a file next to it); candidate-only failure
-> NEW; failure on both sides with the same message -> also with the baseline,
with the unverified-cell count; per-cell timeout; a kernel over the memory cap
killed; skip-execution tag honoured; network skip list; a docs/pages-root
notebook copies its sibling files; source-hash keys for a notebook without ids
and an inserted cell reported as new; the user's ~/.phasic_cache untouched;
nothing written under --src. Exit 1 on any failed check.
"""
import argparse
import json
import os
import stat
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nbsmoke  # noqa: E402

FAILS = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + (f"  [{detail}]" if detail and not cond else ""))
    if not cond:
        FAILS.append(name)


def nb(cells, ids=True):
    out = []
    for i, c in enumerate(cells):
        src, tags = (c, []) if isinstance(c, str) else c
        cell = {"cell_type": "code", "metadata": {"tags": tags}, "source": src,
                "outputs": [], "execution_count": None}
        if ids:
            cell["id"] = f"c{i}"
        out.append(cell)
    return {"cells": out, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3",
                                                       "language": "python"}},
            "nbformat": 4, "nbformat_minor": 5 if ids else 4}


def snapshot(root):
    snap = {}
    if not os.path.exists(root):
        return snap
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            try:
                st = os.stat(p)
                snap[p] = (st.st_size, st.st_mtime_ns)
            except OSError:
                pass
    return snap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", required=True)
    a = ap.parse_args()
    tmp = tempfile.mkdtemp(prefix="nbsmoke_selftest_")
    src = os.path.join(tmp, "src")
    sec = os.path.join(src, "docs", "pages", "sec")
    os.makedirs(sec)
    real_home = os.path.expanduser("~")
    with open(os.path.join(sec, "data.txt"), "w") as fh:
        fh.write("42\n")
    with open(os.path.join(src, "docs", "pages", "rootdata.txt"), "w") as fh:
        fh.write("7\n")
    books = {
        "sec/ok.ipynb": nb([
            "assert open('data.txt').read().strip() == '42'",
            f"import os\nassert os.environ['HOME'] != {real_home!r}\n"
            "assert 'nbsmoke_' in os.environ['PHASIC_CACHE_DIR']",
            ("raise RuntimeError('skip-execution cell must not run')", ["skip-execution"]),
        ]),
        "sec/newfail.ipynb": nb([
            "import os\nassert os.environ.get('NBSMOKE_SELFTEST_BASELINE') == '1', 'candidate-only failure'"]),
        "sec/bothfail.ipynb": nb(["raise ValueError('pre-existing failure')", "x = 1"]),
        "sec/timeout.ipynb": nb(["import time\ntime.sleep(60)"]),
        "sec/alloc.ipynb": nb(["b = bytearray(1500 * 2**20)\nb[::4096] = b'x' * len(b[::4096])\n"
                               "import time\ntime.sleep(30)"]),
        "sec/noids.ipynb": nb(["y = 2", "assert y == 2"], ids=False),
        "sec/net.ipynb": nb(["raise RuntimeError('network notebook must be skipped')"]),
        "root.ipynb": nb(["assert open('rootdata.txt').read().strip() == '7'"]),
    }
    for rel, content in books.items():
        with open(os.path.join(src, "docs", "pages", rel), "w") as fh:
            json.dump(content, fh)
    lst = os.path.join(tmp, "list.txt")
    with open(lst, "w") as fh:
        fh.write("\n".join(books) + "\n")
    skip = os.path.join(tmp, "skip.txt")
    with open(skip, "w") as fh:
        fh.write("sec/net.ipynb\n")
    shim = os.path.join(tmp, "baseline_python")
    with open(shim, "w") as fh:
        fh.write(f"#!/bin/bash\nexport NBSMOKE_SELFTEST_BASELINE=1\nexec {a.env} \"$@\"\n")
    os.chmod(shim, os.stat(shim).st_mode | stat.S_IEXEC)

    cache = os.path.join(real_home, ".phasic_cache")
    before_cache, before_src = snapshot(cache), snapshot(src)
    out = os.path.join(tmp, "out")
    p = subprocess.run([sys.executable, os.path.join(HERE, "nbsmoke.py"), "--out", out, "--env", a.env,
                        "--baseline-env", shim, "--src", src, "--notebooks", lst, "--skip", skip,
                        "--cell-timeout", "8", "--nb-timeout", "300", "--mb", "1000"],
                       capture_output=True, text=True)
    report = dict(l.split("\t")[:2] for l in open(os.path.join(out, "report.tsv")).read().splitlines())
    text = open(os.path.join(out, "report.txt")).read()
    print(text)
    check("nbsmoke exits 1 because of the NEW failure", p.returncode == 1, p.stderr[-300:])
    check("passing notebook reading a sibling file: ok", report.get("sec/ok.ipynb") == "ok")
    check("skip-execution cell not run (ok notebook stays ok)", report.get("sec/ok.ipynb") == "ok")
    check("candidate-only failure reported as NEW", report.get("sec/newfail.ipynb") == "new"
          and "-> NEW" in text)
    check("failure on both sides reported as also with the baseline",
          report.get("sec/bothfail.ipynb") == "also-baseline" and "also with the baseline library" in text)
    check("unverified cells counted after the first failure",
          "unverified cells after the first failure: 1" in text)
    check("per-cell timeout reported", "timeout" in text and report.get("sec/timeout.ipynb") == "also-baseline")
    check("kernel over the memory cap killed", report.get("sec/alloc.ipynb") == "also-baseline"
          and "candidate killed" in text)
    check("network notebook skipped", report.get("sec/net.ipynb") == "skipped")
    check("docs/pages-root notebook copies its sibling files", report.get("root.ipynb") == "ok")
    noids = [d for d in os.listdir(os.path.join(out, "results")) if "noids" in d][0]
    cj = json.load(open(os.path.join(out, "results", noids, "candidate.json")))
    bj = json.load(open(os.path.join(out, "results", noids, "baseline.json")))
    ck, bk = [c["key"] for c in cj["cells"]], [c["key"] for c in bj["cells"]]
    check("notebook without ids gets stable source-hash keys",
          ck == bk and all(k.startswith("sha:") for k in ck), f"{ck} {bk}")
    cand = {"complete": True, "unverified": 0, "cells": [
        {"key": ck[0], "index": 0, "status": "ok", "ename": None, "evalue": None},
        {"key": "sha:inserted0000", "index": 1, "status": "error", "ename": "E", "evalue": "boom"},
        {"key": ck[1], "index": 2, "status": "ok", "ename": None, "evalue": None}]}
    verdict, lines = nbsmoke.compare(cand, bj)
    check("a cell inserted into the candidate is reported as new, not a shifted index",
          verdict == "new" and any("sha:inserted0000" in l and "NEW" in l for l in lines), str(lines))
    check("the user's ~/.phasic_cache is untouched", snapshot(cache) == before_cache)
    check("nothing written under --src", snapshot(src) == before_src)
    print(f"\n{len(FAILS)} failed check(s)" + (": " + ", ".join(FAILS) if FAILS else ""))
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
