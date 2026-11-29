#!/usr/bin/env python3
"""Notebook execute-smoke (phase 0a, plan §2.2, §11.9; decision D-4).

usage: nbsmoke.py --out DIR --env PYTHON [--baseline-env PYTHON]
                  [--src ROOT] [--notebooks FILE|all] [--skip FILE]
                  [--cell-timeout 1800] [--nb-timeout 7200] [--mb 8000]

- --src ROOT: where the NOTEBOOK FILES come from (a worktree, or the user's
  main checkout). Nothing is ever written under ROOT.
- --env PYTHON: interpreter of the environment whose phasic is under test.
  --baseline-env PYTHON: the same notebooks are rerun with that library
  (master's, from a master build in a detached worktree); only cells failing
  with the candidate but not with the baseline (same exception type and first
  message line) are reported as NEW.
- --notebooks: a file listing notebooks (relative to docs/pages or to ROOT),
  or `all` = every tracked notebook (git ls-files ':(glob)docs/pages/**/*.ipynb').
- --skip: notebooks not run, e.g. those needing the network
  (default scripts/nbsmoke_skip.txt).
- Each notebook and library gets FRESH copies in a temporary directory: the
  notebook's parent directory (for a notebook directly in docs/pages only it
  and its sibling files), with cwd inside the copy; a throwaway HOME,
  PHASIC_CACHE_DIR and Jupyter/IPython directories; and a temporary kernelspec
  pinned to that library's interpreter. Each run is wrapped in its own
  runcap.py (descendant-tree watchdog: kernels are measured and killed).
- Output DIR (must not lie inside a linked worktree; replaced only if it
  carries the marker .nbsmoke_out): results/<slug>/{candidate,baseline}.json
  and report.tsv / report.txt. Exit 1 if any NEW failure (or, without a
  baseline, any failure), else 0.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RUNCAP = os.path.join(HERE, "gate", "runcap.py")
EXEC = os.path.join(HERE, "nbsmoke_exec.py")


def slug(rel):
    base = re.sub(r"[^A-Za-z0-9._-]", "-", rel)[-80:].strip("-")
    return f"{base}-{zlib.crc32(rel.encode()) & 0xffffffff:08x}"


def read_list(path):
    if not path or not os.path.exists(path):
        return []
    with open(path) as fh:
        return [l.strip() for l in fh if l.strip() and not l.lstrip().startswith("#")]


def linked_worktrees():
    out = subprocess.run(["git", "-C", REPO, "worktree", "list", "--porcelain"],
                         capture_output=True, text=True, check=True).stdout
    wts = [l[len("worktree "):] for l in out.splitlines() if l.startswith("worktree ")]
    return [os.path.realpath(w) for w in wts[1:]]


def notebooks(src, spec):
    pages = os.path.join(src, "docs", "pages")
    if spec == "all":
        out = subprocess.run(["git", "-C", src, "ls-files", "--", ":(glob)docs/pages/**/*.ipynb"],
                             capture_output=True, text=True, check=True).stdout
        return sorted(os.path.relpath(os.path.join(src, l), pages) for l in out.splitlines() if l)
    rels = []
    for l in read_list(spec):
        p = l[len("docs/pages/"):] if l.startswith("docs/pages/") else l
        rels.append(p)
    return rels


def copy_for(src, rel, work):
    pages = os.path.join(src, "docs", "pages")
    nb = os.path.join(pages, rel)
    parent = os.path.dirname(nb)
    if os.path.realpath(parent) == os.path.realpath(pages):
        os.makedirs(work)
        for name in os.listdir(parent):
            p = os.path.join(parent, name)
            if os.path.isfile(p):
                shutil.copy2(p, work)
        return os.path.join(work, os.path.basename(nb))
    shutil.copytree(parent, work, ignore=shutil.ignore_patterns(".ipynb_checkpoints", "__pycache__"))
    return os.path.join(work, os.path.basename(nb))


def run_one(py, src, rel, args, label):
    tmp = tempfile.mkdtemp(prefix="nbsmoke_")
    try:
        home, kdir = os.path.join(tmp, "home"), os.path.join(tmp, "jupyter_data", "kernels", "nbsmoke")
        os.makedirs(home)
        os.makedirs(kdir)
        with open(os.path.join(kdir, "kernel.json"), "w") as fh:
            json.dump({"argv": [py, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                       "display_name": "nbsmoke", "language": "python"}, fh)
        nbcopy = copy_for(src, rel, os.path.join(tmp, "work"))
        result = os.path.join(tmp, "result.json")
        env = dict(os.environ, HOME=home,
                   JUPYTER_DATA_DIR=os.path.join(tmp, "jupyter_data"),
                   JUPYTER_PATH=os.path.join(tmp, "jupyter_data"),
                   JUPYTER_CONFIG_DIR=os.path.join(tmp, "jupyter_config"),
                   JUPYTER_RUNTIME_DIR=os.path.join(tmp, "runtime"),
                   IPYTHONDIR=os.path.join(tmp, "ipython"),
                   PHASIC_CACHE_DIR=os.path.join(tmp, "phasic_cache"),
                   MPLBACKEND="Agg")
        p = subprocess.run([sys.executable, RUNCAP, "--mb", str(args.mb), "--timeout", str(args.nb_timeout),
                            "--", py, EXEC, nbcopy, "--kernel-name", "nbsmoke",
                            "--cell-timeout", str(args.cell_timeout), "--result", result],
                           cwd=os.path.dirname(nbcopy), env=env, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True)
        data = {"cells": [], "complete": False}
        if os.path.exists(result):
            with open(result) as fh:
                data = json.load(fh)
        data["rc"] = p.returncode
        data["killed"] = "[runcap] KILLED" in p.stderr
        data["stderr_tail"] = p.stderr[-2000:]
        return data
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def compare(cand, base):
    """Return (verdict, lines)."""
    lines = []
    if cand.get("killed") or not cand.get("complete"):
        lines.append(f"candidate {'killed' if cand.get('killed') else 'incomplete'} (rc {cand.get('rc')})")
        if base is not None and (base.get("killed") or not base.get("complete")):
            return "also-baseline", lines + ["baseline also killed/incomplete"]
        return "new", lines
    bad = [c for c in cand["cells"] if c["status"] in ("error", "timeout")]
    if not bad:
        return "ok", lines
    bmap = {c["key"]: c for c in (base or {}).get("cells", [])}
    verdict = "also-baseline" if base is not None else "failed"
    for c in bad:
        b = bmap.get(c["key"])
        same = b is not None and b["status"] == c["status"] and b.get("ename") == c.get("ename") \
            and b.get("evalue") == c.get("evalue")
        tag = "also with the baseline library" if same else ("NEW" if base is not None else "failed")
        if base is not None and not same:
            verdict = "new"
        lines.append(f"cell {c['index']} [{c['key']}] {c['status']} {c.get('ename') or ''}: "
                     f"{(c.get('evalue') or '')[:160]}  -> {tag}")
    lines.append(f"unverified cells after the first failure: {cand.get('unverified', 0)}")
    return verdict, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--env", required=True)
    ap.add_argument("--baseline-env")
    ap.add_argument("--src", default=REPO)
    ap.add_argument("--notebooks", default="all")
    ap.add_argument("--skip", default=os.path.join(HERE, "nbsmoke_skip.txt"))
    ap.add_argument("--cell-timeout", type=int, default=1800)
    ap.add_argument("--nb-timeout", type=int, default=7200)
    ap.add_argument("--mb", type=int, default=8000)
    args = ap.parse_args()

    out = os.path.realpath(args.out)
    for wt in linked_worktrees():
        if (out + "/").startswith(wt + "/"):
            sys.exit(f"nbsmoke: refusing --out inside the linked worktree {wt}")
    src_real = os.path.realpath(args.src)
    if (out + "/").startswith(src_real + "/"):
        sys.exit("nbsmoke: --out must not lie under --src (nothing is written under --src)")
    if os.path.exists(out):
        if not os.path.exists(os.path.join(out, ".nbsmoke_out")):
            sys.exit(f"nbsmoke: {out} exists without the marker; refusing to delete it")
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "results"))
    open(os.path.join(out, ".nbsmoke_out"), "w").close()

    skip = {s[len("docs/pages/"):] if s.startswith("docs/pages/") else s for s in read_list(args.skip)}
    rows, report, any_bad = [], [], False
    for rel in notebooks(args.src, args.notebooks):
        if rel in skip:
            rows.append((rel, "skipped", ""))
            report.append(f"== {rel}: skipped (skip list)")
            continue
        d = os.path.join(out, "results", slug(rel))
        os.makedirs(d)
        cand = run_one(args.env, args.src, rel, args, "candidate")
        with open(os.path.join(d, "candidate.json"), "w") as fh:
            json.dump(cand, fh, indent=1)
        base = None
        if args.baseline_env:
            base = run_one(args.baseline_env, args.src, rel, args, "baseline")
            with open(os.path.join(d, "baseline.json"), "w") as fh:
                json.dump(base, fh, indent=1)
        verdict, lines = compare(cand, base)
        any_bad |= verdict in ("new", "failed")
        rows.append((rel, verdict, str(cand.get("unverified", 0))))
        report.append(f"== {rel}: {verdict}")
        report.extend("   " + l for l in lines)
        print(f"{rel}: {verdict}", flush=True)
    with open(os.path.join(out, "report.tsv"), "w") as fh:
        for r in rows:
            fh.write("\t".join(r) + "\n")
    with open(os.path.join(out, "report.txt"), "w") as fh:
        fh.write("\n".join(report) + "\n")
    open(os.path.join(out, "DONE"), "w").close()
    sys.exit(1 if any_bad else 0)


if __name__ == "__main__":
    main()
