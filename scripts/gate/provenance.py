#!/usr/bin/env python3
"""Provenance record for a gate output directory (gate hardening Batch 1,
OI-137 (8); plans-and-findings/gate-hardening-plan.md §5).

usage: provenance.py --tree DIR --label start|end|rerun [--against FILE] [--files F ...]

Prints one record to stdout; run_suite.sh writes it to $OUT/source.txt at the
start and appends one at the end, rerun.sh appends one per call:

  record: <label> <UTC time>
  files: <the rerun files>                          (rerun only)
  tree: <the tested tree>
  commit: <git rev-parse HEAD>
  branch: <branch, or "(detached)">
  tree-diff: sha256:<16 hex> clean | dirty (<N> changed path(s), <M> untracked file(s) under tests/ scripts/)
  installed: <path> sha256:<16 hex> (<K> files)
  phasic-source-dir: <$PHASIC_SOURCE_DIR, or "unset">        (phase 0c)
  compilers: cc=<path|not-found> g++=<path|not-found>        (phase 0c)
  changed since start: <fields> | unchanged since start      (with --against)

tree-diff hashes `git diff HEAD --binary` plus the names and contents of the
untracked files under tests/ and scripts/. installed hashes the package the
tests import (the pixi env's site-packages/phasic, located with `pixi run
python` and importlib's find_spec, which does not import it): every file but
__pycache__/ and *.pyc, which a test run itself writes. The source tree is not
what the tests import (CLAUDE.md: the package is installed as a copy).
Never fails: a field that cannot be determined reads "unknown (<reason>)".
"""
import argparse
import datetime
import hashlib
import os
import shutil
import subprocess

FIELDS = ("commit", "branch", "tree-diff", "installed", "phasic-source-dir", "compilers")
FIND_SPEC = ("import importlib.util as u; s = u.find_spec('phasic'); "
             "print(s.submodule_search_locations[0] if s and s.submodule_search_locations else '')")


def git(tree, *args, text=True):
    return subprocess.run(["git", "-C", tree, *args], capture_output=True, text=text, check=True,
                          env=dict(os.environ, LC_ALL="C")).stdout


def commit_branch(tree):
    try:
        commit = git(tree, "rev-parse", "HEAD").strip()
    except Exception as e:  # noqa: BLE001 -- a record must never fail the gate
        return f"unknown ({e.__class__.__name__})", "unknown"
    try:
        branch = git(tree, "symbolic-ref", "--short", "-q", "HEAD").strip() or "(detached)"
    except subprocess.CalledProcessError:
        branch = "(detached)"
    return commit, branch


def tree_diff(tree):
    try:
        diff = git(tree, "diff", "HEAD", "--binary", "--no-color", "--no-ext-diff", text=False)
        names = [l for l in git(tree, "diff", "HEAD", "--name-only").splitlines() if l]
        untracked = sorted(l for l in git(tree, "ls-files", "--others", "--exclude-standard", "--",
                                          "tests", "scripts").splitlines() if l)
    except Exception as e:  # noqa: BLE001
        return f"unknown ({e.__class__.__name__})"
    h = hashlib.sha256(diff)
    for u in untracked:
        h.update(b"\0untracked\0" + u.encode() + b"\0")
        try:
            with open(os.path.join(tree, u), "rb") as fh:
                h.update(fh.read())
        except OSError:
            h.update(b"<unreadable>")
    state = ("clean" if not diff and not untracked else
             f"dirty ({len(names)} changed path(s), {len(untracked)} untracked file(s) under tests/ scripts/)")
    return f"sha256:{h.hexdigest()[:16]} {state}"


def installed(tree):
    try:
        p = subprocess.run(["pixi", "run", "python", "-c", FIND_SPEC], cwd=tree, capture_output=True,
                           text=True, timeout=300)
    except Exception as e:  # noqa: BLE001
        return f"unknown ({e.__class__.__name__}: {e})"
    lines = [l for l in p.stdout.splitlines() if l.strip()]
    if p.returncode != 0 or not lines:
        return f"unknown (pixi run python exit {p.returncode}, no package path)"
    path = lines[-1].strip()
    if not os.path.isdir(path):
        return f"unknown (not a directory: {path})"
    h = hashlib.sha256()
    n = 0
    for root, dirs, files in os.walk(path):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for f in sorted(files):
            if f.endswith(".pyc"):
                continue
            full = os.path.join(root, f)
            h.update(b"\0file\0" + os.path.relpath(full, path).encode() + b"\0")
            try:
                with open(full, "rb") as fh:
                    for chunk in iter(lambda: fh.read(1 << 20), b""):
                        h.update(chunk)
            except OSError:
                h.update(b"<unreadable>")
            n += 1
    return f"{path} sha256:{h.hexdigest()[:16]} ({n} files)"


def source_dir():
    """The PHASIC_SOURCE_DIR the record's process sees (phase 0c, Batch 0.0):
    the JIT compiles from it when set, so it is part of what was tested."""
    v = os.environ.get("PHASIC_SOURCE_DIR")
    return v if v else "unset"


def compilers():
    """The C and C++ compilers the JIT would resolve on PATH (phase 0c)."""
    return " ".join(f"{name}={shutil.which(name) or 'not-found'}" for name in ("cc", "g++"))


def start_fields(path):
    """Fields of the last 'record: start' block in a source.txt."""
    out, cur = None, None
    try:
        with open(path) as fh:
            for line in fh:
                line = line.rstrip("\n")
                if line.startswith("record: "):
                    cur = {} if line.startswith("record: start") else None
                    if cur is not None:
                        out = cur
                elif cur is not None and ": " in line:
                    k, v = line.split(": ", 1)
                    cur[k] = v
    except OSError:
        return None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--label", required=True, choices=("start", "end", "rerun"))
    ap.add_argument("--against")
    ap.add_argument("--files", nargs="*")
    a = ap.parse_args()
    # read --against before printing: the caller appends stdout to that same file
    st = start_fields(a.against) if a.against else None
    now =datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    commit, branch = commit_branch(a.tree)
    rec = {"commit": commit, "branch": branch, "tree-diff": tree_diff(a.tree), "installed": installed(a.tree),
           "phasic-source-dir": source_dir(), "compilers": compilers()}
    print(f"record: {a.label} {now}")
    if a.files:
        print("files: " + " ".join(a.files))
    print(f"tree: {a.tree}")
    for k in FIELDS:
        print(f"{k}: {rec[k]}")
    if a.against:
        if st is None:
            print("changed since start: unknown (no start record)")
        else:
            changed = [k for k in FIELDS if st.get(k) != rec[k]]
            print("changed since start: " + ", ".join(changed) if changed else "unchanged since start")


if __name__ == "__main__":
    main()
