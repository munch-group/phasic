"""Phase 0c Batch 0.3 (ii): compare two Plan A grid runs (scripts/gate/
plan_a_grid.py output directories) cell by cell and list every changed
cell. Refuses (exit 2) unless each directory's grid_provenance.txt names the
expected worktree (in phasic.__file__ and tree:) and the expected
PHASIC_SOURCE_DIR value, and both have the same row set.
usage: compare_grid.py BASE_DIR BASE_WT BASE_SRC TIP_DIR TIP_WT TIP_SRC
(SRC is a path or `unset`). Exit 0 when no cell changed, 1 when some did."""
import json
import os
import sys

FILES = ("g1_refusal_grid.jsonl", "g2_refusal_joint.jsonl")
KEY = ("kind", "mode", "site", "slot")


def check_prov(d, wt, src):
    prov = open(os.path.join(d, "grid_provenance.txt")).read().splitlines()
    get = {ln.split(":", 1)[0].strip(): ln.split(":", 1)[1].strip() for ln in prov if ":" in ln}
    errs = []
    if not get.get("phasic.__file__", "").startswith(wt.rstrip("/") + "/"):
        errs.append(f"phasic.__file__ {get.get('phasic.__file__')!r} not under {wt}")
    if get.get("tree") != wt.rstrip("/"):
        errs.append(f"tree {get.get('tree')!r} != {wt}")
    if get.get("PHASIC_SOURCE_DIR (cells)") != src:
        errs.append(f"PHASIC_SOURCE_DIR (cells) {get.get('PHASIC_SOURCE_DIR (cells)')!r} != {src!r}")
    if get.get("phasic-source-dir") != src:
        errs.append(f"provenance phasic-source-dir {get.get('phasic-source-dir')!r} != {src!r}")
    return errs, get


def rows(d, f):
    out = {}
    for ln in open(os.path.join(d, f)):
        r = json.loads(ln)
        k = (f,) + tuple(str(r[x]) for x in KEY)
        if k in out:
            raise SystemExit(f"duplicate row {k} in {d}")
        out[k] = r
    return out


bd, bwt, bsrc, td, twt, tsrc = sys.argv[1:7]
errs = []
for d, wt, src in ((bd, bwt, bsrc), (td, twt, tsrc)):
    e, get = check_prov(d, wt, src)
    errs += [f"{d}: {x}" for x in e]
    print(f"{d}: commit {get.get('commit')} tree-diff {get.get('tree-diff')} "
          f"source-dir {get.get('PHASIC_SOURCE_DIR (cells)')} jit-tree {get.get('installed JIT tree present')}")
if errs:
    print("REFUSED:\n  " + "\n  ".join(errs))
    sys.exit(2)

changed = 0
cells = 0
for f in FILES:
    b, t = rows(bd, f), rows(td, f)
    if set(b) != set(t):
        print(f"REFUSED: row sets differ in {f}: base-only {sorted(set(b) - set(t))} "
              f"tip-only {sorted(set(t) - set(b))}")
        sys.exit(2)
    for k in sorted(b):
        cols = sorted((set(b[k]) | set(t[k])) - set(KEY))
        for c in cols:
            cells += 1
            if b[k].get(c) != t[k].get(c):
                changed += 1
                print(f"CHANGED {'/'.join(k)} {c}: {b[k].get(c)!r} -> {t[k].get(c)!r}")
print(f"{cells} cells compared, {changed} changed")
sys.exit(1 if changed else 0)
