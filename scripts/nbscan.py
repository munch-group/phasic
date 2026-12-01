#!/usr/bin/env python3
"""Which docs notebooks contain code a phase touches (phase 0a, plan §2.2).

usage: nbscan.py [--src ROOT] [--patterns FILE] [--json]

Scans every code cell of ROOT/docs/pages/**/*.ipynb (ROOT defaults to this
checkout; pass the user's main checkout to scan their working copies) for each
pattern in FILE (a Python file defining PATS = {label: regex} and
LIST_PREFIXES; default scripts/nbscan_patterns/core_ssot.py). Output format is
that of experiments/core_ssot/review5/nbscan.py: per label "N cells in M
notebooks", and for LIST_PREFIXES labels the cell indices per notebook. Never
writes under ROOT. --json prints {label: [[notebook, cell], ...]} instead.
"""
import argparse
import collections
import glob
import json
import os
import re
import runpy

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=os.path.dirname(HERE))
    ap.add_argument("--patterns", default=os.path.join(HERE, "nbscan_patterns", "core_ssot.py"))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    cfg = runpy.run_path(a.patterns)
    pats, show = cfg["PATS"], tuple(cfg.get("LIST_PREFIXES", ()))
    pages = os.path.join(a.src, "docs", "pages")
    res = collections.defaultdict(list)
    for f in sorted(glob.glob(os.path.join(pages, "**", "*.ipynb"), recursive=True)):
        try:
            with open(f) as fh:
                nb = json.load(fh)
        except Exception:
            continue
        rel = os.path.relpath(f, pages)
        for i, c in enumerate(nb.get("cells", [])):
            if c.get("cell_type") != "code":
                continue
            s = "".join(c.get("source", []))
            for k, p in pats.items():
                if re.search(p, s):
                    res[k].append((rel, i))
    if a.json:
        print(json.dumps({k: res[k] for k in pats}, indent=1))
        return
    for k in pats:
        v = res[k]
        files = collections.Counter(f for f, _ in v)
        print(f"{k}: {len(v)} cells in {len(files)} notebooks")
        if k.startswith(show):
            for f in files:
                print("   ", f, [i for ff, i in v if ff == f])


if __name__ == "__main__":
    main()
