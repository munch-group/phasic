#!/usr/bin/env python3
"""Write tests/pytest/data/ab_exceptions/d15.json from a golden-ab run's
per-value diffs (Batch 2 step 4 of core-ssot-p1-inventory-gates-plan.md).

usage: make_d15.py RUN_DIR OUT.json [--approved TEXT]

RUN_DIR is ~/phasic/.p1_artifacts/<run-id> holding golden-ab-<platform>/
ab_report.json for each leg (a fma=report run of before_ref = pre-D15 head,
after_ref = D15 head). Every diff entry becomes an exception of its
platform; the comparer's per-platform form keeps the exact ulp per value.
"""
import argparse
import glob
import json
import os

SOURCE = ("D15: -ffp-contract=off on every compile of phasic's C/C++ (extension, "
          "JIT, cppimport, ASan, Rcpp examples). Before D15 the compilers "
          "contracted a*b+c into FMA (arm64 clang by default; ubuntu-latest's "
          "GCC 15 as well), so each listed value moves by its last bits; FD "
          "gradients amplify that by about 1/step. Run {run}: before {a}, after {b}.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run_dir")
    p.add_argument("out")
    p.add_argument("--approved", default="PENDING: the user's approval at the Batch 2 gate")
    a = p.parse_args()
    run = os.path.basename(os.path.normpath(a.run_dir))
    plats, commits = {}, set()
    for leg in sorted(glob.glob(os.path.join(a.run_dir, "golden-ab-*"))):
        plat = os.path.basename(leg)[len("golden-ab-"):]
        commits.add(tuple(open(os.path.join(leg, f"commit_{s}.txt")).read().strip() for s in "ab"))
        sec = {}
        for e in json.load(open(os.path.join(leg, "ab_report.json")))["diff"]:
            k = e["kind"]
            if k == "changed":
                if e["ulp"] is None:
                    raise SystemExit(f"{plat}: {e['generator']} {e['path']} changed without a ulp")
                sec.setdefault("changed", {}).setdefault(e["generator"], {})[e["path"]] = e["ulp"]
            else:
                sec.setdefault(k, {}).setdefault(e["generator"], []).append(e["path"])
        plats[plat] = sec
    if len(commits) != 1:
        raise SystemExit(f"legs disagree on the commits: {commits}")
    (ca, cb), = commits
    doc = {"change": "d15", "source": SOURCE.format(run=run, a=ca, b=cb),
           "approved": a.approved, "platforms": plats}
    with open(a.out, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write("\n")
    for plat, sec in plats.items():
        print(plat, {k: sum(len(v) for v in g.values()) for k, g in sec.items()})


if __name__ == "__main__":
    main()
