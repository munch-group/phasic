#!/usr/bin/env python3
"""Summarise a spread measurement (refactor phase 1, §4.0 / D-4).

Reads the per-check reports that check_fixture writes into
PHASIC_GOLDEN_SPREAD_DIR (one JSON per fixture, or per fixture group) and
prints, per tolerance class, the largest relative difference measured and
the number of values over the current bound, then per fixture the mode,
the reference fields that differ and the failure counts. Pure stdlib: run
it with python -I on downloaded artifacts.

The largest difference per class comes from the reports' "spread" field
(values compared in tolerance mode); values over a bound are also parsed
from the failure lines, so a report written before the per-group file fix
still shows them.

usage: spread_summary.py SPREAD_DIR [--json OUT]
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

OVER = re.compile(r"relative ([0-9.eE+-]+) > class (\w+)")
NOBOUND = re.compile(r"class (\w+) has no bound yet \(relative difference ([0-9.eE+-]+)\)")


def summarise(sdir):
    files = sorted(glob.glob(os.path.join(sdir, "*.json")))
    if not files:
        raise SystemExit(f"spread_summary: no reports in {sdir}")
    cls = collections.defaultdict(lambda: {"max": 0.0, "where": None, "over": 0, "no_bound": 0})
    fixtures = {}
    for f in files:
        with open(f) as fh:
            d = json.load(fh)
        name = os.path.splitext(os.path.basename(f))[0]
        for c, v in d.get("spread", {}).items():
            if v > cls[c]["max"]:
                cls[c]["max"], cls[c]["where"] = v, name
        kinds = collections.Counter()
        for line in d.get("failures", []):
            m, n = OVER.search(line), NOBOUND.search(line)
            if m:
                rel, c = float(m.group(1)), m.group(2)
                cls[c]["over"] += 1
                kinds["over:" + c] += 1
            elif n:
                c, rel = n.group(1), float(n.group(2))
                cls[c]["no_bound"] += 1
                kinds["no_bound:" + c] += 1
            else:
                kinds["other"] += 1
                continue
            if rel > cls[c]["max"]:
                cls[c]["max"], cls[c]["where"] = rel, name
        fixtures[name] = {"mode": d.get("mode"),
                          "reference_fields_differing": d.get("reference_fields_differing", []),
                          "failures": dict(kinds)}
    return {"classes": {k: dict(v) for k, v in sorted(cls.items())}, "fixtures": fixtures}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("spread_dir")
    ap.add_argument("--json")
    a = ap.parse_args()
    s = summarise(a.spread_dir)
    print("class    largest relative difference   over bound  no bound  where")
    for c, v in s["classes"].items():
        print(f"{c:8s} {v['max']:<29.3e} {v['over']:<11d} {v['no_bound']:<9d} {v['where']}")
    if not s["classes"]:
        print("(no tolerance-mode comparison: every report is bitwise, e.g. on the reference host)")
    print()
    for name, v in sorted(s["fixtures"].items()):
        print(f"{name}: {v['mode']}; differing {v['reference_fields_differing']}; "
              f"failures {v['failures'] or 'none'}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(s, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
