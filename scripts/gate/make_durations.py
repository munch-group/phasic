#!/usr/bin/env python3
"""Build durations.json from a run_suite.sh / gate2.sh result directory (plan §11.3).

usage: make_durations.py RESULT_DIR [RESULT_DIR ...] [--out scripts/gate/durations.json]

Several directories (e.g. one per CI shard) are merged.

Format: {"<test file>": <seconds>}, the sum of the file's junit testcase
times, rounded to 0.1 s, keys sorted. Files whose xml is missing or
unparsable are left out (run_suite.sh still assigns them, at the median).
"""
import argparse
import json
import os
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dirs", nargs="+")
    ap.add_argument("--out", default=os.path.join(HERE, "durations.json"))
    a = ap.parse_args()
    dur = {}
    for rd in a.result_dirs:
        dur.update(read_dir(rd))
    with open(a.out, "w") as fh:
        json.dump(dict(sorted(dur.items())), fh, indent=1)
        fh.write("\n")
    print(f"wrote {len(dur)} files to {a.out}")


def read_dir(result_dir):
    dur = {}
    with open(os.path.join(result_dir, "status.tsv")) as fh:
        for line in fh:
            f = line.split("\t", 1)[0].strip()
            if not f:
                continue
            xml = os.path.join(result_dir, f.replace("/", "_") + ".xml")
            try:
                root = ET.parse(xml).getroot()
            except (OSError, ET.ParseError):
                continue
            dur[f] = round(sum(float(tc.get("time") or 0) for tc in root.iter("testcase")), 1)
    return dur


if __name__ == "__main__":
    main()
