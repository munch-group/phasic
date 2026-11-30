#!/usr/bin/env python3
"""Build durations.json from a run_suite.sh / gate2.sh result directory (plan §11.3).

usage: make_durations.py RESULT_DIR [RESULT_DIR ...] [--out scripts/gate/durations.json]
                        [--wall]

Several directories (e.g. one per CI shard) are merged.

Format: {"<test file>": <seconds>}, the sum of the file's junit testcase
times, rounded to 0.1 s, keys sorted. Files whose xml is missing or
unparsable are left out (run_suite.sh still assigns them, at the median).

--wall: use the file's whole wall time from its runcap line in <file>.log
("[runcap] exit N, peak RSS M MB, Ss") instead, which includes process start,
imports and collection (the junit sum leaves those out, so shards of many
small files were under-predicted by up to ~40%, phase 0a Batch 4). Falls back
to the junit sum for a file without a runcap exit line; a KILLED file is left
out (its time is a limit, not a duration).
"""
import re
import argparse
import json
import os
import xml.etree.ElementTree as ET

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("result_dirs", nargs="+")
    ap.add_argument("--out", default=os.path.join(HERE, "durations.json"))
    ap.add_argument("--wall", action="store_true")
    a = ap.parse_args()
    dur = {}
    for rd in a.result_dirs:
        dur.update(read_dir(rd, wall=a.wall))
    with open(a.out, "w") as fh:
        json.dump(dict(sorted(dur.items())), fh, indent=1)
        fh.write("\n")
    print(f"wrote {len(dur)} files to {a.out}")


RUNCAP_EXIT = re.compile(r"\[runcap\] exit -?\d+, peak RSS \d+ MB, (\d+)s")


def read_dir(result_dir, wall=False):
    dur = {}
    with open(os.path.join(result_dir, "status.tsv")) as fh:
        for line in fh:
            f = line.split("\t", 1)[0].strip()
            if not f:
                continue
            base = os.path.join(result_dir, f.replace("/", "_"))
            if wall:
                try:
                    text = open(base + ".log", errors="replace").read()
                except OSError:
                    text = ""
                if "[runcap] KILLED" in text:
                    continue
                m = RUNCAP_EXIT.findall(text)
                if m:
                    dur[f] = float(m[-1])
                    continue
            xml = base + ".xml"
            try:
                root = ET.parse(xml).getroot()
            except (OSError, ET.ParseError):
                continue
            dur[f] = round(sum(float(tc.get("time") or 0) for tc in root.iter("testcase")), 1)
    return dur


if __name__ == "__main__":
    main()
