#!/usr/bin/env python3
"""Per-test durations for split files (cluster plan D-7): writes test_durations.json.

usage: test_durations.py --out FILE --files F [F ...] -- RUN_DIR [RUN_DIR ...]

RUN_DIR is a run_suite.sh or merged folder holding <F with / as _>.xml. For
each test of each F the median junit time over the folders that ran it is
written under its pytest node id, rebuilt from the junit classname:
F, then the classes after F's module path joined with "::", then the name.
gate_split.py balances parts with these; a test missing from the file gets
the median of the known ones, so a stale file costs balance, never tests.
"""
import json
import os
import statistics
import sys
import xml.etree.ElementTree as ET


def nodeid(f, classname, name):
    mod = f[:-3].replace("/", ".")
    if classname == mod:
        return f"{f}::{name}"
    if not classname.startswith(mod + "."):
        sys.exit(f"test_durations: classname {classname!r} is not in module {mod}")
    return f"{f}::{classname[len(mod) + 1:].replace('.', '::')}::{name}"


def main(argv):
    if "--" not in argv:
        sys.exit(__doc__)
    opts, dirs = argv[:argv.index("--")], argv[argv.index("--") + 1:]
    if len(opts) < 4 or opts[0] != "--out" or opts[2] != "--files" or not dirs:
        sys.exit(__doc__)
    out, files = opts[1], opts[3:]
    times = {}
    for f in files:
        seen = 0
        for d in dirs:
            xml = os.path.join(d, f.replace("/", "_") + ".xml")
            if not os.path.exists(xml):
                continue
            seen += 1
            for tc in ET.parse(xml).getroot().iter("testcase"):
                times.setdefault(nodeid(f, tc.get("classname"), tc.get("name")), []).append(
                    float(tc.get("time") or 0))
        if not seen:
            sys.exit(f"test_durations: no xml for {f} in any folder")
    res = {k: round(statistics.median(v), 2) for k, v in sorted(times.items())}
    with open(out, "w") as fh:
        json.dump(res, fh, indent=1)
        fh.write("\n")
    print(f"{len(res)} tests from {len(files)} files -> {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
