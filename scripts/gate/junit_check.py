#!/usr/bin/env python3
"""Check a pytest junit XML for a gate step that passed without testing
(refactor phase 1, review finding S7).

usage: junit_check.py XML [XML ...]

Fails (exit 1) when a file has no test, when any test failed or errored, or
when a test module ran nothing: every one of its tests skipped (an
importorskip or a missing tool skips a whole file, and pytest still exits
0). Expected failures (xfail) count as run. Prints per-module counts.
"""
import collections
import sys
import xml.etree.ElementTree as ET


def module(tc):
    cls = tc.get("classname", "")
    parts = cls.split(".")
    # "tests.pytest.test_x" or "tests.pytest.test_x.TestClass"
    for i, p in enumerate(parts):
        if p.startswith("test_"):
            return ".".join(parts[: i + 1])
    return cls or "?"


def main(paths):
    bad = []
    for path in paths:
        counts = collections.defaultdict(collections.Counter)
        for tc in ET.parse(path).iter("testcase"):
            out = "passed"
            for ch in tc:
                if ch.tag == "skipped":
                    out = "xfailed" if ch.get("type") == "pytest.xfail" else "skipped"
                elif ch.tag in ("failure", "error"):
                    out = ch.tag
            counts[module(tc)][out] += 1
        print(f"{path}: {len(counts)} module(s)")
        if not counts:
            bad.append(f"{path}: no test ran")
        for mod, c in sorted(counts.items()):
            print(f"  {mod}: " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
            if c["failure"] or c["error"]:
                bad.append(f"{mod}: {c['failure']} failed, {c['error']} errors")
            if c["skipped"] and not (c["passed"] or c["xfailed"]):
                bad.append(f"{mod}: every test skipped ({c['skipped']})")
    for b in bad:
        print("JUNIT FAIL " + b)
    return 1 if bad else 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1:]))
