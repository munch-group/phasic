#!/usr/bin/env python3
"""Compare the generator outputs of two refs (refactor phase 1, §4.12 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

usage: ab_compare.py OUT_A OUT_B --report FILE.json [--exceptions FILE.json]

OUT_A, OUT_B: ab_run.py output directories of the before and after ref.
Each generator output is JSON; its "values" member (a nested dict whose
leaves are float hex strings, numbers, strings or lists of them) is
flattened to path -> value and compared EXACTLY. Every other member is
provenance and is not compared.

Lists are flattened per element (path[i]), so every scalar has its own
path and its own ulp.

Fails (exit 1) on: a generator present in one ref only, a generator that
failed in either ref, a value that differs, or a value present in one ref
only -- unless that exact (generator, path) is listed in the exceptions file:
  {"change": NAME, "entries": [{"generator": G, "path": P,
    "kind": "changed"|"added"|"removed", "ulp": N (required for changed),
    "source": "...", "approved": "..."}]}
A whole generator added or removed is listed with path "" and kind
"added" or "removed". A "changed" entry must carry the exact ulp distance;
values that are not float hex strings have no ulp and a change to them
cannot be listed. Two entries for one (generator, path) are an error.
An exception that matches nothing is reported (stale) and also fails.
Always writes the full per-value diff to --report.

Per-platform form (a change whose values differ by platform, e.g. D15):
  {"change": NAME, "source": "...", "approved": "...",
   "platforms": {PLATFORM: {"changed": {G: {P: ulp}},
                            "added": {G: [P, ...]}, "removed": {G: [P, ...]}}}}
read with --platform PLATFORM (the workflow passes its matrix.os); only that
platform's section applies, and a platform with no section has no
exceptions. "source" and "approved" hold for every entry of the file.
"""
import argparse
import json
import math
import os
import struct
import sys


def flat(obj, pre=""):
    if isinstance(obj, dict):
        out = {}
        for k in sorted(obj):
            out.update(flat(obj[k], f"{pre}/{k}"))
        return out
    if isinstance(obj, list):
        out = {}
        for i, x in enumerate(obj):
            out.update(flat(x, f"{pre}[{i}]"))
        return out
    return {pre: obj}


def ulp(a, b):
    if not all(isinstance(v, str) and v.lstrip("+-").lower().startswith(("0x", "inf", "nan")) for v in (a, b)):
        return None
    try:
        x, y = float.fromhex(a), float.fromhex(b)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isnan(y):
        return None
    ix = struct.unpack("<q", struct.pack("<d", x))[0]
    iy = struct.unpack("<q", struct.pack("<d", y))[0]
    ix = ix if ix >= 0 else -(ix & 0x7FFFFFFFFFFFFFFF)
    iy = iy if iy >= 0 else -(iy & 0x7FFFFFFFFFFFFFFF)
    return abs(ix - iy)


def load(d):
    st = json.load(open(os.path.join(d, "status.json")))
    gens = {}
    for name, info in st.get("generators", {}).items():
        p = os.path.join(d, f"{name}.json")
        gens[name] = {"rc": info["rc"],
                      "values": flat(json.load(open(p)).get("values", {})) if info["rc"] == 0 and os.path.exists(p) else None}
    return gens


def platform_entries(doc, plat):
    """The entries of a per-platform exception file for one platform."""
    for k in ("source", "approved"):
        if not isinstance(doc.get(k), str):
            raise SystemExit(f"per-platform exception file needs a string '{k}'")
    if not plat:
        raise SystemExit("per-platform exception file: pass --platform")
    sec = doc["platforms"].get(plat, {})
    unknown = set(sec) - {"changed", "added", "removed"}
    if unknown:
        raise SystemExit(f"platform {plat}: unknown section(s) {sorted(unknown)}")
    out = []
    for g, paths in sec.get("changed", {}).items():
        for path, u in paths.items():
            out.append({"generator": g, "path": path, "kind": "changed", "ulp": u})
    for kind in ("added", "removed"):
        for g, paths in sec.get(kind, {}).items():
            out.extend({"generator": g, "path": path, "kind": kind} for path in paths)
    return out


def load_exceptions(path, plat):
    doc = json.load(open(path))
    if ("platforms" in doc) == ("entries" in doc):
        raise SystemExit(f"{path}: needs exactly one of 'entries' and 'platforms'")
    entries = platform_entries(doc, plat) if "platforms" in doc else doc["entries"]
    exc = {}
    for e in entries:
        key = (e["generator"], e["path"])
        if key in exc:
            raise SystemExit(f"duplicate exception entry for {key}")
        if e.get("kind") == "changed" and (not isinstance(e.get("ulp"), int) or isinstance(e.get("ulp"), bool)):
            raise SystemExit(f"exception {key}: kind 'changed' needs an integer ulp")
        exc[key] = e
    return exc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out_a")
    p.add_argument("out_b")
    p.add_argument("--report", required=True)
    p.add_argument("--exceptions")
    p.add_argument("--platform", help="selects the section of a per-platform exception file")
    a = p.parse_args()
    A, B = load(a.out_a), load(a.out_b)
    exc = load_exceptions(a.exceptions, a.platform) if a.exceptions else {}
    used, fails, diff = set(), [], []
    compared = 0
    if not (set(A) & set(B)):
        fails.append("no generator ran on both refs: nothing was compared")
    for g in sorted(set(A) | set(B)):
        if g not in A or g not in B:
            kind = "added" if g in B else "removed"
            diff.append({"generator": g, "path": "", "kind": kind})
            e = exc.get((g, ""))
            if e and e.get("kind") == kind:
                used.add((g, ""))
            else:
                fails.append(f"generator {g} only in {'after' if g in B else 'before'} ref")
            continue
        if A[g]["rc"] or B[g]["rc"] or A[g]["values"] is None or B[g]["values"] is None:
            fails.append(f"generator {g} failed (rc before={A[g]['rc']} after={B[g]['rc']})")
            continue
        va, vb = A[g]["values"], B[g]["values"]
        if not va or not vb:
            fails.append(f"generator {g} recorded no values (before {len(va)}, after {len(vb)})")
            continue
        compared += len(set(va) & set(vb))
        for path in sorted(set(va) | set(vb)):
            kind = None
            if path not in va:
                kind = "added"
            elif path not in vb:
                kind = "removed"
            elif va[path] != vb[path]:
                kind = "changed"
            if kind is None:
                continue
            u = ulp(va.get(path), vb.get(path)) if kind == "changed" else None
            diff.append({"generator": g, "path": path, "kind": kind, "before": va.get(path),
                         "after": vb.get(path), "ulp": u})
            e = exc.get((g, path))
            if e and e.get("kind") == kind and (kind != "changed" or (u is not None and e.get("ulp") == u)):
                used.add((g, path))
            else:
                fails.append(f"{kind}: {g} {path} ulp={u}")
    stale = sorted(set(exc) - used)
    for g, path in stale:
        fails.append(f"stale exception: {g} {path}")
    with open(a.report, "w") as f:
        json.dump({"diff": diff, "failures": fails, "exceptions_used": len(used)}, f, indent=1)
    print(f"{compared} values compared, {len(diff)} differing, {len(used)} listed, "
          f"{len(fails)} failures")
    for line in fails[:50]:
        print("  ", line)
    print("AB", "PASS" if not fails else "FAIL")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
