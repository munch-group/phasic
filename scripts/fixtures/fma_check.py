#!/usr/bin/env python3
"""Count fused multiply-add instructions per function (refactor phase 1,
§4.1 of plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

usage: fma_check.py TARGETDIR --out FILE.json [--mode report|enforce]
                    [--allowlist scripts/fixtures/fma_allowlist.txt]
                    [--before FILE.json]

TARGETDIR is the output of fma_targets.py. Disassembles every .so/.dylib
under it with objdump (LLVM's on macOS, binutils' on Linux) and counts FMA
instructions per enclosing function:
  arm64:  fmadd fmsub fnmadd fnmsub fmla fmls
  x86_64: vfmadd* vfmsub* vfnmadd* vfnmsub*
Writes {"arch", "files": {file: {function: count}}, "total"} to --out.

report (default): print the listing, exit 0.
enforce: exit 1 if any function's count exceeds its allowlist entry
  (lines "PATTERN COUNT", PATTERN an fnmatch pattern on the function name;
  a function matching no pattern is allowed 0), or, with --before, if any
  function's count is above its count in the before listing.
--srcline (with enforce): disassemble with source lines (objdump -l; the
  targets must be built with -g) and fail on any FMA whose source file is
  not arm_neon.h or under Eigen/, including an FMA with no source line
  (an unchecked FMA cannot pass). Plan §4.1: on the D15 head.
Files under jit/ and cppimport/ are keyed by directory (one library each;
more than one is an error), since their names embed build keys.
"""
import argparse
import fnmatch
import glob
import json
import os
import platform
import re
import subprocess
import sys

ARM = re.compile(r"\b(fmadd|fmsub|fnmadd|fnmsub|fmla|fmls)\b")
X86 = re.compile(r"\bvfn?m(add|sub)[0-9a-z]*\b")
FUNC = re.compile(r"^[0-9a-f]+ <(.+)>:\s*$")


SRC = re.compile(r"^(/\S+|[A-Za-z]:\\\S+|\S+\.(?:c|cc|cpp|cxx|h|hpp|hh|inl)):\d+")
ALLOWED_SRC = ("arm_neon.h",)


def src_ok(src):
    return src is not None and (os.path.basename(src) in ALLOWED_SRC or "/Eigen/" in src or "/unsupported/Eigen/" in src)


def count(path, srcline=False, bad_src=None):
    cmd = ["objdump", "-d", "--no-show-raw-insn", "-C"] + (["-l"] if srcline else []) + [path]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"objdump failed on {path}: {r.stderr[:300]}")
    pat = ARM if platform.machine() in ("arm64", "aarch64") else X86
    per, fn, src = {}, "?", None
    for line in r.stdout.splitlines():
        m = FUNC.match(line)
        if m:
            fn, src = m.group(1), None
            continue
        if srcline:
            sm = SRC.match(line)
            if sm:
                src = sm.group(1)
                continue
        if "\t" in line and pat.search(line.split("\t", 1)[1]):
            per[fn] = per.get(fn, 0) + 1
            if bad_src is not None and not src_ok(src):
                bad_src.append((fn, src))
    return per


def load_allow(path):
    rules = []
    if path and os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.split("#", 1)[0].strip()
                if line:
                    pat, n = line.rsplit(None, 1)
                    rules.append((pat, int(n)))
    return rules


def main():
    p = argparse.ArgumentParser()
    p.add_argument("targetdir")
    p.add_argument("--out", required=True)
    p.add_argument("--mode", choices=("report", "enforce"), default="report")
    p.add_argument("--allowlist")
    p.add_argument("--before")
    p.add_argument("--srcline", action="store_true")
    a = p.parse_args()
    if a.srcline and a.mode != "enforce":
        raise SystemExit("--srcline needs --mode enforce")
    # A macOS .dSYM bundle holds a debug-info copy of the library under the
    # same name (X.so.dSYM/Contents/Resources/DWARF/X.so); it is not loaded
    # code, and objdump on it lists FMAs that are not in the library
    # (golden-ab run 50473260458: 195 after D15 against 0 in the stubs).
    files = sorted(f for f in glob.glob(os.path.join(a.targetdir, "**", "*"), recursive=True)
                   if f.endswith((".so", ".dylib")) and ".dSYM" + os.sep not in f)
    res = {"arch": platform.machine(), "files": {}, "total": 0}
    bad_src = []
    for f in files:
        per = count(f, a.srcline, bad_src if a.srcline else None)
        rel = os.path.relpath(f, a.targetdir)
        top = rel.split(os.sep, 1)[0]
        if top in ("jit", "cppimport"):  # file names embed build keys
            if top in res["files"]:
                raise SystemExit(f"more than one library under {top}/: the key would be ambiguous")
            rel = top
        res["files"][rel] = per
        res["total"] += sum(per.values())
        print(f"{rel}: {sum(per.values())} FMA in {len(per)} functions")
        for fn, n in sorted(per.items(), key=lambda kv: -kv[1])[:40]:
            print(f"    {n:6d}  {fn[:160]}")
    with open(a.out, "w") as fh:
        json.dump(res, fh, indent=1, sort_keys=True)
    if a.mode == "report":
        return 0
    bad = 0
    for fn, src in bad_src:
        print(f"ENFORCE FAIL source line: {fn[:120]} FMA at {src or 'no source line'}"); bad += 1
    rules = load_allow(a.allowlist)
    before = json.load(open(a.before))["files"] if a.before else None
    for rel, per in res["files"].items():
        for fn, n in per.items():
            lim = next((k for pat, k in rules if fnmatch.fnmatchcase(fn, pat)), 0)
            if n > lim:
                print(f"ENFORCE FAIL {rel}: {fn[:160]} has {n} > allowed {lim}"); bad += 1
            if before is not None:
                b = before.get(rel, {}).get(fn)
                if b is not None and n > b:
                    print(f"ENFORCE FAIL {rel}: {fn[:160]} grew {b} -> {n}"); bad += 1
    print("FMA ENFORCE", "PASS" if not bad else f"FAIL ({bad})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
