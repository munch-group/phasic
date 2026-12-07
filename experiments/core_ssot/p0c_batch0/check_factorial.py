"""Phase 0c Batch 0.7: check the factorial probe outputs in RESULTS_DIR
(factorial_pybind_p0c-{base,derisk}.json, factorial_cpp_p0c-{base,derisk}.txt)
against the plan's criteria: bitwise unchanged for k <= 12 (pybind) and
k <= 20 (C++); tip within 1e-12 relative of the closed form for k = 1..25.
usage: check_factorial.py RESULTS_DIR"""
import json
import math
import os
import sys

R = sys.argv[1]
CL = {"exp1": lambda k: math.factorial(k), "erlang3": lambda k: math.factorial(k + 2) / 2}
K = range(1, 26)
ok = True


def rel(v, m, k):
    return abs(v - CL[m](k)) / CL[m](k)


pb = {t: json.load(open(os.path.join(R, f"factorial_pybind_p0c-{t}.json"))) for t in ("base", "derisk")}
for m in CL:
    b = {k: float(pb["base"][m][k - 1]) for k in K}
    d = {k: float(pb["derisk"][m][k - 1]) for k in K}
    ne = [k for k in K if b[k] != d[k]]
    bit = all(b[k] == d[k] for k in range(1, 13))
    rb, rd = max(rel(b[k], m, k) for k in K), max(rel(d[k], m, k) for k in K)
    ok &= bit and rd <= 1e-12
    print(f"pybind {m}: k with base!=tip {ne}; bitwise k<=12 {bit}; max rel err base {rb:.3e} tip {rd:.3e}")


def cpp(t):
    out = {}
    for ln in open(os.path.join(R, f"factorial_cpp_p0c-{t}.txt")):
        m, k, v = ln.split()
        out.setdefault(m, {})[int(k)] = float(v)
    return out


cb, cd = cpp("base"), cpp("derisk")
for m in CL:
    ne = [k for k in K if cb[m][k] != cd[m][k]]
    bit = all(cb[m][k] == cd[m][k] for k in range(1, 21))
    rb, rd = max(rel(cb[m][k], m, k) for k in K), max(rel(cd[m][k], m, k) for k in K)
    ok &= bit and rd <= 1e-12
    print(f"cpp {m}: k with base!=tip {ne}; bitwise k<=20 {bit}; max rel err base {rb:.3e} tip {rd:.3e}")
print("FACTORIAL_CRITERIA_MET" if ok else "FACTORIAL_CRITERIA_NOT_MET")
