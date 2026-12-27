"""List the C++ ``throw`` sites reachable from Python (refactor phase 1,
§4.6 phase-3 exception mapping): file, line, enclosing function, exception
type and the message's leading string literal. Comments and string
contents are skipped; each use of the PTD_THROW_AND_CLEAR macro (C error
text from ptd_err) is its own site. Prints JSON; tests/pytest/_golden_p3.py pins a
triggering call for each site (or a reason it has none).

usage: python scripts/fixtures/throw_census.py [--summary]
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FILES = ["src/cpp/phasic_pybind.cpp", "src/cpp/phasiccpp.cpp", "api/cpp/phasiccpp.h",
         "src/cpp/parameterized/graph_builder.cpp", "src/cpp/parameterized/graph_builder_ffi.cpp",
         "api/cpp/scc_graph.cpp"]


# Files with "throw" that hold no site: api/c/phasic.h defines the
# PTD_THROW_AND_CLEAR macro (its uses are the sites).
NOT_SITES = {"api/c/phasic.h": "defines PTD_THROW_AND_CLEAR; each use is a site"}
SCAN_DIRS = ["src", "api"]
SCAN_EXT = (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp")


def coverage_gaps():
    """Review finding F4: files under src/ and api/ whose code (comments and
    strings stripped) has a throw or a PTD_THROW_AND_CLEAR use but are not in
    FILES (a new file, e.g. from phase 3's register_*() split, would
    otherwise be invisible to the census), and Python-error calls
    (PyErr_SetString, PyErr_Format, pybind11_fail) not followed by a throw
    within three lines. Empty when the census sees every site."""
    gaps = []
    for d in SCAN_DIRS:
        for dp, _, fs in os.walk(os.path.join(ROOT, d)):
            for f in sorted(fs):
                if not f.endswith(SCAN_EXT):
                    continue
                rel = os.path.relpath(os.path.join(dp, f), ROOT)
                code = strip(open(os.path.join(dp, f), errors="replace").read())
                has = re.search(r"\bthrow\b|\bPTD_THROW_AND_CLEAR\b", code)
                if has and rel not in FILES and rel not in NOT_SITES:
                    gaps.append(f"{rel}: has a throw site but is not in throw_census.FILES")
                lines = code.split("\n")
                for i, ln in enumerate(lines):
                    if re.search(r"\b(PyErr_SetString|PyErr_Format|pybind11_fail)\s*\(", ln):
                        if "pybind11_fail" in ln:
                            gaps.append(f"{rel}:{i + 1}: pybind11_fail raises without a throw site")
                        elif not any(re.search(r"\bthrow\b", x) for x in lines[i:i + 4]):
                            gaps.append(f"{rel}:{i + 1}: Python error set without a following throw")
    return gaps


def strip(src):
    """Blank comments and string/char contents, keeping offsets."""
    out = list(src)
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            for k in range(i, j):
                out[k] = " "
            i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            for k in range(i, j):
                if out[k] != "\n":
                    out[k] = " "
            i = j
        elif re.match(r'R"([^ ()\\]{0,16})\(', src[i:i + 20]) and (i == 0 or not (src[i - 1].isalnum() or src[i - 1] == "_")):
            delim = re.match(r'R"([^ ()\\]{0,16})\(', src[i:i + 20]).group(1)
            start = i + 3 + len(delim)
            j = src.find(")" + delim + '"', start)
            for k in range(start, j):
                if out[k] != "\n":
                    out[k] = " "
            i = j + len(delim) + 2
        elif c in "\"'":
            j = i + 1
            while j < n and src[j] != c:
                j += 2 if src[j] == "\\" else 1
            for k in range(i + 1, j):
                out[k] = " "
            i = j + 1
        else:
            i += 1
    return "".join(out)


FUNC = re.compile(r"([A-Za-z_][\w:~<>]*)\s*\([^;{}]*\)\s*(const)?\s*(noexcept)?\s*(->\s*[\w:<>]+)?\s*\{")


def sites():
    res = []
    for f in FILES:
        src = open(os.path.join(ROOT, f)).read()
        code = strip(src)
        for m in re.finditer(r"\bthrow\b(\s*;|\s+([\w:]+)\s*(\(|\{)?)", code):
            line = code.count("\n", 0, m.start()) + 1
            typ = "rethrow" if m.group(1).strip() == ";" else m.group(2)
            # leading string literal of the message (from the original text)
            tail = src[m.end():m.end() + 400]
            lit = re.match(r'[^;"]*?"((?:[^"\\]|\\.)*)"', tail)
            msg = lit.group(1) if lit else None
            # enclosing function: last function-looking header before the site
            head = [x.group(1) for x in FUNC.finditer(code, 0, m.start())
                    if x.group(1) not in ("if", "for", "while", "switch", "catch", "return")]
            res.append({"site": f"{f}:{line}", "type": typ, "message": msg,
                        "function": head[-1] if head else None})
        # each use of the C-error macro (phasiccpp.h) throws std::runtime_error
        # with ptd_err's text: one site per use
        for m in re.finditer(r"\bPTD_THROW_AND_CLEAR\s*\(\s*\)\s*;", code):
            line = code.count("\n", 0, m.start()) + 1
            head = [x.group(1) for x in FUNC.finditer(code, 0, m.start())
                    if x.group(1) not in ("if", "for", "while", "switch", "catch", "return")]
            res.append({"site": f"{f}:{line}", "type": "PTD_THROW_AND_CLEAR", "message": None,
                        "function": head[-1] if head else None})
    return res


if __name__ == "__main__":
    s = sites()
    if "--summary" in sys.argv:
        from collections import Counter
        print(Counter(x["site"].rsplit(":", 1)[0] for x in s))
        print(Counter(x["type"] for x in s))
    else:
        json.dump(s, sys.stdout, indent=1)
