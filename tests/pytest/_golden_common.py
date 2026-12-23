"""Common machinery of the frozen golden fixtures (refactor phase 1, §4.0 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

A generator module (``tests/pytest/_golden_<name>.py``) defines

    GENERATOR = "<name>"
    CLASSES   = {class name: {"r": .., "s": .., "source": ".."}}   (D-4)
    GROUPS    = [Group(...), ...]

and ends with ``if __name__ == "__main__": sys.exit(run_generator(__file__))``.
A ``Group`` is the set of cells that share one launch environment
(``_golden_env.launch``: OpenMP threads, kept route variables, forced MPFR),
so it runs in ONE subprocess; its ``cells()`` returns
``[Cell(name, cls, axes, fn, oi=None)]``, built lazily inside that
subprocess (after launch). ``fn()`` must BUILD its model and return a dict
quantity -> value (floats, arrays, ints, bools, strings; nested dicts and
lists allowed).

The generator's parent process never imports phasic. It starts one child
per group (``python -E -s <module> --child <group>``), which launches,
computes every cell once unperturbed and ``--perturb K`` more times with the
heap scrambled before each (``_heap_perturb.perturb``); every perturbed
round must equal the first bit for bit, or the child fails (§4.0 "Heap
perturbation"). The parent assembles one document:

    schema, generator, classes,
    reference   {field: value}     compared: decides bitwise vs tolerance
    launch      {group: {xla_flags, device_count, omp, kept, force_mpfr}}
    provenance  {...}              not compared
    meta        {group: {cell: {class, axes, oi, mpfr}}}
    values      {group: {cell: {quantity: encoded value}}}

Floats are encoded with ``float.hex``; scripts/fixtures/ab_compare.py reads
only ``values``.

``compare_docs`` is the comparison of §4.0: on the reference host with all
reference fields equal, every value bitwise; on the reference host with a
field changed, a failure naming the fields ("regenerate"); on any other
host, each float at its class's tolerance
    |a - b| <= r * max(|a|, |b|) + s * m,
m the largest magnitude in the same recorded array, other values exactly.
``check_fixture`` (used by the ``test_gate_golden_*`` tests) reruns the
generator's groups in subprocesses with ``OMP_NUM_THREADS=2`` and one
perturbed round, then compares.
"""
from __future__ import annotations

import argparse
import dataclasses
import glob
import hashlib
import json
import math
import os
import platform
import re
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
SCHEMA = 1

# D-4 bounds, set at Batch 1's gate (user decision) from the measured
# cross-host spread: largest measured spread x 10, not below the floor.
# Measured against the gen5 reference fixtures on ubuntu-latest (GCC 15, two
# runs, Intel and AMD) and macOS arm64 (Apple clang 21, the user's M1 Pro);
# record in plan §9, "Batch 1: macOS spread". A class with r None has no
# bound: off the reference host its values are reported, and the comparison
# fails until a bound is set.
DEFAULT_CLASSES = {
    "elim": {"r": 1.5e-12, "s": 1e-15,
             "source": "elimination read-out: summation order and FMA contraction "
                       "across compilers/ISAs; measured 1.46e-13 (two_island_dph "
                       "covariance, ubuntu and macOS) x 10"},
    "fd": {"r": 1.1e-4, "s": 1e-15,
           "source": "finite-difference gradient: a forward change of a few ulp "
                     "becomes ~ulp/eps relative after division by 2 eps; measured "
                     "1.09e-5 (jix, macOS; 1.1e-5 against the darwin records) x 10"},
    "libm": {"r": 1e-13, "s": 1e-15,
             "source": "cells dominated by libm (exp/log/pow, uniformization); "
                       "measured 9.8e-15 (formula FFI pmf, macOS) x 10; tail values "
                       "near underflow are covered by s"},
    "mpfr": {"r": 4e-14, "s": 1e-15,
             "source": "cells at or near the MPFR switch; measured 3.96e-15 "
                       "(golden_elimination, ubuntu and macOS) x 10"},
    "exact": {"r": 0.0, "s": 0.0,
              "source": "integers, counts, outcomes: equal on every host"},
}

# Review finding F1 (user decision 2026-12-23, amending D-4): the s*m term
# (m = largest magnitude in the same array) is dropped for arrays whose
# entries span many decades by nature: moments (k = 1..25 reach 1e99),
# per-vertex sojourn times and waiting times, and the moment corrections.
# There an entry is compared purely relatively (|a-b| <= r max(|a|,|b|)),
# so the small entries are checked too. Distribution grids (pdf, pmf, cdf)
# and gradients keep the s*m term for their tails. The quantity is the path
# component naming it; the bounds r are unchanged (they were measured as
# pure relative spreads, so the measured spread still passes).
PURE_RELATIVE_RE = re.compile(
    r"moment|sojourn|ewt|expect|variance|covariance|continuous_to_discrete|"
    r"graph_builder|waiting")


def s_applies(path):
    """False when the array at `path` is compared purely relatively (F1)."""
    return not any(PURE_RELATIVE_RE.search(part)
                   for part in re.split(r"[/\[\]]", path) if part)


# --------------------------------------------------------------------------
# Generator description
# --------------------------------------------------------------------------

@dataclasses.dataclass
class Cell:
    name: str
    cls: Any          # class name, or {quantity: class name, "*": default},
                      # or a function of the MPFR flag returning either
    axes: dict
    fn: Callable[[], dict]
    oi: str | None = None


@dataclasses.dataclass
class Group:
    name: str
    cells: Callable[[], list]
    keep: dict = dataclasses.field(default_factory=dict)
    force_mpfr: bool = False
    # phasic refuses parallel_elimination (the SCC route) with fewer than 2
    # threads, so such a group runs at max(omp, min_omp); the launch record
    # holds the count actually used.
    min_omp: int = 1


# --------------------------------------------------------------------------
# Value encoding
# --------------------------------------------------------------------------

def encode(x: Any) -> Any:
    """Floats -> float.hex strings; arrays -> nested lists; dict keys -> str."""
    try:
        import numpy as np
    except ImportError:  # pragma: no cover
        np = None
    if isinstance(x, bool) or x is None or isinstance(x, str):
        return x
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        return float(x).hex()
    if np is not None:
        if isinstance(x, np.ndarray):
            if x.dtype.kind in "fc":
                if x.dtype.kind == "c":
                    raise TypeError("complex values are not encoded")
                return [encode(v) for v in x.astype(float).tolist()] if x.ndim else float(x).hex()
            if x.dtype.kind in "iub":
                return x.tolist()
            return [encode(v) for v in x.tolist()]
        if isinstance(x, np.generic):
            return encode(x.item())
    if hasattr(x, "__array__") and not isinstance(x, (dict, list, tuple)):
        return encode(np.asarray(x))
    if isinstance(x, dict):
        return {str(k): encode(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [encode(v) for v in x]
    raise TypeError(f"cannot encode {type(x).__name__}")


NORMALISE_RULES = (
    # (pattern, replacement, why)
    (r"0x[0-9a-fA-F]{6,}", "<addr>", "heap and code addresses"),
    (r"(?:/private)?/var/folders/[^\s'\":]+", "<tmp>", "macOS temporary paths"),
    (r"/tmp/[^\s'\":]+", "<tmp>", "temporary paths"),
    (r'File "[^"]*", line \d+', "File <path>", "traceback frames (install path, line number)"),
    (r"(?:/[\w.+@-]+){2,}/?", "<path>", "other absolute paths (install location)"),
    (r"(?<![\w.])[-+]?(?:\d+\.\d+|\.\d+)(?:[eE][-+]?\d+)?(?!\w|\.\d)", "<num>",
     "non-integer numbers (probe values, rates, platform-dependent digits)"),
    (r"(?<![\w.])[-+]?\d+[eE][-+]?\d+(?!\w|\.\d)", "<num>", "integers in exponent form"),
    (r"[-+]?\bnan\b", "<num>",
     "NaN with its sign: glibc prints -nan where macOS prints nan (Batch 1 macOS spread)"),
    (r"\b(?:inf|nan)\b", "<num>", "non-finite numbers (the sign of inf is kept: it is meaningful)"),
)


def normalise_message(msg: str) -> str:
    """Make an exception message host- and probe-independent (rules above,
    unit-tested in test_golden_common.py). Integers stay: they are indices
    and counts, which are part of the refusal."""
    s = str(msg)
    for pat, rep, _ in NORMALISE_RULES:
        s = re.sub(pat, rep, s)
    return " ".join(s.split())[:400]


_INNER_EXC = re.compile(r"^[A-Za-z_][\w.]*(?:Error|Exception|Exit|Interrupt)(?::|$)")


def refusal_text(e: BaseException) -> str:
    """One host-independent string for a refusal: 'memory-bound' for an
    allocation failure (it measures the memory cap, not a refusal rule:
    Batch 0 finding, the formula_div cells); otherwise
    'raise:<Type>:<message>', where a message carrying a Python traceback
    (a JAX callback error) is reduced to its innermost exception line, and
    the message is normalised (NORMALISE_RULES)."""
    msg = str(e)
    if isinstance(e, MemoryError) or "bad_alloc" in msg:
        return "memory-bound"
    lines = [ln.strip() for ln in msg.splitlines() if ln.strip()]
    if "Traceback (most recent call last)" in msg:
        inner = [ln for ln in lines if _INNER_EXC.match(ln)]
        body = inner[-1] if inner else lines[-1]
    else:
        body = " ".join(lines)
    return f"raise:{type(e).__name__}:{normalise_message(body)}"


def outcome(fn: Callable[[], Any]) -> dict:
    """{"ok": encoded value} or {"raise": "<Type>: <normalised message>"}."""
    try:
        return {"ok": encode(fn())}
    except Exception as e:  # noqa: BLE001 -- the exception IS the record
        return {"raise": f"{type(e).__name__}: {normalise_message(e)}"}


# --------------------------------------------------------------------------
# Reference fields (§4.0)
# --------------------------------------------------------------------------

def _first_line(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        lines = (r.stdout or r.stderr or "").strip().splitlines()
        return lines[0] if lines else None
    except (OSError, subprocess.SubprocessError):
        return None


def _os_release():
    try:
        with open("/etc/os-release") as f:
            kv = dict(line.rstrip("\n").split("=", 1) for line in f if "=" in line)
        return kv.get("PRETTY_NAME", "").strip('"')
    except OSError:
        return platform.platform(terse=True)


def _extension_compiler(so_path):
    """Compiler identity recorded in the extension binary (.comment on ELF)."""
    try:
        with open(so_path, "rb") as f:
            data = f.read()
    except OSError:
        return None
    found = sorted({m.decode(errors="replace") for m in
                    re.findall(rb"(?:GCC: \([^)]{0,80}\) [0-9.]+|clang version [0-9.]+[^\x00]{0,60})", data)})
    return found or None


def _package_list_hash():
    """SHA-256 of the environment's conda package records (= `pixi list`),
    the project's own phasic entry excluded."""
    meta = os.path.join(sys.prefix, "conda-meta")
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(meta, "*.json"))
                   if not os.path.basename(p).startswith("phasic-"))
    if not names:
        return None, 0
    return hashlib.sha256("\n".join(names).encode()).hexdigest(), len(names)


def reference_fields() -> dict:
    """The compared environment fields. Call after launch (imports phasic)."""
    import numpy
    import jaxlib
    import phasic
    from phasic import phasic_pybind as pb
    cc, cxx, ccv, cxxv = phasic._jit_compilers()
    pkg_hash, pkg_n = _package_list_hash()
    so = pb.__file__
    if sys.platform.startswith("linux"):
        r = subprocess.run(["ldd", so], capture_output=True, text=True)
    else:
        r = subprocess.run(["otool", "-L", so], capture_output=True, text=True)
    omp = sorted({w for w in ("libgomp", "libomp", "libiomp5") if w in r.stdout})
    return {
        "os": f"{platform.system()} {_os_release()}",
        "machine": platform.machine(),
        "libc": " ".join(platform.libc_ver()).strip() or None,
        "extension_compiler": _extension_compiler(so),
        "jit_cc": (ccv or "").strip().splitlines()[0] if ccv else None,
        "jit_cxx": (cxxv or "").strip().splitlines()[0] if cxxv else None,
        "mpfr": bool(phasic.get_available_options().get("mpfr")),
        "openmp": omp,
        "xla_ffi": hasattr(getattr(pb, "parameterized", None), "get_compute_pmf_ffi_capsule"),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "jaxlib": jaxlib.__version__,
        "packages_sha256": pkg_hash,
        "packages_count": pkg_n,
    }


# --------------------------------------------------------------------------
# Child: compute one group
# --------------------------------------------------------------------------

def _mpfr_flag_reset():
    """Start capturing the MPFR signal (Batch 0: the C log callback at INFO)."""
    from phasic import phasic_pybind as pb
    seen = []

    def cb(level, msg):
        if "MPFR" in str(msg):
            seen.append(str(msg))
    pb._c_log_set_callback(cb)
    pb._c_log_set_level(20)
    return seen


def _digest(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def run_child(module, group_name, omp, perturb, out_path):
    import _golden_env
    grp = next(g for g in module.GROUPS if g.name == group_name)
    rec = _golden_env.launch(max(omp, grp.min_omp), keep=grp.keep, force_mpfr=grp.force_mpfr)
    import _heap_perturb as hp
    seen = _mpfr_flag_reset()
    values, meta, timing = {}, {}, {}
    for cell in grp.cells():
        t0 = time.perf_counter()
        seen.clear()
        v = encode(cell.fn())
        mpfr = bool(seen)
        d0 = _digest(v)
        for k in range(perturb):
            st = hp.PerturbState(1000 + k)
            try:
                hp.perturb(st)
                vk = encode(cell.fn())
            finally:
                st.release()
            if _digest(vk) != d0:
                raise SystemExit(f"{module.GENERATOR}/{group_name}/{cell.name}: perturbed "
                                 f"round {k} differs from the unperturbed one (R14)")
        values[cell.name] = v
        cls = cell.cls(mpfr) if callable(cell.cls) else cell.cls
        meta[cell.name] = {"class": cls, "axes": cell.axes, "oi": cell.oi, "mpfr": mpfr}
        timing[cell.name] = round(time.perf_counter() - t0, 3)
    doc = {"reference": reference_fields(),
           "launch": {k: rec[k] for k in ("xla_flags", "device_count", "omp_num_threads",
                                          "kept", "force_mpfr")},
           "provenance": {**rec["provenance"], "perturb_rounds": perturb, "cell_seconds": timing},
           "meta": meta, "values": values}
    with open(out_path, "w") as f:
        json.dump(doc, f, sort_keys=True)


# --------------------------------------------------------------------------
# Parent: run the groups and assemble
# --------------------------------------------------------------------------

def _peak_rss_mb_children():
    try:
        import resource
        r = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        return round(r / (1024 * 1024 if sys.platform == "darwin" else 1024), 1)
    except Exception:  # noqa: BLE001
        return None


def generate(module_file, omp=4, perturb=2, groups=None, timeout=3000):
    """Run every group of the generator in its own subprocess; return the doc."""
    mod = _load(module_file)
    names = [g.name for g in mod.GROUPS if groups is None or g.name in groups]
    if groups is not None and set(groups) - set(names):
        raise SystemExit(f"unknown groups: {sorted(set(groups) - set(names))}")
    doc = {"schema": SCHEMA, "generator": mod.GENERATOR,
           "classes": {**DEFAULT_CLASSES, **getattr(mod, "CLASSES", {})},
           "reference": None, "launch": {}, "provenance": {"groups": {}},
           "meta": {}, "values": {}}
    env = {k: v for k, v in os.environ.items()}
    with tempfile.TemporaryDirectory(prefix="golden_gen_") as td:
        for name in names:
            out = os.path.join(td, f"{name}.json")
            t0 = time.perf_counter()
            r = subprocess.run([sys.executable, "-E", "-s", os.path.abspath(module_file),
                                "--child", name, "--omp", str(omp), "--perturb", str(perturb),
                                "--child-out", out],
                               cwd=HERE, env=env, capture_output=True, text=True, timeout=timeout)
            if r.returncode != 0:
                raise RuntimeError(f"{mod.GENERATOR}/{name}: child failed (rc {r.returncode}):\n"
                                   + (r.stdout + r.stderr)[-4000:])
            with open(out) as f:
                c = json.load(f)
            if doc["reference"] is None:
                doc["reference"] = c["reference"]
            elif c["reference"] != doc["reference"]:
                raise RuntimeError(f"{name}: reference fields differ between groups")
            doc["launch"][name] = c["launch"]
            doc["provenance"]["groups"][name] = {**c["provenance"],
                                                 "seconds": round(time.perf_counter() - t0, 2)}
            doc["meta"][name] = c["meta"]
            doc["values"][name] = c["values"]
    doc["provenance"]["children_peak_rss_mb"] = _peak_rss_mb_children()
    doc["provenance"]["commit"] = _first_line(["git", "-C", HERE, "rev-parse", "HEAD"])
    doc["provenance"]["dirty"] = bool(_first_line(
        ["git", "-C", HERE, "status", "--porcelain", "--untracked-files=no"]))
    doc["provenance"]["time_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return doc


def _load(module_file):
    import importlib.util
    name = os.path.splitext(os.path.basename(module_file))[0]
    if name in sys.modules:
        return sys.modules[name]
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    spec = importlib.util.spec_from_file_location(name, module_file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def write_doc(doc, path):
    """Write a fixture; a reference file (under tests/pytest/data) only on the
    reference host."""
    import _golden_env
    if os.path.abspath(path).startswith(DATA_DIR + os.sep) and not _golden_env.is_reference_host():
        raise SystemExit(f"refusing to write a reference fixture off the reference host: {path}")
    with open(path, "w") as f:
        json.dump(doc, f, indent=1, sort_keys=True)
        f.write("\n")


def run_generator(module_file, argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out")
    p.add_argument("--omp", type=int, default=4)
    p.add_argument("--perturb", type=int, default=None,
                   help="heap-perturbed reruns per cell (default: the module's "
                        "DEFAULT_PERTURB, else 2)")
    p.add_argument("--groups", nargs="*")
    p.add_argument("--child")
    p.add_argument("--child-out")
    a = p.parse_args(argv)
    if a.perturb is None:
        a.perturb = getattr(_load(module_file), "DEFAULT_PERTURB", 2)
    if a.child:
        run_child(_load(module_file), a.child, a.omp, a.perturb, a.child_out)
        return 0
    if not a.out:
        p.error("--out is required")
    doc = generate(module_file, omp=a.omp, perturb=a.perturb, groups=a.groups)
    old = None
    if os.path.exists(a.out):
        with open(a.out) as f:
            old = json.load(f)
    if a.groups and old is not None:
        # review finding F10: --groups regenerates those groups INTO the
        # existing file; the other groups stay as recorded. Mixing groups from
        # two reference environments is refused (regenerate the whole file).
        if old.get("reference") != doc["reference"]:
            raise SystemExit("--groups: the reference environment differs from the file's; "
                             "regenerate every group")
        merged = json.loads(json.dumps(old))
        for k in ("values", "launch", "meta"):
            merged[k].update(doc[k])
        merged["provenance"] = {**doc["provenance"],
                                "groups": {**old["provenance"].get("groups", {}),
                                           **doc["provenance"].get("groups", {})}}
        merged["classes"] = doc["classes"]
        doc = merged
    if old is not None:
        # §4.0: every value that changes is listed for the user
        changes, _ = compare_docs(old, doc, "bitwise")
        print(f"changes against the previous {os.path.basename(a.out)}: {len(changes)}")
        for line in changes[:200]:
            print("  " + line)
        if len(changes) > 200:
            print(f"  ... {len(changes) - 200} more")
    write_doc(doc, a.out)
    print(f"wrote {a.out}: {sum(len(v) for v in doc['values'].values())} cells")
    return 0


# --------------------------------------------------------------------------
# Comparison (§4.0)
# --------------------------------------------------------------------------

def flat(obj, pre=""):
    """Path -> leaf, lists per element (same as ab_compare.flat)."""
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


def _as_float(v):
    if isinstance(v, str) and v.lstrip("+-").lower().startswith(("0x", "inf", "nan")):
        try:
            return float.fromhex(v)
        except ValueError:
            return None
    return None


def _array_key(path):
    return re.sub(r"(\[\d+\])+$", "", path)


def ulp_distance(a: float, b: float) -> int:
    ia = struct.unpack("<q", struct.pack("<d", a))[0]
    ib = struct.unpack("<q", struct.pack("<d", b))[0]
    ia = ia if ia >= 0 else -(ia & 0x7FFFFFFFFFFFFFFF)
    ib = ib if ib >= 0 else -(ib & 0x7FFFFFFFFFFFFFFF)
    return abs(ia - ib)


def class_of(meta_cls, path):
    """A cell's class is a name, or {quantity: name, "*": default}: the first
    path component naming a listed quantity decides."""
    if isinstance(meta_cls, str):
        return meta_cls
    for part in re.split(r"[/\[\]]", path):
        if part in meta_cls and part != "*":
            return meta_cls[part]
    return meta_cls["*"]


def decide_mode(expected_ref, actual_ref, on_reference_host):
    """('bitwise'|'regenerate'|'tolerance', differing fields)."""
    diff = sorted(k for k in set(expected_ref) | set(actual_ref)
                  if expected_ref.get(k) != actual_ref.get(k))
    if on_reference_host:
        return ("regenerate" if diff else "bitwise"), diff
    return "tolerance", diff


def compare_docs(expected, actual, mode):
    """Return (failures, spread). spread: class -> max relative difference
    seen (tolerance mode), for the D-4 measurement."""
    fails, spread = [], {}
    if set(expected["values"]) != set(actual["values"]):
        fails.append(f"groups differ: {sorted(expected['values'])} vs {sorted(actual['values'])}")
    for g in sorted(set(expected["values"]) & set(actual["values"])):
        el, al = expected["launch"].get(g, {}), actual["launch"].get(g, {})
        for k in ("xla_flags", "device_count", "kept", "force_mpfr"):
            if el.get(k) != al.get(k):
                fails.append(f"{g}: launch {k} differs: {el.get(k)!r} vs {al.get(k)!r}")
        ev, av = expected["values"][g], actual["values"][g]
        for c in sorted(set(ev) | set(av)):
            if c not in ev or c not in av:
                fails.append(f"{g}/{c}: cell present in one side only")
                continue
            meta_cls = expected["meta"][g][c]["class"]
            # F5: the MPFR route and the corpus-axis tags are compared exactly,
            # so a cell that stops taking the MPFR path fails by itself
            em, am = expected["meta"][g][c], actual.get("meta", {}).get(g, {}).get(c, {})
            for k in ("mpfr", "axes"):
                if em.get(k) != am.get(k):
                    fails.append(f"{g}/{c}: meta {k} differs: {em.get(k)!r} vs {am.get(k)!r}")
            ef, af = flat(ev[c]), flat(av[c])
            if set(ef) != set(af):
                fails.append(f"{g}/{c}: value paths differ: "
                             f"{sorted(set(ef) ^ set(af))[:5]}")
                continue
            mags = {}
            for path, v in ef.items():
                x = _as_float(v)
                if x is not None and math.isfinite(x):
                    k = _array_key(path)
                    mags[k] = max(mags.get(k, 0.0), abs(x))
            for path in sorted(ef):
                e, a = ef[path], af[path]
                if e == a:
                    continue
                where = f"{g}/{c}{path}"
                if mode == "bitwise":
                    x, y = _as_float(e), _as_float(a)
                    u = (f" ({ulp_distance(x, y)} ulp)" if x is not None and y is not None
                         and math.isfinite(x) and math.isfinite(y) else "")
                    fails.append(f"{where}: {e} != {a}{u}")
                    continue
                x, y = _as_float(e), _as_float(a)
                if x is None or y is None or not (math.isfinite(x) and math.isfinite(y)):
                    fails.append(f"{where}: {e!r} != {a!r} (not comparable at a tolerance)")
                    continue
                cls_name = class_of(meta_cls, path)
                cls = expected["classes"][cls_name]
                den = max(abs(x), abs(y))
                rel = abs(x - y) / den if den > 0 else 0.0   # F8: 0.0 vs -0.0
                spread[cls_name] = max(spread.get(cls_name, 0.0), rel)
                if cls["r"] is None:
                    fails.append(f"{where}: class {cls_name} has no bound yet "
                                 f"(relative difference {rel:.3e})")
                    continue
                m = mags.get(_array_key(path), 0.0) if s_applies(path) else 0.0
                if abs(x - y) > cls["r"] * den + cls["s"] * m:
                    fails.append(f"{where}: {x!r} vs {y!r}, relative {rel:.3e} > class "
                                 f"{cls_name} (r={cls['r']}, s={cls['s']})")
    return fails, spread


def spread_file_name(generator, groups=None):
    """File name of one check_fixture call's spread report. A test that checks
    a fixture group by group (test_fd_domain_steps) makes one call per group,
    so the groups go into the name; otherwise each call would overwrite the
    last and only the last group's spread would be kept."""
    if not groups:
        return f"{generator}.json"
    tag = "+".join(re.sub(r"[^A-Za-z0-9_.-]", "_", g) for g in groups)
    return f"{generator}__{tag}.json"


def check_fixture(module_file, fixture_path, omp=2, perturb=1, groups=None,
                  platform_independent=False):
    """Rerun the generator and compare with the committed fixture.
    Returns a report dict; raises AssertionError on any failure.
    platform_independent: one record for all platforms (outcomes, routes):
    compared exactly everywhere, reference fields not consulted."""
    import _golden_env
    with open(fixture_path) as f:
        expected = json.load(f)
    actual = generate(module_file, omp=omp, perturb=perturb, groups=groups)
    if groups is not None:
        expected = {**expected, "values": {g: expected["values"][g] for g in groups},
                    "launch": {g: expected["launch"][g] for g in groups}}
    if platform_independent:
        mode, diff = "bitwise", []
    else:
        mode, diff = decide_mode(expected["reference"], actual["reference"],
                                 _golden_env.is_reference_host())
    report = {"fixture": os.path.basename(fixture_path), "mode": mode,
              "reference_fields_differing": diff}
    print(f"golden {os.path.basename(fixture_path)}: {mode} mode"
          + (f" (environment differs: {diff})" if diff else ""), flush=True)
    # F2: on the reference cluster a non-reference node must not silently
    # turn a bitwise gate into a tolerance comparison (a job without
    # --constraint gen5, or a gen5 node with another CPU string).
    # PHASIC_GOLDEN_REQUIRE_REFERENCE=1 demands bitwise anywhere; =0 allows
    # tolerance on the cluster (spread measurements).
    req = os.environ.get("PHASIC_GOLDEN_REQUIRE_REFERENCE")
    on_ref_cluster = _golden_env.cluster_name() == _golden_env.REFERENCE_HOST["cluster"]
    if mode == "tolerance" and (req == "1" or (on_ref_cluster and req != "0")):
        raise AssertionError(
            f"{os.path.basename(fixture_path)}: tolerance mode where bitwise is required "
            f"(cluster {_golden_env.cluster_name()!r}, CPU {_golden_env.cpu_model()!r}; the "
            f"reference host is {_golden_env.REFERENCE_HOST}). Run on a gen5 node "
            "(--constraint gen5), or set PHASIC_GOLDEN_REQUIRE_REFERENCE=0 to compare at "
            "the tolerance classes on purpose.")
    if mode == "regenerate":
        raise AssertionError(f"reference environment changed: {diff}; regenerate "
                             f"{os.path.basename(fixture_path)} (a deliberate commit naming the cause)")
    fails, spread = compare_docs(expected, actual, mode)
    report["spread"] = spread
    report["failures"] = fails
    sdir = os.environ.get("PHASIC_GOLDEN_SPREAD_DIR")
    if sdir:
        os.makedirs(sdir, exist_ok=True)
        with open(os.path.join(sdir, spread_file_name(expected["generator"], groups)), "w") as f:
            json.dump({**report, "environment_differs": {k: [expected["reference"].get(k),
                                                             actual["reference"].get(k)]
                                                         for k in diff}}, f, indent=1)
    if fails:
        head = "\n".join(fails[:40])
        raise AssertionError(f"{len(fails)} difference(s) in {mode} mode"
                             + (f" (environment differs: {diff})" if diff else "")
                             + f":\n{head}")
    return report
