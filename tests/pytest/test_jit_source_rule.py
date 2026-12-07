"""Refactor phase 0c, Batch 2: the JIT source set, rule, key and library names
(plan plans-and-findings/core-ssot-p0c-core-fixes-plan.md §4.3, decisions
D-3 (a), D-4 (a), D-5 (a); review 6 M1, m1, m2).

The JIT (``Graph.pmf_from_cpp``, ``Graph.moments_from_graph``) compiles
phasic's C/C++ sources at runtime. They come from ``$PHASIC_SOURCE_DIR`` if
set, else from the tree installed next to the extension module
(``phasic/include/jit``). Every library's file name embeds a key over the
wrapper, the user's model file, the source set, the flags and the compilers,
so a changed input never reuses a stale library in a process, and the link
goes through a unique temporary so concurrent builders of one key (forked
processes or threads sharing the artifact directory) do not collide.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import textwrap

import numpy as np
import pytest

import phasic
from phasic import Graph

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")


INSTALLED_JIT_ROOT = pathlib.Path(phasic.phasic_pybind.__file__).parent / "include" / "jit"

# s -> v3 -[2,3]-> v2 -[1,2]-> v1 (absorbing), linear weights; at theta=[1,2]
# the rates are (8, 5): E[T] = 1/8 + 1/5, E[T^2] = 2 (1/64 + 1/40 + 1/25).
THETA = np.array([1.0, 2.0])
E_T = 1 / 8 + 1 / 5
E_T2 = 2 * (1 / 64 + 1 / 40 + 1 / 25)

# s -> a (1), a -> b (theta[0]): continuous density theta e^{-theta t}.
CPP_MODEL = r'''
#include "phasiccpp.h"
phasic::Graph build_model(const double* theta, int n_params) {
    phasic::Graph g(1);
    auto s = g.starting_vertex();
    auto a = g.find_or_create_vertex({1});
    auto b = g.find_or_create_vertex({2});
    s.add_edge(a, 1.0);
    a.add_edge(b, theta[0]);
    return g;
}
'''


def _param_graph():
    g = Graph(1)
    s = g.starting_vertex()
    v3 = g.find_or_create_vertex([3])
    v2 = g.find_or_create_vertex([2])
    v1 = g.find_or_create_vertex([1])
    s.add_edge(v3, 1.0)
    v3.add_edge(v2, [2.0, 3.0])
    v2.add_edge(v1, [1.0, 2.0])
    return g


def _write_model(directory: pathlib.Path, stem: str = "jit_rule_model") -> pathlib.Path:
    p = directory / f"{stem}.cpp"
    p.write_text(CPP_MODEL)
    return p


@pytest.fixture
def link_spy(monkeypatch):
    """Records every link step (one per library actually built) and every
    library path _compile_wrapper_library returns."""
    links, libs = [], []
    real_run_cc, real_compile = phasic._run_cc, phasic._compile_wrapper_library

    def run_cc(cmd, what):
        if what == "link":
            links.append(cmd)
        return real_run_cc(cmd, what)

    def compile_(*a, **k):
        p = real_compile(*a, **k)
        libs.append(p)
        return p

    monkeypatch.setattr(phasic, "_run_cc", run_cc)
    monkeypatch.setattr(phasic, "_compile_wrapper_library", compile_)
    return links, libs


# --------------------------------------------------------------------------
# The rule
# --------------------------------------------------------------------------

def test_installed_tree_is_the_root_without_the_variable(monkeypatch):
    """With PHASIC_SOURCE_DIR deleted the root is the installed tree beside
    the extension, it holds the whole defined source set, and both JIT routes
    compile from it and give the right numbers."""
    monkeypatch.delenv("PHASIC_SOURCE_DIR", raising=False)
    root = phasic._jit_source_root()
    assert isinstance(root, pathlib.Path)
    assert root == INSTALLED_JIT_ROOT
    assert phasic._get_package_dir() == root
    missing = [rel for rel in phasic._JIT_SOURCE_FILES if not (root / rel).is_file()]
    assert missing == []

    m = Graph.moments_from_graph(_param_graph(), nr_moments=2)
    got = np.asarray(m(jnp.asarray(THETA)))
    assert got[0] == pytest.approx(E_T, rel=1e-12)
    assert got[1] == pytest.approx(E_T2, rel=1e-12)


def test_pmf_from_cpp_without_the_variable(monkeypatch, tmp_path):
    monkeypatch.delenv("PHASIC_SOURCE_DIR", raising=False)
    model = Graph.pmf_from_cpp(str(_write_model(tmp_path)))
    t = jnp.asarray([0.5, 1.0])
    got = np.asarray(model(jnp.asarray([2.0]), t))
    np.testing.assert_allclose(got, 2.0 * np.exp(-2.0 * np.asarray(t)), rtol=1e-2)


def test_root_is_a_path_with_the_variable(monkeypatch, tmp_path):
    monkeypatch.setenv("PHASIC_SOURCE_DIR", str(tmp_path))
    root = phasic._jit_source_root()
    assert isinstance(root, pathlib.Path)
    assert root == tmp_path


def test_missing_sources_raise_naming_the_root(monkeypatch, tmp_path):
    monkeypatch.setenv("PHASIC_SOURCE_DIR", str(tmp_path))
    with pytest.raises(RuntimeError) as ei:
        Graph.moments_from_graph(_param_graph(), nr_moments=2)
    msg = str(ei.value)
    assert str(tmp_path) in msg
    assert "PHASIC_SOURCE_DIR" in msg
    assert "src/c/phasic.c" in msg
    assert "pip install -e" not in msg


def test_missing_compiler_raises_clearly(monkeypatch):
    """shutil.which returning None gives a RuntimeError naming the compiler,
    not a TypeError. The compilers are cached for the process, so the cache is
    reset first (review 6 m2); monkeypatch restores it afterwards."""
    monkeypatch.delenv("PHASIC_SOURCE_DIR", raising=False)
    monkeypatch.setattr(phasic, "_JIT_COMPILERS", None)
    monkeypatch.setattr(shutil, "which", lambda *a, **k: None)
    with pytest.raises(RuntimeError, match=r"compiler, but 'cc' was not found on PATH"):
        Graph.moments_from_graph(_param_graph(), nr_moments=2)


# --------------------------------------------------------------------------
# The key: a changed tree recompiles, an unchanged one does not
# --------------------------------------------------------------------------

@pytest.fixture
def tree_copy(monkeypatch, tmp_path):
    root = tmp_path / "jit_copy"
    shutil.copytree(INSTALLED_JIT_ROOT, root)
    monkeypatch.setenv("PHASIC_SOURCE_DIR", str(root))
    return root


def _touch_source(root: pathlib.Path):
    p = root / "src" / "c" / "phasic.c"
    p.write_bytes(p.read_bytes() + b"\n/* phase 0c test: changed tree */\n")


def test_moments_from_graph_recompiles_after_a_changed_tree(tree_copy, link_spy):
    links, libs = link_spy
    t = jnp.asarray(THETA)
    v1 = np.asarray(Graph.moments_from_graph(_param_graph(), nr_moments=2)(t))
    assert len(links) == 1
    v2 = np.asarray(Graph.moments_from_graph(_param_graph(), nr_moments=2)(t))
    assert len(links) == 1, "an unchanged tree must reuse the library"
    assert libs[1] == libs[0]
    _touch_source(tree_copy)
    v3 = np.asarray(Graph.moments_from_graph(_param_graph(), nr_moments=2)(t))
    assert len(links) == 2, "a changed tree must build a new library"
    assert libs[2] != libs[0] and os.path.isfile(libs[2])
    assert v1.tobytes() == v2.tobytes() == v3.tobytes()


def test_pmf_from_cpp_recompiles_after_a_changed_tree(tree_copy, link_spy, tmp_path):
    links, libs = link_spy
    path = str(_write_model(tmp_path))
    theta, t = jnp.asarray([2.0]), jnp.asarray([0.5, 1.0])
    v1 = np.asarray(Graph.pmf_from_cpp(path)(theta, t))
    assert len(links) == 1
    v2 = np.asarray(Graph.pmf_from_cpp(path)(theta, t))
    assert len(links) == 1, "an unchanged tree must reuse the library"
    _touch_source(tree_copy)
    v3 = np.asarray(Graph.pmf_from_cpp(path)(theta, t))
    assert len(links) == 2, "a changed tree must build a new library"
    assert libs[-1] != libs[0]
    assert v1.tobytes() == v2.tobytes() == v3.tobytes()


def test_one_library_for_both_discrete_variants(monkeypatch, link_spy, tmp_path):
    """`discrete` is not part of the key: one library defines both entry
    points, so the second variant compiles nothing."""
    monkeypatch.delenv("PHASIC_SOURCE_DIR", raising=False)
    links, _ = link_spy
    path = str(_write_model(tmp_path, "jit_rule_both_variants"))
    cont = Graph.pmf_from_cpp(path, discrete=False)
    assert len(links) == 1
    disc = Graph.pmf_from_cpp(path, discrete=True)
    assert len(links) == 1
    assert np.all(np.isfinite(np.asarray(cont(jnp.asarray([2.0]), jnp.asarray([0.5, 1.0])))))
    pmf = np.asarray(disc(jnp.asarray([0.5]), jnp.asarray([1, 2, 3])))
    assert pmf.shape == (3,) and np.all(np.isfinite(pmf))


# --------------------------------------------------------------------------
# Library names (review 6 m1)
# --------------------------------------------------------------------------

def test_long_model_file_stem_compiles(monkeypatch, link_spy, tmp_path):
    """A 200-character stem used to make the library name exceed the 255-byte
    file-name limit (stem + 64-hex key); the stem is now sanitised and cut."""
    monkeypatch.delenv("PHASIC_SOURCE_DIR", raising=False)
    _, libs = link_spy
    path = str(_write_model(tmp_path, "m" * 200))
    model = Graph.pmf_from_cpp(path)
    t = jnp.asarray([0.5, 1.0])
    got = np.asarray(model(jnp.asarray([2.0]), t))
    np.testing.assert_allclose(got, 2.0 * np.exp(-2.0 * np.asarray(t)), rtol=1e-2)
    name = os.path.basename(libs[-1])
    assert len(name) <= 255
    assert name.startswith("user_model_" + "m" * 32 + "_")


# --------------------------------------------------------------------------
# Concurrent builders of one key (review 6 M1)
# --------------------------------------------------------------------------

# Runs in a fresh interpreter: forking the pytest process (JAX threads) is
# unsafe. N forked children, then N threads, each compile one never-built key
# at the same moment through _compile_wrapper_library (the children share the
# parent's artifact directory, as multiprocessing forks do), load the library
# and call it.
_RACE_SCRIPT = textwrap.dedent(r'''
    import ctypes, json, os, secrets, sys, threading
    import phasic

    N = int(sys.argv[1])
    CODE = r"""
    #include "phasiccpp.h"
    extern "C" double probe_val(void) {
        phasic::Graph g(1);
        auto s = g.starting_vertex();
        auto v = g.find_or_create_vertex({1});
        auto a = g.find_or_create_vertex({2});
        s.add_edge(v, 1.0);
        v.add_edge(a, 2.0);
        return g.expectation();
    }
    """

    def build(code):
        try:
            p = phasic._compile_wrapper_library(code, "racejit")
            lib = ctypes.CDLL(p)
            lib.probe_val.restype = ctypes.c_double
            return {"ok": True, "path": p, "value": lib.probe_val()}
        except BaseException as e:
            return {"ok": False, "error": f"{type(e).__name__}: {str(e)[-500:]}"}

    art = phasic._secure_artifact_dir()
    out = {"dir": art}

    # forked children, released together through a pipe
    code_f = CODE + f"// fork {secrets.token_hex(8)}\n"
    go_r, go_w = os.pipe()
    kids = []
    for i in range(N):
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r); os.close(go_w)
            os.read(go_r, 1)
            os.write(w, json.dumps(build(code_f)).encode())
            os.close(w)
            os._exit(0)
        os.close(w)
        kids.append((pid, r))
    os.write(go_w, b"x" * N)
    res = []
    for pid, r in kids:
        _, status = os.waitpid(pid, 0)
        data = b""
        while True:
            chunk = os.read(r, 65536)
            if not chunk:
                break
            data += chunk
        res.append(json.loads(data) if data else {"ok": False, "error": f"child died, status {status}"})
    out["fork"] = res

    # threads in one process, released together by a barrier
    code_t = CODE + f"// thread {secrets.token_hex(8)}\n"
    bar = threading.Barrier(N)
    tres = [None] * N
    def worker(i):
        bar.wait()
        tres[i] = build(code_t)
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(N)]
    for t in ts: t.start()
    for t in ts: t.join()
    out["thread"] = tres
    out["listing"] = sorted(os.listdir(art))
    print("RACE_RESULT " + json.dumps(out))
''')


def test_concurrent_builders_of_one_key(tmp_path):
    n = 4
    env = dict(os.environ)
    env.pop("PHASIC_SOURCE_DIR", None)
    script = tmp_path / "race.py"
    script.write_text(_RACE_SCRIPT)
    proc = subprocess.run([sys.executable, str(script), str(n)], capture_output=True,
                          text=True, env=env, timeout=540, cwd=str(tmp_path))
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RACE_RESULT ")]
    assert proc.returncode == 0 and len(lines) == 1, (proc.returncode, proc.stdout[-2000:],
                                                      proc.stderr[-3000:])
    out = json.loads(lines[0][len("RACE_RESULT "):])
    for kind in ("fork", "thread"):
        res = out[kind]
        assert len(res) == n
        assert all(r["ok"] for r in res), res
        assert len({r["path"] for r in res}) == 1, f"{kind}: builders loaded different libraries"
        assert all(r["value"] == 0.5 for r in res), res
    listing = out["listing"]
    assert [f for f in listing if f.endswith(".tmp")] == [], listing
    assert len([f for f in listing if f.endswith(".so")]) == 2, listing


# --------------------------------------------------------------------------
# Review 7 M2: nothing outside the source rule is compiled in
# --------------------------------------------------------------------------

_PROBE_CODE = r"""
#include "phasiccpp.h"
extern "C" double probe_val(void) {
    phasic::Graph g(1);
    auto s = g.starting_vertex();
    auto v = g.find_or_create_vertex({1});
    auto a = g.find_or_create_vertex({2});
    s.add_edge(v, 1.0);
    v.add_edge(a, 2.0);
    return g.expectation();
}
"""


def test_header_planted_in_the_temp_dir_is_not_compiled(monkeypatch, tmp_path):
    """The wrapper used to be written to the shared temp directory, and a
    quoted #include searches the including file's own directory first, so a
    phasiccpp.h planted there (world-writable /tmp on a shared node) was
    compiled in, outside the key and the source rule. The wrapper now goes
    into the process's own 0700 artifact directory."""
    import ctypes
    import secrets
    import tempfile
    monkeypatch.delenv("PHASIC_SOURCE_DIR", raising=False)
    shared = tmp_path / "shared_tmp"
    shared.mkdir()
    (shared / "phasiccpp.h").write_text('#error "PLANTED_HEADER_WAS_USED"\n')
    monkeypatch.setattr(tempfile, "tempdir", str(shared))
    code = _PROBE_CODE + f"// planted-header test {secrets.token_hex(8)}\n"
    path = phasic._compile_wrapper_library(code, "plantjit")
    lib = ctypes.CDLL(path)
    lib.probe_val.restype = ctypes.c_double
    assert lib.probe_val() == 0.5


# --------------------------------------------------------------------------
# Review 7 m2: pmf_from_cpp computes the key once per call
# --------------------------------------------------------------------------

def test_pmf_from_cpp_computes_the_key_once_per_call(monkeypatch, tmp_path):
    """The cache used to key on a second hash of the same inputs, so a file
    changed between the two hashes filed one key's library under another.
    It is now keyed on the library path, which embeds the one key."""
    monkeypatch.delenv("PHASIC_SOURCE_DIR", raising=False)
    calls = []
    real = phasic._jit_key

    def spy(*a, **k):
        calls.append(a)
        return real(*a, **k)

    monkeypatch.setattr(phasic, "_jit_key", spy)
    path = str(_write_model(tmp_path, "jit_rule_key_once"))
    Graph.pmf_from_cpp(path)
    assert len(calls) == 1
    model = Graph.pmf_from_cpp(path)
    assert len(calls) == 2
    t = jnp.asarray([0.5, 1.0])
    got = np.asarray(model(jnp.asarray([2.0]), t))
    np.testing.assert_allclose(got, 2.0 * np.exp(-2.0 * np.asarray(t)), rtol=1e-2)


# --------------------------------------------------------------------------
# Review 7 m3: a leftover PHASIC_SOURCE_DIR whose files differ from the
# installed tree is a WARNING (once per directory), not only an INFO line
# --------------------------------------------------------------------------

class _Warnings:
    """Collect WARNING records from the 'phasic' logger itself (phasic's
    loggers do not propagate, so caplog's root handler misses them)."""

    def __init__(self):
        import logging
        self.messages = []
        outer = self

        class _H(logging.Handler):
            def emit(self, record):
                outer.messages.append(record.getMessage())

        self._h = _H(logging.WARNING)
        self._log = logging.getLogger("phasic")

    def __enter__(self):
        self._log.addHandler(self._h)
        return self.messages

    def __exit__(self, *exc):
        self._log.removeHandler(self._h)


def _override_warnings(messages):
    return [m for m in messages if "PHASIC_SOURCE_DIR" in m and "differ" in m]


def test_override_with_changed_files_warns_once(tree_copy, monkeypatch):
    monkeypatch.setattr(phasic, "_JIT_OVERRIDE_WARNED", set(), raising=False)
    _touch_source(tree_copy)
    with _Warnings() as messages:
        k1 = phasic._jit_key("wrapper")
        k2 = phasic._jit_key("wrapper")
    got = _override_warnings(messages)
    assert len(got) == 1, messages
    msg = got[0]
    assert str(tree_copy) in msg and str(INSTALLED_JIT_ROOT) in msg
    assert "1 of 15 files differ (src/c/phasic.c)" in msg
    assert "unset PHASIC_SOURCE_DIR" in msg
    assert k1 == k2          # a notice only: the key (and so the build) is unchanged


def test_override_equal_to_the_installed_tree_does_not_warn(tree_copy, monkeypatch):
    monkeypatch.setattr(phasic, "_JIT_OVERRIDE_WARNED", set(), raising=False)
    with _Warnings() as messages:
        phasic._jit_key("wrapper")
    assert _override_warnings(messages) == []


def test_override_pointing_at_the_installed_tree_does_not_warn(monkeypatch):
    monkeypatch.setattr(phasic, "_JIT_OVERRIDE_WARNED", set(), raising=False)
    monkeypatch.setenv("PHASIC_SOURCE_DIR", str(INSTALLED_JIT_ROOT))
    with _Warnings() as messages:
        phasic._jit_key("wrapper")
    assert _override_warnings(messages) == []


def test_no_override_does_not_warn(monkeypatch):
    monkeypatch.setattr(phasic, "_JIT_OVERRIDE_WARNED", set(), raising=False)
    monkeypatch.delenv("PHASIC_SOURCE_DIR", raising=False)
    with _Warnings() as messages:
        phasic._jit_key("wrapper")
    assert _override_warnings(messages) == []
