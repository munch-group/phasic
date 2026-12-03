"""In-process heap-perturbation harness (refactor phase 0b, rule R14).

Why: phasic used to order edges by vertex ADDRESS in the constant-rate
elimination and the reward transform (``arr_c_cmp``, removed in phase 0b), so
read-outs depended on where the allocator happened to put each vertex. A
bit-identity check that builds both sides in one quiet process can miss that,
because a quiet process tends to repeat the same address order. This harness
scrambles the allocator between builds so address-dependent code shows more
than one bit pattern.

- ``perturb(state)``: allocate numpy buffers and libc ``malloc`` blocks in the
  16-96 byte size classes that ``ptd_vertex`` (48 bytes) and ``ptd_edge`` use,
  keep them alive and free a random half, so later allocations land in holes.
- ``patterns(fn, k, seed)``: the digests of ``fn()`` over ``k`` perturbed
  rounds (``fn`` must BUILD its model, since addresses are fixed at build time).
- ``subprocess_digest(snippet)``: the digest printed by a fresh interpreter.

The harness uses its own ``random.Random`` and ``np.random.Generator``; it
never touches the global ``random`` / ``np.random`` state (test seeding,
``tests/pytest/_seeding_plugin.py``). Every buffer is released when
``patterns`` returns.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import os
import random
import struct
import subprocess
import sys

import numpy as np

_libc = ctypes.CDLL(ctypes.util.find_library("c"))
_libc.malloc.restype = ctypes.c_void_p
_libc.malloc.argtypes = [ctypes.c_size_t]
_libc.free.argtypes = [ctypes.c_void_p]
_libc.free.restype = None

SIZE_CLASSES = (16, 24, 32, 48, 64, 96)


class PerturbState:
    """Buffers kept alive by the perturbation; ``release()`` frees them all."""

    def __init__(self, seed):
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.np_keep = []
        self.c_keep = []

    def release(self):
        for p in self.c_keep:
            _libc.free(p)
        self.c_keep = []
        self.np_keep = []


def perturb(state):
    """One perturbation step (allocations kept alive in ``state``)."""
    rng = state.rng
    for _ in range(rng.randint(1, 400)):
        n = int(state.np_rng.integers(1, 5000))
        state.np_keep.append(np.empty(n))
    for _ in range(rng.randint(50, 2000)):
        p = _libc.malloc(rng.choice(SIZE_CLASSES))
        if p:
            state.c_keep.append(p)
    # Free a random 30-70% of the kept blocks EVERY round, in random order:
    # measured in phase 0b Batch 0.2, a round without frees leaves later
    # allocations in fresh, monotone memory (no scrambling at all).
    if state.c_keep:
        rng.shuffle(state.c_keep)
        n = int(len(state.c_keep) * rng.uniform(0.3, 0.7))
        for p in state.c_keep[:n]:
            _libc.free(p)
        del state.c_keep[:n]
    if len(state.np_keep) > 4000:
        del state.np_keep[: len(state.np_keep) // 2]


def noop_perturb(state):
    """Control for the self-test: same call shape, allocates nothing."""
    state.rng.random()


def digest(x):
    """sha1 prefix over the bit patterns (or bytes / repr) of ``x``."""
    if isinstance(x, (bytes, bytearray)):
        b = bytes(x)
    elif isinstance(x, str):
        b = x.encode()
    else:
        try:
            a = np.atleast_1d(np.asarray(x, dtype=np.float64)).ravel()
            b = b"".join(struct.pack("<d", float(v)) for v in a)
        except (TypeError, ValueError):
            b = repr(x).encode()
    return hashlib.sha1(b).hexdigest()[:16]


def patterns(fn, k, seed, perturb_fn=perturb):
    """Digests of ``fn()`` over ``k`` rounds, each after a perturbation."""
    state = PerturbState(seed)
    out = []
    try:
        for _ in range(k):
            perturb_fn(state)
            out.append(digest(fn()))
    finally:
        state.release()
    return out


def subprocess_digest(snippet, env=None, timeout=900):
    """Run ``snippet`` (which must print one digest line last) in a fresh
    interpreter; return that line."""
    e = dict(os.environ)
    if env:
        e.update(env)
    here = os.path.dirname(os.path.abspath(__file__))
    e["PYTHONPATH"] = here + os.pathsep + e.get("PYTHONPATH", "")
    r = subprocess.run([sys.executable, "-c", snippet], capture_output=True,
                       text=True, env=e, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"subprocess failed ({r.returncode}):\n{r.stderr[-2000:]}")
    return r.stdout.strip().splitlines()[-1]


def out_of_order_fraction(n=200, size=48):
    """Allocate ``n`` blocks of ``size`` bytes (no frees in between) and return
    the fraction of consecutive pairs whose addresses DECREASE, i.e. how far
    the address order departs from the allocation order, plus the pointers
    (caller frees). A quiet macOS heap gives ~0.02 (slab boundaries only)."""
    ptrs = [_libc.malloc(size) for _ in range(n)]
    a = np.asarray(ptrs, dtype=np.uint64)
    return float(np.mean(a[1:] < a[:-1])), ptrs


def free_all(ptrs):
    for p in ptrs:
        if p:
            _libc.free(p)
