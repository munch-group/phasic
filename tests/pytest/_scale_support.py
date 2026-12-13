"""Shared support for the scale tier (tests/pytest/test_scale_*.py).

Cluster plan plans-and-findings/cluster-dev-environment-plan.md §6 Batch 4.
The scale tests build models of typical production size (20k-280k vertices,
CLAUDE.md "Scale targets") and check the likelihood, the moments and the
gradient against a second computation. They need minutes and up to ~30 GB,
so they are marked `scale` AND skip unless PHASIC_SCALE_TESTS=1: a marker
alone does not keep them out of `-m "not slow"`. The cluster gate's scale
jobs set it (scripts/gate/slurm/gate_submit.sh --scale); GitHub CI and the
macOS run do not.

Second computations used here:
- lumped chains: the coalescent and two-island models' rates depend only on
  the number of lineages (per population), so their absorption time is that
  of a small chain on lineage counts (36 / 228 states), whose density,
  moments and derivatives scipy computes exactly (expm, expm_frechet,
  solves). This is a test oracle, independent of phasic.
- phasic's pybind path (graph.pdf, graph.moments), run in a separate,
  memory-capped process (run_capped): its tape cache alone takes ~23 GB on
  the 22k two-locus model, so it cannot share a process with the JAX model.
- the joint-probability table (graph.joint_prob_table()).

Run as a script (`python _scale_support.py child ...`) it is the child of
run_capped; see child_main.
"""
import json
import os
import re
import random
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
RUNCAP = os.path.join(ROOT, "scripts", "gate", "runcap.py")

SCALE_ON = os.environ.get("PHASIC_SCALE_TESTS") == "1"
requires_scale = pytest.mark.skipif(
    not SCALE_ON, reason="scale tier: set PHASIC_SCALE_TESTS=1 (the cluster gate's scale jobs do)")

# Positive control for the gate's resource report (scripts/gate/resources.py,
# plan §6 Batch 4 gate). 0 here. A control commit sets it to a positive number
# of MB: every scale test then holds that much extra, touched memory while it
# runs, and the report must show the increase. Never non-zero on a branch
# that is merged.
CONTROL_EXTRA_MB = 2000


@pytest.fixture
def scale_ballast():
    extra = None
    if CONTROL_EXTRA_MB > 0:
        extra = np.ones(CONTROL_EXTRA_MB * 1024 * 1024 // 8)
    yield
    del extra


class ScaleLimitReached(Exception):
    """A known scale limit was hit for the stated reason (strict xfail)."""


# pytest's global --timeout=600 (pyproject addopts) would fire before a scale
# test's own child timeout and SIGKILL the inner runcap, leaving its child
# without a watchdog. Every scale test sets this instead; CHILD_TIMEOUT < it.
TEST_TIMEOUT = 1800
CHILD_TIMEOUT = 1200


def memory_death(rc, cap, stderr):
    """Did a run_capped child end because of memory? True for a death by SIGSEGV
    or SIGABRT (what an exhausted RLIMIT_DATA gives today, OI-159), runcap's RSS
    kill, or a MemoryError / std::bad_alloc in its output. A timeout, another
    signal or an ordinary exception is not a memory death."""
    if re.match(r"\[runcap\] exit -(11|6),", cap) or re.match(r"\[runcap\] KILLED: RSS ", cap):
        return True
    return rc not in (0, None) and ("MemoryError" in stderr or "std::bad_alloc" in stderr)


def seed_all(n):
    # Graph.sample() seeds the C sampler from stdlib random, not numpy
    random.seed(n)
    np.random.seed(n)


def quantile_times(graph, theta, k, seed=2):
    """k times at the 5%..95% quantiles of 200 draws from graph at theta."""
    graph.update_weights(list(theta))
    seed_all(seed)
    draws = np.sort(np.asarray(graph.sample(200), dtype=float))
    return np.quantile(draws, np.linspace(0.05, 0.95, k))


# ------------------------------------------------------------------ lumped chains
def lumped_chain(family, n):
    """(initial vector, [dS/dtheta_j]) of the lumped sub-generator S(theta) = sum_j theta_j S_j.

    coalescent: states k = n..2 lineages, k -> k-1 at theta*k(k-1)/2.
    two_island: states (a, b) lineages in population 1 and 2, a + b = 2..n, start (n, 0);
    coalescence theta0 * C(a,2) / C(b,2) within a population, migration theta1 per lineage.
    The two lumpings match coalescent_graph / two_island_graph in
    tests/pytest/test_notebook_model_recovery.py: every total rate there depends only on
    these counts."""
    if family == "coalescent":
        states = list(range(n, 1, -1))
        trans = [(k, k - 1, np.array([k * (k - 1) / 2.0])) for k in states]
        start, dim = n, 1
    elif family == "two_island":
        states = [(a, tot - a) for tot in range(n, 1, -1) for a in range(tot, -1, -1)]
        trans = []
        for a, b in states:
            if a >= 2:
                trans.append(((a, b), (a - 1, b), np.array([a * (a - 1) / 2.0, 0.0])))
            if b >= 2:
                trans.append(((a, b), (a, b - 1), np.array([b * (b - 1) / 2.0, 0.0])))
            if a >= 1:
                trans.append(((a, b), (a - 1, b + 1), np.array([0.0, float(a)])))
            if b >= 1:
                trans.append(((a, b), (a + 1, b - 1), np.array([0.0, float(b)])))
        start, dim = (n, 0), 2
    else:
        raise ValueError(family)
    ix = {s: i for i, s in enumerate(states)}
    m = len(states)
    parts = [np.zeros((m, m)) for _ in range(dim)]
    for s, t, coef in trans:
        for j in range(dim):
            parts[j][ix[s], ix[s]] -= coef[j]
            if t in ix:                       # else: absorbed (one lineage left)
                parts[j][ix[s], ix[t]] += coef[j]
    alpha = np.zeros(m)
    alpha[ix[start]] = 1.0
    return alpha, parts


def lumped_reference(alpha, parts, theta, times):
    """Density at times, [E T, E T^2], and their theta-derivatives, exactly.

    Returns f (k,), m (2,), df (k, P), dm (2, P)."""
    import scipy.linalg as sl
    S = sum(t * p for t, p in zip(theta, parts))
    one = np.ones(len(alpha))
    exit_ = -S @ one
    A = -S
    a1 = np.linalg.solve(A, one)
    a2 = np.linalg.solve(A, a1)
    m = np.array([alpha @ a1, 2.0 * alpha @ a2])
    f = np.array([alpha @ sl.expm(S * t) @ exit_ for t in times])
    P = len(parts)
    df = np.zeros((len(times), P))
    dm = np.zeros((2, P))
    for j, D in enumerate(parts):
        dexit = -D @ one
        for k, t in enumerate(times):
            E, L = sl.expm_frechet(S * t, D * t)
            df[k, j] = alpha @ L @ exit_ + alpha @ E @ dexit
        # d(A^-1) = A^-1 D A^-1, with A = -S and dA = -D
        dm[0, j] = alpha @ np.linalg.solve(A, D @ a1)
        dm[1, j] = 2.0 * (alpha @ np.linalg.solve(A, D @ a2)
                          + alpha @ np.linalg.solve(A, np.linalg.solve(A, D @ a1)))
    return f, m, df, dm


def loss_reference(f, m, df, dm):
    """Gradient of L = sum log f + m1 + m2, and its scale: the summed absolute
    per-term contributions (near a maximum L's gradient is a small difference
    of large terms, so errors are judged against this scale, not the total)."""
    terms = np.vstack([df / f[:, None], dm])
    return terms.sum(0), np.abs(terms).sum(0)


# ------------------------------------------------------------------ capped child
def run_capped(args, mb, timeout):
    """Run `python _scale_support.py child ARGS` under scripts/gate/runcap.py.

    Returns (exit code, [stage dicts], runcap's last line, stderr). The child prints one
    JSON line per finished stage, so a child killed or crashed at a memory cap
    still shows how far it got."""
    cmd = [sys.executable, RUNCAP, "--mb", str(mb), "--timeout", str(timeout), "--",
           sys.executable, os.path.abspath(__file__), "child", *map(str, args)]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    stages = []
    for line in r.stdout.splitlines():
        if line.startswith("{"):
            try:
                stages.append(json.loads(line))
            except ValueError:
                pass
    cap = [l for l in r.stderr.splitlines() if l.startswith("[runcap]")]
    return r.returncode, stages, (cap[-1] if cap else r.stderr[-2000:]), r.stderr


def _emit(stage, **kw):
    print(json.dumps({"stage": stage, **kw}), flush=True)


def child_main(argv):
    """child FAMILY N THETA(comma) WHAT [K]

    WHAT = pybind_reference: graph.pdf at K quantile times, graph.moments(2), and
      the central difference (relative step 1e-4) of L = sum log pdf + m1 + m2
      per parameter, all on phasic's pybind path.
    WHAT = exact_moment_grad: the JAX model with exact_moment_grad=True; stages
      'forward' and then 'exact_grad'.
    WHAT = forward: the default JAX model (FD gradient); stage 'forward'."""
    family, n, theta, what = argv[0], int(argv[1]), [float(x) for x in argv[2].split(",")], argv[3]
    k = int(argv[4]) if len(argv) > 4 else 5
    sys.path.insert(0, HERE)
    import test_notebook_model_recovery as M
    build = {"coalescent": M.coalescent_graph, "two_island": M.two_island_graph,
             "two_locus": M.two_locus_arg}[family]
    g = build(n)
    _emit("build", vertices=g.vertices_length())
    times = quantile_times(g, theta, k)
    _emit("times")
    if what == "pybind_reference":
        def at(th):
            g.update_weights(list(th))
            f = np.asarray(g.pdf(times), dtype=float)
            mm = np.asarray(g.moments(2), dtype=float).ravel()[:2]
            return f, mm
        f, mm = at(theta)
        _emit("reference", times=times.tolist(), f=f.tolist(), m=mm.tolist())
        grad = []
        for j in range(len(theta)):
            h = 1e-4 * theta[j]
            vals = []
            for sgn in (1.0, -1.0):
                th = list(theta)
                th[j] += sgn * h
                f2, m2 = at(th)
                vals.append(float(np.log(f2).sum() + m2.sum()))
            grad.append((vals[0] - vals[1]) / (2 * h))
        _emit("central_difference", grad=grad)
        return
    import jax
    import jax.numpy as jnp
    from phasic import Graph
    model = Graph.pmf_and_moments_from_graph(
        g, nr_moments=2, exact_moment_grad=(what == "exact_moment_grad"),
        param_domains=["positive"] * len(theta))
    _emit("model")
    th, tj = jnp.asarray(theta), jnp.asarray(times)
    f, mm = jax.block_until_ready(model(th, tj))
    _emit("forward", f=np.asarray(f).tolist(), m=np.asarray(mm).tolist())
    if what == "exact_moment_grad":
        def loss(t):
            p, q = model(t, tj)
            return jnp.sum(jnp.log(p)) + jnp.sum(q)
        gv = jax.block_until_ready(jax.grad(loss)(th))
        _emit("exact_grad", grad=np.asarray(gv).tolist())


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "child":
        child_main(sys.argv[2:])
    else:
        sys.exit("usage: _scale_support.py child FAMILY N THETA WHAT [K]")


def model_values(graph, theta, times, exact_moment_grad):
    """The default SVGD likelihood model (pmf_and_moments_from_graph, nr_moments=2):
    density at times, moments, and the gradient of L = sum log f + m1 + m2."""
    import jax
    import jax.numpy as jnp
    from phasic import Graph
    model = Graph.pmf_and_moments_from_graph(
        graph, nr_moments=2, exact_moment_grad=exact_moment_grad,
        param_domains=["positive"] * len(theta))
    th, tj = jnp.asarray(theta, dtype=jnp.float64), jnp.asarray(times)
    f, m = jax.block_until_ready(model(th, tj))

    def loss(t):
        p, q = model(t, tj)
        return jnp.sum(jnp.log(p)) + jnp.sum(q)
    g = jax.block_until_ready(jax.grad(loss)(th))
    return np.asarray(f), np.asarray(m), np.asarray(g)


def off_granularity_jump(theta, max_rate_coef):
    """Distance of 2 * max exit rate from the nearest integer (see GRANULARITY_JUMP)."""
    v = 2.0 * theta * max_rate_coef
    return abs(v - round(v))


# Above an exit rate of 512 the default pdf's granularity is int(2 * max exit
# rate(theta)) (phasic.c auto-granularity), so the density jumps where that
# product crosses an integer. With integer rate coefficients an integer theta
# (the recovery tests' true value 7.0) sits exactly on a jump, and the FD
# gradient there is jump / (2 h): measured -2548 against a closed form of 0.002
# on the 21,638-vertex coalescent (cluster findings, Batch 4 de-risk; OPEN-ITEMS).
# The scale tests therefore evaluate at a theta whose 2 * max rate is far from an
# integer; that defect is tracked separately, not hidden here.
GRANULARITY_JUMP = "OI-161"
