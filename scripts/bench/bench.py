#!/usr/bin/env python3
"""Benchmark tool for the core-engine refactor (refactor phase 1, §4.9 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

Two commands:

  bench.py one  --model M --size N [--reps R] [--out FILE] [--tag T]
      Run in THIS interpreter: build the model once (construction time),
      then R timed measurements, each on a fresh clone; append one JSON line
      to FILE (or stdout).

  bench.py pair --a TREE_A --b TREE_B --model M --size N [--n 5] [--reps 1]
                --out FILE [--mb 12000] [--timeout 3600]
      Interleave A, B, A, B ... (n runs per side). Each run is one process
      of `bench.py one` with that tree's interpreter
      (TREE/.pixi/envs/default/bin/python, so each side imports its own
      installed phasic), under scripts/gate/runcap.py. A == B gives an A/A
      run (the noise floor).

Recorded per run: model, size, side, tree, commit, node, CPU model,
vertices, construction seconds, the timed seconds (list and median),
peak RSS (MB), the read-out value (float.hex) and, for parameterized
models, the bytes of the saved parameterized tape.

Models (``--model``): see MODELS below. ``coal``, ``island``, ``twolocus``
time ``update_weights`` + ``expectation()`` on a fresh clone (elimination
plus read-out); ``island_c`` and ``twolocus_c`` are the same cyclic models built with
constant rates (c . [1, 0.5]) and time ``expectation()`` on a fresh clone,
as phase 0b did (their parameterized tapes exceed job caps, OI-160);
``jointprob`` times ``joint_prob_graph`` construction;
``svgd_coal``, ``svgd_joint``, ``svgd_epoch`` (continuous joint-prob graph,
three epochs, exposure) and ``svgd_formula`` (the coalescent with
``weight_formula``) time one SVGD iteration through the FFI,
measured as (t(k2) - t(k1)) / (k2 - k1) iterations so compilation and
setup cancel.

Self-test hook: ``BENCH_SLEEP_S=<seconds>`` adds a sleep inside the timed
section (used by selftest.py to show compare.py flags a slowed side).
"""
import argparse
import json
import os
import platform
import resource
import socket
import statistics
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RUNCAP = os.path.join(REPO, "scripts", "gate", "runcap.py")


def _cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True).stdout.strip()
    except OSError:
        return platform.processor()


def _peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 1024.0 if sys.platform.startswith("linux") else r / 1048576.0


def _sleep_hook():
    s = float(os.environ.get("BENCH_SLEEP_S", "0") or 0)
    if s > 0:
        time.sleep(s)


def _models():
    """Builders imported from the test tree of the running checkout."""
    sys.path.insert(0, os.path.join(REPO, "tests", "pytest"))
    import test_notebook_model_recovery as M  # noqa: E402
    return M


def _param_tape_bytes(g):
    try:
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "tape.bin")
            g._save_param_compute_graph(p)
            return os.path.getsize(p)
    except Exception:
        return None


def _elim(build, theta_of):
    """Construction, then timed update_weights + expectation on clones."""
    t0 = time.perf_counter()
    g = build()
    build_s = time.perf_counter() - t0
    theta = theta_of(g)

    def one():
        c = g.clone()
        t = time.perf_counter()
        c.update_weights(theta)
        v = c.expectation()
        _sleep_hook()
        return time.perf_counter() - t, v, c
    return g, build_s, one


def _constant(builder, theta, modules=()):
    """Build the model with every coefficient-vector edge turned into the
    constant rate c . theta, by wrapping the callback the builder passes to
    phasic.Graph (as refactor phase 0b benchmarked the cyclic families on
    constant graphs: their parameterized tapes exceed the job caps, OI-160)."""
    import functools
    import numpy as np
    import phasic
    real = phasic.Graph

    def wrap(cb):
        @functools.wraps(cb)
        def w(*a, **k):
            out = []
            for item in cb(*a, **k):
                st, c = item[0], item[1]
                if len(item) == 3 and len(item[2]) > 0 and np.ndim(item[1]) == 0:
                    # decorated callback (with_ipv): [state, unused, coefficients];
                    # the IPV rows (empty state) carry [] and pass unchanged
                    out.append([st, float(np.dot(np.asarray(item[2], dtype=float), theta[:len(item[2])])), []])
                    continue
                if isinstance(c, (list, tuple, np.ndarray)):
                    c = float(np.dot(np.asarray(c, dtype=float), theta[:len(c)]))
                out.append([st, c] + list(item[2:]))
            return out
        return w

    def factory(cb, *a, **k):
        return real(wrap(cb) if callable(cb) else cb, *a, **k)
    saved = [(m, getattr(m, "Graph", None)) for m in modules]
    phasic.Graph = factory
    for m, _ in saved:
        m.Graph = factory
    try:
        return builder()
    finally:
        phasic.Graph = real
        for m, old in saved:
            m.Graph = old


def run_one(model, size, reps):
    M = _models()
    import numpy as np
    rec = {"model": model, "size": size}
    if model in ("coal", "island", "twolocus"):
        build = {"coal": M.coalescent_graph, "island": M.two_island_graph,
                 "twolocus": M.two_locus_arg}[model]
        g, build_s, one = _elim(lambda: build(size),
                                lambda g: [1.0] * g.param_length())
        times, value, last = [], None, None
        for _ in range(reps):
            t, value, last = one()
            times.append(t)
        rec.update(vertices=g.vertices_length(), build_s=build_s,
                   value=float(value).hex(),
                   param_tape_bytes=_param_tape_bytes(last))
    elif model in ("island_c", "twolocus_c"):
        build = {"island_c": M.two_island_graph, "twolocus_c": M.two_locus_arg}[model]
        th = np.array([1.0, 0.5])
        t0 = time.perf_counter()
        g = _constant(lambda: build(size), th, modules=(M,))
        build_s = time.perf_counter() - t0
        if g.parameterized():  # param_length() is 1, not 0, on a constant graph
            raise SystemExit(f"{model}: constant build still has parameterized edges")
        times, value = [], None
        for _ in range(reps):
            c = g.clone()
            t = time.perf_counter()
            value = c.expectation()
            _sleep_hook()
            times.append(time.perf_counter() - t)
        rec.update(vertices=g.vertices_length(), build_s=build_s, value=float(value).hex())
    elif model == "jointprob":
        size_n, limit = (size if isinstance(size, list) else [size, 4])
        graph, indexer = M.coalescent_indexed(size_n)
        times, jpg = [], None
        for _ in range(reps):
            t = time.perf_counter()
            jpg = graph.joint_prob_graph(indexer, reward_limit=limit,
                                         event_rate_coefficient=M.MUTATION_RATE)
            _sleep_hook()
            times.append(time.perf_counter() - t)
        rec.update(vertices=jpg.vertices_length(), build_s=None, value=None)
    elif model in ("svgd_coal", "svgd_joint", "svgd_epoch", "svgd_formula"):
        # per-iteration time = (fit(k2) - fit(k1)) / (k2 - k1): each svgd() call
        # has a fixed setup cost, so the gap must be wide enough that the
        # iterations dominate its noise (a 4-iteration gap gave negative times)
        k1, k2 = 2, 42
        if model == "svgd_coal":
            g = M.coalescent_graph(size)
            M.seed_all(1)
            data = np.asarray(g.sample(200), dtype=float)
            kw = {}
        elif model == "svgd_formula":
            # the coalescent in formula mode, rate = c0 * t0^2: nonlinear in
            # theta but equal to the linear rates at the data's theta = 1.
            # (c0*t0)^2 squared the rates (max 2025 vs 45), and the
            # uniformization cost follows the largest rate: profiled in
            # phase 1 Batch 0, formula mode itself costs nothing extra.
            g = M.coalescent_graph(size)
            g.update_weights([1.0])
            M.seed_all(1)
            data = np.asarray(g.sample(200), dtype=float)
            g.weight_formula = "c0*t0*t0"
            kw = {"theta_dim": 1, "positive_params": True}
        elif model == "svgd_epoch":
            # continuous joint-prob graph, three epochs, per-observation
            # exposure on the mutation slot (test_exposure_daisy_chain's shape)
            from phasic import LogGaussPrior
            size_n, limit = (size if isinstance(size, list) else [size, 4])
            graph, indexer = M.coalescent_indexed(size_n)
            g = graph.joint_prob_graph(indexer, reward_limit=limit,
                                       event_rate_coefficient=M.MUTATION_RATE, discrete=False)
            dg = graph.joint_prob_graph(indexer, reward_limit=limit,
                                        event_rate_coefficient=M.MUTATION_RATE)
            data = M.sample_joint_observations(
                dg, M.JOINT_TRUE, 50, np.random.default_rng(17))
            del dg
            kw = {"fixed": [(1, M.MUTATION_RATE)],
                  "prior": LogGaussPrior(ci=[1 / 50_000, 1 / 2000]),
                  "epoch_starts": [0, 0.05371094, 0.15234375],
                  # 5 distinct exposure values: the per-iteration cost is
                  # linear in the number of distinct values (one daisy
                  # chain per particle and value, times the FD probes);
                  # 50 distinct values made one iteration 3.3 s at 168 v
                  "exposure": list(np.random.default_rng(0).choice([0.6, 0.9, 1.2, 1.5, 1.8], len(data))),
                  "exposure_param_index": 1}
        else:
            size_n, limit = (size if isinstance(size, list) else [size, 4])
            graph, indexer = M.coalescent_indexed(size_n)
            g = graph.joint_prob_graph(indexer, reward_limit=limit,
                                       event_rate_coefficient=M.MUTATION_RATE)
            data = M.sample_joint_observations(
                g, M.JOINT_TRUE, 200, np.random.default_rng(17))
            kw = {"fixed": [(1, M.MUTATION_RATE)]}

        def fit(k):
            M.seed_all(3)
            t = time.perf_counter()
            g.svgd(data, n_iterations=k, n_particles=20,
                   learning_rate=0.01, progress=False, **kw)
            return time.perf_counter() - t
        times, raw = [], []
        fit(k1)  # warm-up: compilation and caches, not timed
        for _ in range(reps):
            a = fit(k1)
            b = fit(k2)
            _sleep_hook()
            times.append((b - a) / (k2 - k1))
            raw.append([a, b])
        rec.update(vertices=g.vertices_length(), build_s=None, value=None,
                   fit_s=raw, k=[k1, k2])
    else:
        raise SystemExit(f"unknown model {model!r}")
    rec.update(times_s=times, median_s=statistics.median(times),
               peak_rss_mb=round(_peak_rss_mb(), 1))
    return rec


def _commit(tree):
    try:
        return subprocess.run(["git", "-C", tree, "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def cmd_one(a):
    size = json.loads(a.size)
    rec = run_one(a.model, size, a.reps)
    import phasic
    rec.update(tag=a.tag, tree=REPO, commit=_commit(REPO),
               phasic_file=phasic.__file__, node=socket.gethostname(),
               cpu=_cpu_model(), slurm_job=os.environ.get("SLURM_JOB_ID"),
               cpus=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
               time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    line = json.dumps(rec)
    if a.out:
        with open(a.out, "a") as f:
            f.write(line + "\n")
    print(line, flush=True)


def cmd_pair(a):
    sides = [("A", os.path.abspath(a.a)), ("B", os.path.abspath(a.b))]
    for i in range(a.n):
        for side, tree in sides:
            py = os.path.join(tree, ".pixi", "envs", "default", "bin", "python")
            script = os.path.join(tree, "scripts", "bench", "bench.py")
            if not os.path.exists(script):  # tree older than this tool
                script = os.path.abspath(__file__)
            env = dict(os.environ)
            env.pop("PHASIC_SOURCE_DIR", None)
            if side == "B" and a.sleep_b:
                env["BENCH_SLEEP_S"] = str(a.sleep_b)
            else:
                env.pop("BENCH_SLEEP_S", None)
            # run from the tree so the builders come from that tree
            cmd = [sys.executable, RUNCAP, "--mb", str(a.mb), "--timeout",
                   str(a.timeout), "--", py, "-I", script, "one",
                   "--model", a.model, "--size", a.size, "--reps",
                   str(a.reps), "--out", os.path.abspath(a.out),
                   "--tag", f"{a.tag}:{side}:{i}"]
            r = subprocess.run(cmd, env=env, cwd=tree)
            if r.returncode != 0:
                print(f"run {side}{i} failed rc={r.returncode}", file=sys.stderr)
                return r.returncode
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("one")
    o.add_argument("--model", required=True)
    o.add_argument("--size", required=True, help="JSON: 43 or [9, 4]")
    o.add_argument("--reps", type=int, default=1)
    o.add_argument("--out")
    o.add_argument("--tag", default="")
    q = sub.add_parser("pair")
    q.add_argument("--a", required=True)
    q.add_argument("--b", required=True)
    q.add_argument("--model", required=True)
    q.add_argument("--size", required=True)
    q.add_argument("--n", type=int, default=5)
    q.add_argument("--reps", type=int, default=1)
    q.add_argument("--out", required=True)
    q.add_argument("--tag", default="pair")
    q.add_argument("--mb", type=int, default=12000)
    q.add_argument("--timeout", type=int, default=3600)
    q.add_argument("--sleep-b", type=float, default=0.0,
                   help="self-test only: slow side B by this many seconds")
    a = p.parse_args(argv)
    if a.cmd == "one":
        cmd_one(a)
        return 0
    return cmd_pair(a)


if __name__ == "__main__":
    sys.exit(main())
