#!/usr/bin/env python3
"""Codec latency baseline (refactor phase 1, §4.10 of
plans-and-findings/core-ssot-p1-inventory-gates-plan.md).

Pinned model: the two-locus ARG built with a ``StateIndexer`` layout
(``descendants`` = {loc1, loc2}) and its Python callback, the model of
``experiments/dr_d1_e0_scale.py``'s ``build_two_locus`` (copied here so
the pin does not move with that file). ``--size`` is the number of
samples: 10 gives 59,522 vertices; the ~600k size is recorded with its
vertex count.

  codec_latency.py --size N [--reps R] [--out FILE] [--tag T]

Per repetition, in this order, each a fresh graph build in this process:

1. ``plain``: the build with nothing wrapped (the total build time).
2. ``counted``: the build with every scalar ``StateIndexer`` call the
   callback makes (``index_to_props``, ``props_to_index`` and the
   ``state_length`` property) wrapped by a counting timer: call count and
   the summed time inside the calls. Only the outermost call counts
   (re-entrant calls are inside its time).
3. ``calibration``: the same timer around a no-op, called as many times as
   the counted build made codec calls; its total is the wrapper's own
   overhead, recorded beside the numbers (phase 6 compares like with
   like: its codec time minus its calibration against this one's).

One JSON line per repetition, with the node, CPU and commit as bench.py
records them. Run it under scripts/gate/runcap.py with a memory cap.
"""
import argparse
import json
import os
import socket
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench  # noqa: E402  (node, CPU, RSS and commit helpers)

CALLS = ("index_to_props", "props_to_index", "state_length")


def build_two_locus(nr_samples):
    from phasic import Graph, Property, StateIndexer

    indexer = StateIndexer(descendants=[
        Property("loc1", max_value=nr_samples),
        Property("loc2", max_value=nr_samples),
    ])
    initial = [0] * indexer.state_length
    initial[indexer.props_to_index(loc1=1, loc2=1)] = nr_samples

    def two_locus_arg(state, indexer=None):
        transitions = []
        if state.sum() <= 1:
            return transitions
        for i in range(indexer.state_length):
            if state[i] == 0:
                continue
            pi = indexer.index_to_props(i)
            for j in range(i, indexer.state_length):
                if state[j] == 0:
                    continue
                pj = indexer.index_to_props(j)
                same = int(i == j)
                if same and state[i] < 2:
                    continue
                if not same and (state[i] < 1 or state[j] < 1):
                    continue
                child = state.copy()
                child[i] -= 1
                child[j] -= 1
                loc1 = pi.descendants.loc1 + pj.descendants.loc1
                loc2 = pi.descendants.loc2 + pj.descendants.loc2
                if loc1 <= nr_samples and loc2 <= nr_samples:
                    child[indexer.props_to_index(loc1=loc1, loc2=loc2)] += 1
                    transitions.append([
                        child,
                        [state[i] * (state[j] - same) / (1 + same), 0],
                    ])
            if state[i] > 0 and pi.descendants.loc1 > 0 and pi.descendants.loc2 > 0:
                child = state.copy()
                child[i] -= 1
                child[indexer.props_to_index(loc1=pi.descendants.loc1, loc2=0)] += 1
                child[indexer.props_to_index(loc1=0, loc2=pi.descendants.loc2)] += 1
                transitions.append([child, [0, 1]])
        return transitions

    return Graph(two_locus_arg, ipv=initial, indexer=indexer)


class Counter:
    def __init__(self):
        self.n = {k: 0 for k in CALLS}
        self.ns = {k: 0 for k in CALLS}
        self.depth = 0

    def wrap(self, name, fn):
        clock = time.perf_counter_ns

        def w(*a, **k):
            if self.depth:
                return fn(*a, **k)
            self.depth = 1
            t = clock()
            try:
                return fn(*a, **k)
            finally:
                self.ns[name] += clock() - t
                self.n[name] += 1
                self.depth = 0
        return w


def counted_build(size):
    from phasic import StateIndexer
    c = Counter()
    orig = {k: StateIndexer.__dict__[k] for k in CALLS}
    try:
        StateIndexer.index_to_props = c.wrap("index_to_props", orig["index_to_props"])
        StateIndexer.props_to_index = c.wrap("props_to_index", orig["props_to_index"])
        StateIndexer.state_length = property(c.wrap("state_length", orig["state_length"].fget))
        t = time.perf_counter()
        g = build_two_locus(size)
        total = time.perf_counter() - t
    finally:
        for k, v in orig.items():
            setattr(StateIndexer, k, v)
    return g, total, c


def calibration(n_calls):
    c = Counter()
    noop = c.wrap("index_to_props", lambda *a, **k: None)
    t = time.perf_counter()
    for _ in range(n_calls):
        noop()
    loop = time.perf_counter() - t
    return c.ns["index_to_props"] / 1e9, loop


def run(size, rep):
    t = time.perf_counter()
    g = build_two_locus(size)
    plain_s = time.perf_counter() - t
    vertices = g.vertices_length()
    del g
    g, counted_s, c = counted_build(size)
    del g
    n_total = sum(c.n.values())
    codec_s = sum(c.ns.values()) / 1e9
    cal_inside_s, cal_loop_s = calibration(n_total)
    return {
        "model": "codec_twolocus", "size": size, "rep": rep, "vertices": vertices,
        "build_plain_s": plain_s, "build_counted_s": counted_s,
        "codec_s": codec_s, "codec_calls": n_total,
        "per_call": {k: {"calls": c.n[k], "s": c.ns[k] / 1e9,
                         "us_per_call": (c.ns[k] / c.n[k] / 1e3) if c.n[k] else None}
                     for k in CALLS},
        "calibration_s": cal_inside_s, "calibration_loop_s": cal_loop_s,
        "codec_minus_calibration_s": codec_s - cal_inside_s,
        "codec_share_of_plain": (codec_s - cal_inside_s) / plain_s,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--out")
    p.add_argument("--tag", default="")
    a = p.parse_args(argv)
    import phasic
    for rep in range(a.reps):
        rec = run(a.size, rep)
        rec.update(peak_rss_mb=round(bench._peak_rss_mb(), 1), tag=a.tag,
                   tree=bench.REPO, commit=bench._commit(bench.REPO),
                   phasic_file=phasic.__file__, node=socket.gethostname(),
                   cpu=bench._cpu_model(), slurm_job=os.environ.get("SLURM_JOB_ID"),
                   cpus=len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count(),
                   time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        line = json.dumps(rec)
        if a.out:
            with open(a.out, "a") as f:
                f.write(line + "\n")
        print(line, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
