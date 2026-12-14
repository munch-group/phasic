"""pytest plugin: run one part of a test file split by test id (cluster plan D-7).

Loaded by run_suite.sh (``-p gate_split`` with this folder on PYTHONPATH)
only for a file given with ``--split F=K``. Environment, all required:

- PHASIC_GATE_SPLIT=i/K        the part to run (1 <= i <= K)
- PHASIC_GATE_SPLIT_DURATIONS  JSON {node id: seconds} used to balance parts
- PHASIC_GATE_SPLIT_REPORT     path of the JSON report written at collection

After every other deselection (``-m``, ``-k``; this hook runs last) the
remaining tests are assigned greedily, longest first (ties by node id), to
the lightest part; a test missing from the durations gets their median (1 s
if none are known). Every part process collects the same tests, so the K
parts are disjoint and together hold every selected test. The kept tests
run in their usual order. Seeds do not depend on which tests run
(tests/pytest/_seeding_plugin.py seeds from the node id).

The report holds the part, the count and sha256 of ALL selected node ids
(before the split) and the node ids this part kept; merge_shards.py refuses
to join parts whose counts or hashes differ, overlap or miss a test.
"""
import hashlib
import json
import os
import statistics

import pytest


def _env(name):
    v = os.environ.get(name)
    if not v:
        raise pytest.UsageError(f"gate_split: {name} is not set")
    return v


def partition(nodeids, durations, k):
    """List of k sets of node ids; deterministic for given inputs."""
    known = [float(durations[n]) for n in nodeids if n in durations]
    default = statistics.median(known) if known else 1.0
    w = {n: float(durations.get(n, default)) for n in nodeids}
    loads = [0.0] * k
    parts = [set() for _ in range(k)]
    for n in sorted(nodeids, key=lambda n: (-w[n], n)):
        j = min(range(k), key=lambda i: (loads[i], i))
        parts[j].add(n)
        loads[j] += w[n]
    return parts


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(session, config, items):
    spec = _env("PHASIC_GATE_SPLIT")
    try:
        i, k = (int(x) for x in spec.split("/"))
    except ValueError:
        raise pytest.UsageError(f"gate_split: bad PHASIC_GATE_SPLIT {spec!r}")
    if not (k >= 2 and 1 <= i <= k):
        raise pytest.UsageError(f"gate_split: bad PHASIC_GATE_SPLIT {spec!r}")
    with open(_env("PHASIC_GATE_SPLIT_DURATIONS")) as fh:
        durations = json.load(fh)
    report = _env("PHASIC_GATE_SPLIT_REPORT")
    ids = [it.nodeid for it in items]
    if len(set(ids)) != len(ids):
        raise pytest.UsageError("gate_split: duplicate node ids; cannot split by test id")
    keep = partition(ids, durations, k)[i - 1]
    kept = [it for it in items if it.nodeid in keep]
    dropped = [it for it in items if it.nodeid not in keep]
    with open(report, "w") as fh:
        json.dump({"part": i, "parts": k, "total": len(ids),
                   "sha256": hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest(),
                   "kept": [it.nodeid for it in kept]}, fh, indent=1)
    if dropped:
        config.hook.pytest_deselected(items=dropped)
    items[:] = kept
