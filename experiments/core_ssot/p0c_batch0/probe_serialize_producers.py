"""Phase 0c Batch 0.6 (D-9): the key set of serialize() on every graph kind
(weight modes linear / log / formula / callback; continuous, native DPH,
was_dph (discretize), joint_prob_graph, add_epoch; with and without a
reward transform). Prints each kind's keys and the union; a kind that cannot
be built is reported, not fatal."""
import json
import os
import sys

# usage: probe_serialize_producers.py [WORKTREE]  (WORKTREE/tests/pytest
# supplies the suite's joint and epoch builders; default: this checkout)
_WT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, os.path.join(_WT, "tests", "pytest"))

from phasic import Graph  # noqa: E402

KINDS = {}


def kind(f):
    KINDS[f.__name__] = f
    return f


def chain(param=True, n=3):
    g = Graph(1)
    prev = g.starting_vertex()
    for k in range(1, n + 1):
        v = g.find_or_create_vertex([k])
        prev.add_edge(v, [1.0 * k, 0.5] if param else 1.0 * k)
        prev = v
    t = g.find_or_create_vertex([n + 1])
    prev.add_edge(t, [1.0, 1.0] if param else 1.0)
    return g


@kind
def constant_continuous():
    return chain(param=False)


@kind
def linear_continuous():
    g = chain(); g.update_weights([1.0, 1.0]); return g


@kind
def log_continuous():
    g = chain(); g.weight_mode = 'log'; g.update_weights([1.0, 1.0], log=True); return g


@kind
def formula_continuous():
    g = chain(); g.weight_formula = 'c0 * t0 + c1 * t1'; g.update_weights([1.0, 1.0]); return g


@kind
def callback_continuous():
    g = chain(); g.update_weights([1.0, 1.0], callback=lambda th, c: float(c[0] * th[0] + c[1] * th[1]))
    return g


@kind
def native_dph():
    g = Graph(1)
    s = g.starting_vertex(); a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2])
    s.add_edge(a, [1.0, 0.0]); a.add_edge(b, [0.5, 0.0])
    g.is_discrete = True; g.update_weights([1.0, 1.0]); return g


@kind
def was_dph_discretize():
    g = chain(); g.update_weights([1.0, 1.0]); return g.discretize(0.1)


@kind
def joint_prob_continuous():
    from test_notebook_model_recovery import coalescent_indexed
    g, idx = coalescent_indexed(3)
    return g.joint_prob_graph(idx, reward_limit=2, discrete=False)


@kind
def joint_prob_discrete():
    from test_notebook_model_recovery import coalescent_indexed
    g, idx = coalescent_indexed(3)
    return g.joint_prob_graph(idx, reward_limit=2, discrete=True)


@kind
def epoch():
    from _discretize_pins import epoch_graph  # coal_param() -> update_weights -> add_epoch(1.0)
    return epoch_graph()


@kind
def reward_transformed_continuous():
    g = chain(param=False); return g.reward_transform([0, 1, 2, 1, 0][:g.vertices_length()])


@kind
def reward_transformed_dph():
    g = Graph(1)
    s = g.starting_vertex(); a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2])
    c = g.find_or_create_vertex([3])
    s.add_edge(a, 1.0); a.add_edge(b, 0.5); b.add_edge(c, 0.7)
    g.is_discrete = True
    return g.reward_transform([0, 2, 1, 0][:g.vertices_length()])


union = set()
report = {}
for name, f in KINDS.items():
    try:
        keys = sorted(f().serialize().keys())
        report[name] = keys
        union |= set(keys)
    except Exception as e:  # noqa: BLE001
        report[name] = f"NOT BUILT: {type(e).__name__}: {str(e)[:200]}"
for name, v in report.items():
    print(f"{name}: {v}")
print("UNION", len(union), json.dumps(sorted(union)))
