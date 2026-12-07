"""Phase 0c Batch 0.3 (iii): does D-6 (a) refuse discrete graphs the suite
treats as valid? Runs reward_transform_discrete (all-0 and all-1 rewards)
on fresh joint_prob_graph(discrete=True) results (n = 2, 3, 4; before and
after update_weights) and on a discretize() result, the models of
experiments/core_ssot/p0c_review1/probe_wholegraph_rows.py (the was_dph
exemption must keep them accepted), plus a native DPH built by the suite's
own idiom. Prints one line per (model, rewards): OK or RAISED <message>.
usage: probe_refusals_iii.py WORKTREE   (WORKTREE/tests/pytest supplies the
model builders; run with WORKTREE's interpreter)"""
import os
import sys

sys.path.insert(0, os.path.join(sys.argv[1], "tests", "pytest"))
from phasic import Graph  # noqa: E402
from test_notebook_model_recovery import coalescent_graph, coalescent_indexed  # noqa: E402


def try_rt(g, label):
    for val in (0, 1):
        try:
            t = g.reward_transform_discrete([val] * g.vertices_length())
            print(f"{label} rewards=all{val}: OK V={t.vertices_length()}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"{label} rewards=all{val}: RAISED {type(e).__name__}: "
                  f"{str(e)[:200].replace(chr(10), ' ')}", flush=True)


for n in (2, 3, 4):
    g, idx = coalescent_indexed(n)
    j = g.joint_prob_graph(idx, discrete=True, reward_limit=2)
    try_rt(j, f"joint n={n} fresh was_dph={j.get_was_dph()}")
    j.update_weights([1.0, 0.5])
    try_rt(j, f"joint n={n} updated")

g = coalescent_graph(4)
g = g[0] if isinstance(g, tuple) else g
try:
    g.update_weights([1.0])
except Exception as e:  # noqa: BLE001
    print("update_weights:", e)
d = g.discretize(0.3)
d = d[0] if isinstance(d, tuple) else d
try_rt(d, f"discretize(0.3) was_dph={d.get_was_dph()}")

# a valid native DPH (rows < 1), the shape the suite's discrete tests build
h = Graph(1)
s = h.starting_vertex(); a = h.find_or_create_vertex([1]); b = h.find_or_create_vertex([2])
c = h.find_or_create_vertex([3])
s.add_edge(a, 1.0); a.add_edge(b, 0.5); b.add_edge(c, 0.4); b.add_edge(a, 0.3)
h.is_discrete = True
try_rt(h, "native_dph valid")
