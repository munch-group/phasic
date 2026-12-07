"""p0c review 1: would whole-graph DPH row validation (plan D-6 (a)) refuse
discrete graphs that work today?  Applies ptd_dph_check_vertex's rule
(every weight finite and >= 0, sum <= 1 + 1e-9) to every non-absorbing
vertex in Python, on: fresh joint_prob_graph(discrete=True), the same after
update_weights, a discretize() result; records whether today's
reward_transform_discrete accepts each with all-0 and all-1 rewards.
Also: a negative integer reward through reward_transform_discrete."""
import sys, math
sys.path.insert(0, '/Users/kmt/phasic/.claude/worktrees/p0c-plan/tests/pytest')
import numpy as np
import phasic
from phasic import Graph

TOL = 1e-9


def bad_rows(g):
    start = g.starting_vertex().index()
    out = {'nonabs': 0, 'bad': 0, 'bad_start': 0, 'max_sum': 0.0, 'neg': 0}
    for v in g.vertices():
        es = v.edges()
        if not es:
            continue
        out['nonabs'] += 1
        ws = [e.weight() for e in es]
        s = sum(ws)
        out['max_sum'] = max(out['max_sum'], s)
        bad = any((not math.isfinite(w)) or w < 0 for w in ws) or not (s <= 1 + TOL)
        if any(w < 0 for w in ws):
            out['neg'] += 1
        if bad:
            if v.index() == start:
                out['bad_start'] += 1
            else:
                out['bad'] += 1
    return out


def try_rt(g, label):
    for val in (0, 1):
        r = [val] * g.vertices_length()
        try:
            g.reward_transform_discrete(r)
            print(label, f'reward_transform_discrete(all {val}): OK', flush=True)
        except Exception as e:
            print(label, f'reward_transform_discrete(all {val}): RAISED',
                  type(e).__name__, str(e)[:160].replace('\n', ' '), flush=True)


case = sys.argv[1]
if case == 'joint':
    from test_notebook_model_recovery import coalescent_indexed
    for n in (2, 3, 4):
        g, idx = coalescent_indexed(n)
        j = g.joint_prob_graph(idx, discrete=True, reward_limit=2)
        print(f'n={n} fresh joint: was_dph={j.get_was_dph()} V={j.vertices_length()}',
              bad_rows(j), flush=True)
        try_rt(j, f'n={n} fresh')
        j.update_weights([1.0, 0.5])
        print(f'n={n} updated joint [1,0.5]:', bad_rows(j), flush=True)
        try_rt(j, f'n={n} updated')
elif case == 'discretize':
    from test_notebook_model_recovery import coalescent_graph
    import inspect
    print(inspect.signature(coalescent_graph), flush=True)
    g = coalescent_graph(4)
    g = g[0] if isinstance(g, tuple) else g
    try:
        g.update_weights([1.0])
    except Exception as e:
        print('update_weights:', e)
    d = g.discretize(0.3)
    d = d[0] if isinstance(d, tuple) else d
    print('discretize: was_dph=', d.get_was_dph(), 'V=', d.vertices_length(), bad_rows(d), flush=True)
    try_rt(d, 'discretize')
elif case == 'negreward':
    g = Graph(1)
    s = g.starting_vertex(); a = g.find_or_create_vertex([1]); b = g.find_or_create_vertex([2])
    s.add_edge(a, 1.0); a.add_edge(b, 0.5)
    g.is_discrete = True
    r = [0] * g.vertices_length(); r[a.index()] = -1
    print('rewards', r, flush=True)
    try:
        t = g.reward_transform_discrete(r)
        print('negreward: returned graph V=', t.vertices_length(), flush=True)
    except Exception as e:
        print('negreward: RAISED', type(e).__name__, str(e)[:200], flush=True)
