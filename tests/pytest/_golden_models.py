"""Frozen model builders of the phase-1 golden fixtures (refactor phase 1,
plans-and-findings/core-ssot-p1-inventory-gates-plan.md §4.3-§4.6).

Copied, not imported, so the fixtures do not move when a test module or an
experiment changes. Provenance (master 6c998e6e):
- coalescent, two_island: tests/pytest/test_notebook_model_recovery.py
  (coalescent_graph, two_island_graph), verbatim apart from the names;
- two_locus: experiments/dr_d1_e0_scale.py build_two_locus (itself from
  tests/pytest/test_scc_parallelism_smoke.py), verbatim;
- chain: the four-vertex chain of Batch 0's MPFR probes
  (.jobs/p1/probe3.py, probe4.py).

Import after ``_golden_env.launch()``; this module imports phasic.
"""
from phasic import Graph, Property, StateIndexer, with_ipv


def coalescent(nr_samples):
    """Kingman coalescent, one rate (acyclic)."""
    @with_ipv([nr_samples] + [0] * (nr_samples - 1))
    def coalescent_1param(state):
        transitions = []
        for i in range(state.size):
            for j in range(i, state.size):
                same = int(i == j)
                if same and state[i] < 2:
                    continue
                if not same and (state[i] < 1 or state[j] < 1):
                    continue
                new = state.copy()
                new[i] -= 1
                new[j] -= 1
                new[i + j + 1] += 1
                transitions.append(
                    [new, [state[i] * (state[j] - same) / (1 + same)]])
        return transitions
    return Graph(coalescent_1param)


def two_island(nr_samples, fill=0):
    """Two-island model, coalescence + migration (cyclic), theta = [coal, mig]."""
    indexer = StateIndexer(descendants=[
        Property('pop1', min_value=0, max_value=nr_samples),
        Property('pop2', min_value=0, max_value=nr_samples),
        Property('in_pop', min_value=1, max_value=2),
    ])
    initial = [0] * indexer.state_length
    initial[indexer.descendants.props_to_index(
        pop1=1, pop2=0, in_pop=1)] = nr_samples

    @with_ipv(initial)
    def two_island_cb(state):
        transitions = []
        if state[indexer.descendants.indices()].sum() <= 1:
            return transitions
        for i in range(indexer.descendants.state_length):
            if state[i] == 0:
                continue
            props_i = indexer.descendants.index_to_props(i)
            for j in range(i, indexer.descendants.state_length):
                if state[j] == 0:
                    continue
                props_j = indexer.descendants.index_to_props(j)
                if props_j.in_pop != props_i.in_pop:
                    continue
                same = int(i == j)
                if same and state[i] < 2:
                    continue
                if not same and (state[i] < 1 or state[j] < 1):
                    continue
                child = state.copy()
                child[i] -= 1
                child[j] -= 1
                des1 = props_i.pop1 + props_j.pop1
                des2 = props_i.pop2 + props_j.pop2
                if des1 <= nr_samples and des2 <= nr_samples:
                    k = indexer.descendants.props_to_index(
                        pop1=des1, pop2=des2, in_pop=props_i.in_pop)
                    child[k] += 1
                    transitions.append(
                        [child,
                         [state[i] * (state[j] - same) / (1 + same), fill]])
            if state[i] > 0:
                other = 2 if props_i.in_pop == 1 else 1
                child = state.copy()
                child[i] -= 1
                k = indexer.descendants.props_to_index(
                    pop1=props_i.pop1, pop2=props_i.pop2, in_pop=other)
                child[k] += 1
                transitions.append([child, [fill, state[i]]])
        return transitions
    return Graph(two_island_cb)


def two_locus(nr_samples, fill=0):
    """Two-locus ARG (coalescence + recombination, cyclic), theta = [coal, rec]."""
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
                        [state[i] * (state[j] - same) / (1 + same), fill],
                    ])
            if state[i] > 0 and pi.descendants.loc1 > 0 and pi.descendants.loc2 > 0:
                child = state.copy()
                child[i] -= 1
                child[indexer.props_to_index(loc1=pi.descendants.loc1, loc2=0)] += 1
                child[indexer.props_to_index(loc1=0, loc2=pi.descendants.loc2)] += 1
                transitions.append([child, [fill, 1]])
        return transitions

    return Graph(two_locus_arg, ipv=initial, indexer=indexer)


def chain(rates, param=False):
    """start -> a -> b -> c with rates (r0, r1) on a->b, b->c."""
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1])
    b = g.find_or_create_vertex([2])
    c = g.find_or_create_vertex([3])
    s.add_edge(a, 1.0)
    if param:
        a.add_edge(b, [rates[0]])
        b.add_edge(c, [rates[1]])
    else:
        a.add_edge(b, rates[0])
        b.add_edge(c, rates[1])
    return g


