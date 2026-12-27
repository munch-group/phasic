"""Callbacks keyed by the graph-cache key pin (refactor phase 1, §4.8).

FROZEN: the pin in data/graph_cache_keys.json hashes these functions' code,
names, constants and closures. Do not edit; add new entries below instead
and regenerate.
"""


def coal(state):
    """Kingman coalescent on lineage-count vectors, constant edges."""
    out = []
    n = len(state)
    for i in range(n):
        for j in range(i, n):
            if i + j + 1 >= n:
                continue
            same = i == j
            s = list(state)
            if (same and s[i] < 2) or (not same and (s[i] < 1 or s[j] < 1)):
                continue
            s[i] -= 1
            s[j] -= 1
            s[i + j + 1] += 1
            w = (s[i] + 1) * (s[i] + 2) / 2 if same else (s[i] + 1) * (s[j] + 1)
            out.append([s, w])
    return out


def coal_param(state):
    """The same, parameterized (one coefficient per edge)."""
    return [[s, [w]] for s, w in coal(state)]


def coal_kw(state, scale=1.0):
    return [[s, [w * scale]] for s, w in coal(state)]


def make_closure(factor):
    def coal_closure(state):
        return [[s, [w * factor]] for s, w in coal(state)]
    return coal_closure


START = [4, 0, 0, 0]
