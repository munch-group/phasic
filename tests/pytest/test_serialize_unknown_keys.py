"""from_serialized refuses top-level keys serialize() never writes.

Refactor phase 0c, Batch 3 (plan core-ssot-p0c-core-fixes-plan.md §4.4,
decision D-9 (a)). A dict carrying a key this version does not know (for
example a ``version`` key from a newer phasic) used to be rebuilt with that
key silently ignored; it is now refused with a ValueError naming the key.
The graph cache keeps its loud GraphCacheLoadError, which wraps that
ValueError, so an entry carrying an unknown key is never loaded and never
silently rebuilt.

The accepted set is exactly what serialize() writes on every graph kind
(Batch 0.6 found the same 16 keys on its 12 graph kinds); the producer tests below
build each kind and check its dict is accepted.
"""
import json
from pathlib import Path

import numpy as np
import pytest

import phasic.graph_cache as graph_cache
from phasic import Graph, with_ipv

SERIALIZE_KEYS = {
    'states', 'vertex_indices', 'edges', 'constant_edges', 'start_edges',
    'param_edges', 'start_param_edges', 'param_length', 'state_length',
    'n_vertices', 'weight_mode', 'dyn_ordering', 'is_discrete', 'was_dph',
    'is_aux', 'weight_formula_tape',
}


# ----------------------------------------------------------------------------
# producers: every graph kind serialize() runs on (Batch 0.6's 12 kinds)
# ----------------------------------------------------------------------------
def _chain(param=True, n=3):
    g = Graph(1)
    prev = g.starting_vertex()
    for k in range(1, n + 1):
        v = g.find_or_create_vertex([k])
        prev.add_edge(v, [1.0 * k, 0.5] if param else 1.0 * k)
        prev = v
    t = g.find_or_create_vertex([n + 1])
    prev.add_edge(t, [1.0, 1.0] if param else 1.0)
    return g


def _constant_continuous():
    return _chain(param=False)


def _linear_continuous():
    g = _chain()
    g.update_weights([1.0, 1.0])
    return g


def _log_continuous():
    g = _chain()
    g.weight_mode = 'log'
    g.update_weights([1.0, 1.0], log=True)
    return g


def _formula_continuous():
    g = _chain()
    g.weight_formula = 'c0 * t0 + c1 * t1'
    g.update_weights([1.0, 1.0])
    return g


def _callback_continuous():
    g = _chain()
    g.update_weights([1.0, 1.0],
                     callback=lambda th, c: float(c[0] * th[0] + c[1] * th[1]))
    return g


def _native_dph():
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1])
    b = g.find_or_create_vertex([2])
    s.add_edge(a, [1.0, 0.0])
    a.add_edge(b, [0.5, 0.0])
    g.is_discrete = True
    g.update_weights([1.0, 1.0])
    return g


def _was_dph_discretize():
    g = _chain()
    g.update_weights([1.0, 1.0])
    return g.discretize(0.1)


def _joint_prob(discrete):
    from test_notebook_model_recovery import coalescent_indexed
    g, idx = coalescent_indexed(3)
    return g.joint_prob_graph(idx, reward_limit=2, discrete=discrete)


def _epoch():
    from _discretize_pins import epoch_graph
    return epoch_graph()


def _reward_transformed_continuous():
    g = _chain(param=False)
    return g.reward_transform([0, 1, 2, 1, 0][:g.vertices_length()])


def _reward_transformed_dph():
    g = Graph(1)
    s = g.starting_vertex()
    a = g.find_or_create_vertex([1])
    b = g.find_or_create_vertex([2])
    c = g.find_or_create_vertex([3])
    s.add_edge(a, 1.0)
    a.add_edge(b, 0.5)
    b.add_edge(c, 0.7)
    g.is_discrete = True
    return g.reward_transform([0, 2, 1, 0][:g.vertices_length()])


PRODUCERS = {
    'constant_continuous': _constant_continuous,
    'linear_continuous': _linear_continuous,
    'log_continuous': _log_continuous,
    'formula_continuous': _formula_continuous,
    'callback_continuous': _callback_continuous,
    'native_dph': _native_dph,
    'was_dph_discretize': _was_dph_discretize,
    'joint_prob_continuous': lambda: _joint_prob(False),
    'joint_prob_discrete': lambda: _joint_prob(True),
    'epoch': _epoch,
    'reward_transformed_continuous': _reward_transformed_continuous,
    'reward_transformed_dph': _reward_transformed_dph,
}


def test_known_keys_are_exactly_what_serialize_writes():
    from phasic._graph_serialize import _KNOWN_SERIALIZE_KEYS
    assert set(_KNOWN_SERIALIZE_KEYS) == SERIALIZE_KEYS


def test_producers_together_write_every_known_key():
    union = set()
    for build in PRODUCERS.values():
        union |= set(build().serialize())
    assert union == SERIALIZE_KEYS


@pytest.mark.parametrize("kind", sorted(PRODUCERS))
def test_every_producer_dict_is_accepted(kind):
    g = PRODUCERS[kind]()
    ser = g.serialize()
    assert set(ser) <= SERIALIZE_KEYS
    g2 = Graph.from_serialized(ser)
    assert g2.vertices_length() == g.vertices_length()
    again = g2.serialize()
    assert set(again) == set(ser)
    for k in ('states', 'edges', 'start_edges', 'param_edges',
              'start_param_edges', 'constant_edges'):
        np.testing.assert_array_equal(np.asarray(again[k]),
                                      np.asarray(ser[k]), err_msg=k)


def test_json_round_trip_is_accepted():
    # The docstring's network route: lists through JSON, arrays restored.
    ser = _linear_continuous().serialize()
    d = json.loads(json.dumps({k: v.tolist() if isinstance(v, np.ndarray)
                               else v for k, v in ser.items()}))
    for k in ('states', 'edges', 'start_edges', 'param_edges',
              'start_param_edges'):
        d[k] = np.array(d[k])
    assert Graph.from_serialized(d).vertices_length() == 5


# ----------------------------------------------------------------------------
# refusals
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("extra", [
    {'version': 2},
    {'future_field': [1, 2, 3]},
    {'version': 1, 'another_new_key': True},
    {7: 'x'},
], ids=["version", "future_field", "two_keys", "non_str_key"])
def test_unknown_top_level_key_is_refused(extra):
    data = dict(_linear_continuous().serialize())
    data.update(extra)
    with pytest.raises(ValueError, match="unknown fields") as ei:
        Graph.from_serialized(data)
    msg = str(ei.value)
    for k in extra:
        assert repr(k) in msg
    assert "newer phasic" in msg


def test_unknown_key_refused_on_every_producer():
    for kind, build in PRODUCERS.items():
        data = dict(build().serialize())
        data['version'] = 2
        with pytest.raises(ValueError, match=r"unknown fields \['version'\]"):
            Graph.from_serialized(data)


def test_missing_required_field_message_wins_over_unknown_key():
    # A dict with both problems keeps master's "missing required fields"
    # message (that check runs first).
    data = dict(_linear_continuous().serialize())
    del data['n_vertices']
    data['version'] = 2
    with pytest.raises(ValueError, match="missing required fields"):
        Graph.from_serialized(data)


def test_nested_formula_tape_keys_are_not_checked_here():
    # The tape is validated by its own loader; an extra key inside it is not
    # this reader's business (plan §4.4).
    data = dict(_formula_continuous().serialize())
    tape = dict(data['weight_formula_tape'])
    tape['not_a_tape_key'] = 1
    data['weight_formula_tape'] = tape
    assert Graph.from_serialized(data).vertices_length() == 5


# ----------------------------------------------------------------------------
# graph cache (D-9 (a)): an entry with an unknown key is a loud load error
# ----------------------------------------------------------------------------
CALLS: list = []


@with_ipv([4])
def _coal(state, **kw):
    CALLS.append(1)
    n = int(state[0])
    if n <= 1:
        return []
    return [[[n - 1], n * (n - 1) / 2]]


@pytest.fixture
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("PHASIC_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(graph_cache, "DEFAULT_CACHE_DIR",
                        tmp_path / "default_graphs")
    return tmp_path


@pytest.mark.parametrize("planted", ['version', 'future_field'])
def test_graph_cache_entry_with_unknown_key_is_a_load_error(tmp_cache,
                                                             planted):
    from phasic import GraphCacheLoadError
    key = f"p0c-d9-{planted}"
    first = Graph(_coal, cache_key=key)          # writes the real entry
    path = Path(first._graph_cache_entry)
    expected = first.expectation()
    # Plant the unknown key in that entry, under the CURRENT digest (the
    # key includes the build id, so only an entry written by this build is
    # ever looked up; review 6 N1).
    entry = json.loads(path.read_bytes())
    entry['graph_data'][planted] = 2
    path.write_bytes(json.dumps(entry, separators=(",", ":")).encode())

    n0 = len(CALLS)
    with pytest.raises(GraphCacheLoadError) as ei:
        Graph(_coal, cache_key=key)
    assert len(CALLS) == n0                      # not silently rebuilt
    assert path.exists()                         # not overwritten
    msg = str(ei.value)
    assert str(path) in msg
    assert "unknown fields" in msg and repr(planted) in msg
    assert "Ways out" in msg
    assert isinstance(ei.value.__cause__, ValueError)

    # The way out: delete the file; the rebuild is correct.
    path.unlink()
    rebuilt = Graph(_coal, cache_key=key)
    assert len(CALLS) > n0
    assert rebuilt.expectation() == expected


def test_graph_cache_entry_without_unknown_keys_still_hits(tmp_cache):
    key = "p0c-d9-hit"
    first = Graph(_coal, cache_key=key)
    n0 = len(CALLS)
    second = Graph(_coal, cache_key=key)
    assert len(CALLS) == n0
    assert second.expectation() == first.expectation()
