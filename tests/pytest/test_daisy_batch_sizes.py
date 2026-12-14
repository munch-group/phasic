"""Daisy-chain FFI handlers refuse mismatched batch sizes (phase 0d, OI-152).

A direct batched call to compute_daisy_chain_joint_probs_ffi or
compute_daisy_chain_sojourn_ffi with a theta batch and an initial_ipv batch
that differ (neither being 1) used to, on master 1c857868 (probe
.jobs/p0d/probe152, 2026-12-14):
- joint probs, theta 2 / ipv 0: segfault (the old check compared only sizes
  above 1);
- sojourn, theta 2 / ipv 0: segfault; theta 2 / ipv 3: heap corruption
  ("double free or corruption", 3 rows written into a 2-row result);
  theta 3 / ipv 2: a NaN third row and no error (read past ipv).
Now the wrappers refuse such calls (ValueError, `_explicit_batch`), and the
handlers refuse them too (`ptd_ffi_check_batch_sizes`, plus a result-size
check), for callers that bypass the wrappers. Matching batches, a batch of 1
broadcast, and unbatched calls are unchanged. Not reachable through jax.vmap.
"""
import json
import re
from itertools import combinations_with_replacement

import numpy as np
import pytest

from phasic import Graph, Property, StateIndexer, with_ipv, _ensure_jax_active

N = 2
E = 2


@pytest.fixture(scope="module")
def daisy():
    _ensure_jax_active()
    import jax
    jax.config.update("jax_enable_x64", True)
    from phasic.ffi_wrappers import _make_json_serializable

    indexer = StateIndexer(lineages=[Property("descendants", min_value=1, max_value=N)])
    ipv0 = [0] * indexer.state_length
    ipv0[indexer.lineages.props_to_index(descendants=1)] = N

    @with_ipv(ipv0)
    def cb(state, indexer=None):
        out = []
        for i, j in combinations_with_replacement(range(indexer.lineages.state_length), 2):
            same = int(i == j)
            if same and state[i] < 2:
                continue
            if not same and (state[i] < 1 or state[j] < 1):
                continue
            new = state.copy()
            new[i] -= 1
            new[j] -= 1
            new[min(i + j + 1, state.size - 1)] += 1
            out.append([new, [state[i] * (state[j] - same) / (1 + same)]])
        return out

    base = Graph(cb, indexer=indexer)
    base.update_weights([1.0])
    jg = base.joint_prob_graph(event_rate_coefficient=1.0, tot_reward_limit=20, discrete=False)
    jsp = jg.joint_stop_prob_graph()
    sg = jg.joint_sojourn_graph()
    P = jg.param_length()
    st = _make_json_serializable(jsp.serialize(theta_dim=P))
    st["_daisy_chain"] = {
        "n_epochs": E, "param_length": P, "t_eval": 200.0, "granularity": 0,
        "epoch_dts": [1.0],
        "ipv_target_indices": [int(x) for x in jsp._ipv_target_indices],
        "t_aux_keys": [int(k) for k in jsp._t_aux_map],
        "t_aux_values": [int(v) for v in jsp._t_aux_map.values()],
        "t_vertex_indices": [int(x) for x in jsp._t_vertex_indices],
    }
    js, ss = jsp.states(), sg.states()
    pos = {tuple(int(x) for x in js[v]): k for k, v in enumerate(jsp._ipv_target_indices)}
    sidx = {tuple(int(x) for x in ss[v]): v for v in range(sg.vertices_length())}
    st["_daisy_chain"]["sojourn_jsp_gather"] = [int(pos[s]) for s in sg._ipv_target_states]
    st["_daisy_chain"]["sojourn_t_indices"] = [
        int(sidx[tuple(int(x) for x in js[t])]) for t in jsp._t_vertex_indices]
    theta = np.array([1.0, 0.5, 1.0, 2.0])[: E * P]
    ipv = np.zeros(len(jsp._ipv_target_indices))
    ipv[0] = float(N)
    return {
        "structure": json.dumps(st),
        "sojourn": json.dumps(_make_json_serializable(sg.serialize(theta_dim=P))),
        "theta": theta, "ipv": ipv,
        "n_t": len(jsp._t_vertex_indices),
    }


def _ops(d, tb, ib):
    import jax.numpy as jnp
    th = d["theta"] if tb is None else np.tile(d["theta"], (tb, 1))
    ip = d["ipv"] if ib is None else np.tile(d["ipv"], (ib, 1))
    return jnp.asarray(th), jnp.asarray(ip)


def _wrapper_call(d, kind, tb, ib):
    from phasic.ffi_wrappers import (
        compute_daisy_chain_joint_probs_ffi, compute_daisy_chain_sojourn_ffi)
    th, ip = _ops(d, tb, ib)
    if kind == "joint_probs":
        return np.asarray(compute_daisy_chain_joint_probs_ffi(d["structure"], th, ip))
    return np.asarray(compute_daisy_chain_sojourn_ffi(d["structure"], d["sojourn"], th, ip))


KINDS = ["joint_probs", "sojourn"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("tb,ib", [(None, None), (2, None), (None, 2), (2, 2), (2, 1), (1, 3)])
def test_valid_batches_equal_unbatched(daisy, kind, tb, ib):
    ref = _wrapper_call(daisy, kind, None, None)
    assert ref.shape == (daisy["n_t"],) and np.all(np.isfinite(ref))
    r = _wrapper_call(daisy, kind, tb, ib)
    if tb is None and ib is None:
        assert r.shape == ref.shape
    else:
        assert r.shape == (max(tb or 1, ib or 1), daisy["n_t"])
    np.testing.assert_array_equal(np.atleast_2d(r), np.broadcast_to(ref, np.atleast_2d(r).shape))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("tb,ib", [(2, 0), (0, 2), (2, 3), (3, 2)])
def test_wrapper_refuses_mismatched_batches(daisy, kind, tb, ib):
    with pytest.raises(ValueError, match="must all equal the batch"):
        _wrapper_call(daisy, kind, tb, ib)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("tb,ib", [(2, 0), (2, 3), (3, 2)])
def test_handler_refuses_mismatched_batches(daisy, kind, tb, ib):
    # A raw ffi_call that bypasses the wrapper, declaring a result for the
    # larger batch: the handler's own check must refuse before any loop runs.
    import jax
    import jax.numpy as jnp
    from phasic.ffi_wrappers import _register_ffi_targets
    _register_ffi_targets()
    th, ip = _ops(daisy, tb, ib)
    shape = jax.ShapeDtypeStruct((max(tb, ib), daisy["n_t"]), jnp.float64)
    if kind == "joint_probs":
        fn = jax.ffi.ffi_call("ptd_daisy_chain_joint_probs", shape)
        call = lambda: fn(th, ip, structure_json=daisy["structure"])
    else:
        fn = jax.ffi.ffi_call("ptd_daisy_chain_sojourn", shape)
        call = lambda: fn(th, ip, structure_json=daisy["structure"],
                          sojourn_structure_json=daisy["sojourn"])
    # the new check's text (the old joint-probs message, "theta and initial_ipv
    # batch sizes must match (or one must be 1)", must not satisfy this)
    name = "daisy_chain_joint_probs" if kind == "joint_probs" else "daisy_chain_sojourn"
    with pytest.raises(Exception, match=re.escape(
            f"{name}: batch sizes must match: theta={tb} initial_ipv={ib}")):
        np.asarray(call())


@pytest.mark.parametrize("kind", KINDS)
def test_handler_refuses_short_result(daisy, kind):
    # theta 2 rows into a 1-row declared result: the result-size check refuses.
    import jax
    import jax.numpy as jnp
    from phasic.ffi_wrappers import _register_ffi_targets
    _register_ffi_targets()
    th, ip = _ops(daisy, 2, None)
    shape = jax.ShapeDtypeStruct((daisy["n_t"],), jnp.float64)
    if kind == "joint_probs":
        fn = jax.ffi.ffi_call("ptd_daisy_chain_joint_probs", shape)
        call = lambda: fn(th, ip, structure_json=daisy["structure"])
    else:
        fn = jax.ffi.ffi_call("ptd_daisy_chain_sojourn", shape)
        call = lambda: fn(th, ip, structure_json=daisy["structure"],
                          sojourn_structure_json=daisy["sojourn"])
    with pytest.raises(Exception, match="buffer holds"):
        np.asarray(call())
