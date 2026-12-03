"""Self-test of the heap-perturbation harness (refactor phase 0b, plan §7
Batch 1; review 1 M3).

Independent of phasic: a FIXED allocation sequence (``N`` blocks of 48 bytes,
the size of a ``ptd_vertex``, no frees in between, as graph construction
allocates) is run after the real perturbation and after a no-op perturbation,
``K`` rounds each. Every round's blocks stay alive until the end, so a no-op
round cannot reuse the previous round's freed blocks.

A round counts as SCRAMBLED when more than ``THRESH`` of the sequence's
consecutive pairs have decreasing addresses (allocation order broken). Exact
permutation equality is useless as a criterion: measured in Batch 0.2 on
macOS, even no-op rounds differ in a few slab-boundary positions, while
keeping ~98% of pairs in allocation order. The real perturbation must
scramble at least ``M`` of ``K`` rounds, and strictly more than the no-op
does. If it stopped doing so, the R14 determinism gate
(``test_gate_r14_determinism.py``) would pass trivially.
"""
import pytest

import _heap_perturb as hp

N = 200
K = 12
THRESH = 0.25  # no-op rounds measured at 0.02-0.13 (Batch 0.2)
M = 6          # measured 8-12 of 12 over 10 seeds, no-op 0 (Batch 0.2)


def _scrambled(perturb_fn, seed):
    state = hp.PerturbState(seed)
    held = []
    try:
        n = 0
        for _ in range(K):
            perturb_fn(state)
            frac, ptrs = hp.out_of_order_fraction(N, 48)
            held.append(ptrs)
            n += frac > THRESH
        return n
    finally:
        for ptrs in held:
            hp.free_all(ptrs)
        state.release()


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_perturbation_scrambles_address_order(seed):
    real = _scrambled(hp.perturb, seed)
    noop = _scrambled(hp.noop_perturb, seed)
    assert real >= M, f"real perturbation scrambled only {real} of {K} rounds"
    assert real > noop, f"real ({real}) not more often than no-op ({noop})"


def test_patterns_isolates_global_rng():
    import random
    import numpy as np
    random.seed(123); np.random.seed(123)
    a = (random.random(), np.random.random())
    random.seed(123); np.random.seed(123)
    hp.patterns(lambda: 1.0, 3, seed=5)
    b = (random.random(), np.random.random())
    assert a == b, "the harness touched the global random state"
