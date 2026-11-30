"""Deterministic test seeding (phase 0a, OI-061; plan §2.4).

Graph.sample() and its relatives reseed phasic's C sampler from Python's
``random`` at every call, so tests that never seed ``random`` draw different
data on every run. This plugin seeds Python ``random`` and ``np.random``:

- before every fixture (any scope), from crc32 of (fixture baseid, argname,
  param_index), restoring the previous state afterwards so a fixture's seeding
  never leaks into another fixture or into the test body;
- immediately before every test body, from crc32 of the test's node id.

Seeds never depend on ``repr(param)`` or ``hash()``, so they are stable across
processes and platforms (the drawn DATA can still differ between platforms,
because C ``rand()`` differs between glibc and Apple libc). Teardown draws
continue the body's stream. Renaming a test or a parametrize id changes its
data.

Environment:
- ``PHASIC_TEST_SEEDING``: "1" on, "0" off; unset -> DEFAULT below.
- ``PHASIC_TEST_SEED_OFFSET``: integer added to every seed (seed sweeps).

Registered as a global plugin from ``tests/pytest/conftest.py`` (in
``pytest_configure``), so its fixture hook also fires for session- and
package-scoped fixtures.
"""
import os
import random
import zlib

import numpy as np
import pytest

DEFAULT = "1"  # on by default from phase 0a Batch 3


def enabled() -> bool:
    return os.environ.get("PHASIC_TEST_SEEDING", DEFAULT) == "1"


def seed_for(key: str) -> int:
    offset = int(os.environ.get("PHASIC_TEST_SEED_OFFSET", "0") or 0)
    return (zlib.crc32(key.encode("utf-8")) + offset) % (2 ** 32)


def _seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)


@pytest.hookimpl(wrapper=True)
def pytest_fixture_setup(fixturedef, request):
    if not enabled():
        return (yield)
    key = f"{fixturedef.baseid}::{fixturedef.argname}::{getattr(request, 'param_index', 0)}"
    saved = (random.getstate(), np.random.get_state())
    _seed(seed_for(key))
    try:
        return (yield)
    finally:
        random.setstate(saved[0])
        np.random.set_state(saved[1])


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    if enabled():
        _seed(seed_for(item.nodeid))
    return (yield)
