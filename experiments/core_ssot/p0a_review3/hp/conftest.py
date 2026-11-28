"""v3 §2.4 seeding design, literal: pytest_fixture_setup hookwrapper
save/seed(baseid,argname,param_index)/restore; pytest_runtest_call seeds body
from nodeid."""
import os, random, zlib, numpy as np, pytest

OFF = int(os.environ.get("PHASIC_TEST_SEED_OFFSET", "0"))

def _seed(key):
    s = (zlib.crc32(key.encode()) + OFF) & 0xffffffff
    random.seed(s); np.random.seed(s)

@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):
    st = (random.getstate(), np.random.get_state())
    _seed(f"{fixturedef.baseid}|{fixturedef.argname}|{request.param_index}")
    try:
        yield
    finally:
        random.setstate(st[0]); np.random.set_state(st[1])

@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    _seed(item.nodeid)
    yield

@pytest.fixture
def cdata():
    return np.random.randint(1_000_000)
