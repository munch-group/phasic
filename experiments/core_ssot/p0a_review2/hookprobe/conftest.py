"""Probe of the plan's §2.4 seeding design, implemented literally:
hookwrapper seeds before EVERY fixture keyed on (baseid, name, param);
an autouse function fixture seeds keyed on nodeid."""
import random, zlib, numpy as np, pytest

def _seed(key):
    s = zlib.crc32(key.encode()) & 0x7fffffff
    random.seed(s); np.random.seed(s)

@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):
    param = getattr(request, "param", None)
    _seed(f"{fixturedef.baseid}|{fixturedef.argname}|{param!r}")
    yield

@pytest.fixture(autouse=True)
def _seed_test(request):
    _seed(request.node.nodeid)
