import os, random, zlib
import numpy as np
import pytest
def _on():
    return os.environ.get("PHASIC_TEST_SEEDING", "0") == "1"
def _seed(key):
    s = zlib.crc32(key.encode()) & 0xffffffff
    random.seed(s); np.random.seed(s)
@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):
    if not _on():
        yield; return
    st = (random.getstate(), np.random.get_state())
    _seed(f"{fixturedef.baseid}|{fixturedef.argname}|{getattr(request,'param_index',0)}")
    yield
    random.setstate(st[0]); np.random.set_state(st[1])
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    if _on():
        _seed(item.nodeid)
    yield
