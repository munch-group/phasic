import pytest, os
CALLS = {"fs": 0, "rc": 0}
@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):
    CALLS["fs"] += 1
    yield
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    CALLS["rc"] += 1
    print(f"PLUGIN-ACTIVE rc={CALLS['rc']} mod={__name__}")
    yield
