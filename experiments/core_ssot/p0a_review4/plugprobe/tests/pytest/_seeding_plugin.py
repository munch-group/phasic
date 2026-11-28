import pytest
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    print("PLUGIN-ACTIVE")
    yield
