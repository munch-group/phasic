import pytest
@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):
    print(f"\nFS-HOOK {fixturedef.argname} scope={fixturedef.scope} node={type(request.node).__name__}")
    yield
