import pytest
import _seeding_plugin
def pytest_configure(config):
    if not config.pluginmanager.is_registered(_seeding_plugin):
        config.pluginmanager.register(_seeding_plugin, "phasic_seeding")
@pytest.fixture(scope="session")
def sess_fx(): return 1
@pytest.fixture(scope="package")
def pkg_fx(): return 1
