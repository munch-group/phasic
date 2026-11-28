import random
import pytest
import _seeding_plugin
def pytest_configure(config):
    print(f"\nCONFTEST-CONFIGURE registered={config.pluginmanager.is_registered(_seeding_plugin)}")
    if not config.pluginmanager.is_registered(_seeding_plugin):
        config.pluginmanager.register(_seeding_plugin, "phasic_seeding")
@pytest.fixture(scope="session")
def sess_fx():
    v = random.random(); print(f"\nSESS_FX {v!r}"); return v
