import pytest
@pytest.fixture(scope="module")
def mod_fx(): return 1
def test_c(sess_fx, pkg_fx, mod_fx, tmp_path): pass
