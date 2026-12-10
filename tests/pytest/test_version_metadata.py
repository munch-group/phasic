"""phasic.__version__ is the installed package's version (OI-156).

It used to be a hard-coded string that the bump script never updated
('0.20.0' while the package was 0.32.2).
"""
import pathlib
import re
from importlib.metadata import version

from packaging.version import Version

import phasic


def test_version_equals_installed_metadata():
    assert phasic.__version__ == version('phasic')


def test_version_equals_pyproject_of_this_tree():
    # The suite runs against a package installed from this tree (run_suite.sh
    # --tree), so the installed version is the one pyproject.toml declares.
    pyproject = pathlib.Path(__file__).resolve().parents[2] / 'pyproject.toml'
    m = re.search(r'^version = "([^"]+)"', pyproject.read_text(), re.MULTILINE)
    assert m is not None, 'no version line in pyproject.toml'
    # compared as versions: pip normalises e.g. '0.33.0.rc1' to '0.33.0rc1'
    assert Version(phasic.__version__) == Version(m.group(1))
