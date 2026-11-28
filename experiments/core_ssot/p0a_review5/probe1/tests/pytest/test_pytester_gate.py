pytest_plugins = ["pytester"]
import os
def test_subprocess_double(pytester, monkeypatch):
    here = os.path.dirname(__file__)
    monkeypatch.setenv("PYTHONPATH", here)
    pytester.makepyfile("def test_x(): pass")
    r = pytester.runpytest_subprocess("-p", "_seeding_plugin", "-s")
    print("SUBOUT", [l for l in r.outlines if "PLUGIN" in l], r.ret)
    assert r.ret == 0
