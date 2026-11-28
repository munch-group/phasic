pytest_plugins = ["pytester"]
import os
def test_subprocess_p(pytester):
    pytester.makepyfile("def test_x(): pass")
    r = pytester.runpytest_subprocess("-p", "_seeding_plugin", "-s")
    print("RET", r.ret, "\n".join(r.errlines[-3:]))
    assert r.ret != 0
def test_subprocess_p_with_path(pytester, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", os.path.dirname(__file__))
    pytester.makepyfile("def test_x(): pass")
    r = pytester.runpytest_subprocess("-p", "_seeding_plugin", "-s")
    print("RET2", r.ret, [l for l in r.outlines if "PLUGIN" in l])
    assert r.ret == 0
