import random, unittest, numpy as np, pytest
class Obj: pass
def cb1(): pass
def cb2(): pass

def r(): return np.random.randint(1_000_000)

# gate 1
def test_tmp1(tmp_path): print("G1", r())
def test_tmp2(tmp_path): print("G1", r())
# gate 2
@pytest.fixture(params=[Obj(), Obj()])
def objp(request): return (request.param, r())
def test_objp(objp): print("G2", objp[1], r())
@pytest.mark.parametrize("cb", [cb1, cb2])
def test_direct(cb): print("G2d", r())
# gate 3
@pytest.fixture
def data(): return r()
@pytest.fixture
def other(): return r()
def test_g3a(data): print("G3", data)
def test_g3b(other, data): print("G3", data)

# yield fixture with teardown draw
@pytest.fixture
def yfix():
    v = r()
    yield v
    print("TEARDOWN draw", r())
def test_yield(yfix): print("Y", yfix, r())
def test_yield2(yfix): print("Y", yfix, r())

# lazy/generator fixture value
@pytest.fixture
def lazy():
    def gen():
        while True: yield r()
    return gen()
def test_lazy(lazy): print("L", next(lazy))

# fixture that seeds FOR the test
@pytest.fixture
def seeded():
    np.random.seed(42)
def test_relies_on_fixture_seed(seeded):
    np.random.seed  # noop
    exp = np.random.RandomState(42).randint(1_000_000)
    got = r()
    print("SEEDFIX exp", exp, "got", got)
    assert got == exp

# autouse that seeds
class TestAutouse:
    @pytest.fixture(autouse=True)
    def _s(self):
        np.random.seed(7)
    def test_x(self):
        exp = np.random.RandomState(7).randint(1_000_000)
        got = r(); print("AUTOSEED exp", exp, "got", got); assert got == exp

# setup_method xunit style
class TestXunit:
    def setup_method(self, m):
        np.random.seed(3)
        self.d = r()
    def test_x(self):
        exp = np.random.RandomState(3); e1 = exp.randint(1_000_000); e2 = exp.randint(1_000_000)
        got = r(); print("XUNIT setup d", self.d, "e1", e1, "body", got, "e2", e2)
        assert got == e2

class TestUT(unittest.TestCase):
    def setUp(self):
        np.random.seed(5)
    def test_x(self):
        exp = np.random.RandomState(5).randint(1_000_000)
        got = r(); print("UNITTEST exp", exp, "got", got); assert got == exp

# getfixturevalue inside body
def test_gfv_without():
    a = r(); b = r(); print("GFV0", a, b)
def test_gfv_with(request):
    pass
@pytest.fixture
def late(): return r()
def test_gfv(request):
    a = r(); v = request.getfixturevalue("late"); b = r()
    print("GFV a", a, "b", b, "late", v)
    rs = np.random.RandomState(); 
# indirect parametrization
@pytest.fixture
def ind(request): return (request.param, r())
@pytest.mark.parametrize("ind", ["x", "y"], indirect=True)
def test_indirect(ind): print("IND", ind)
# class-scoped param fixture
@pytest.fixture(scope="class", params=[10, 20])
def cls(request): return (request.param, r())
class TestCls:
    def test_1(self, cls): print("CLS", cls)
    def test_2(self, cls): print("CLS", cls)
# module-scoped
@pytest.fixture(scope="module")
def mod(): return r()
def test_mod1(mod): print("MOD", mod)
# conftest fixture used here
def test_conf(cdata): print("CDATA", cdata)
# random module + sample-like
def test_randmod(): print("RANDMOD", random.randint(0, 10**6))
# unseeded generator API (not covered)
def test_default_rng(): print("DRNG", np.random.default_rng().integers(10**6))
