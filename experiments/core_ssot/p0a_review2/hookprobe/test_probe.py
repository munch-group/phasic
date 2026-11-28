import numpy as np, pytest
class Obj: pass
@pytest.fixture(params=[Obj(), Obj()])
def objparam(request):
    return request.param
def test_a(tmp_path):
    print("A", np.random.randint(1_000_000))
def test_b(tmp_path):
    print("B", np.random.randint(1_000_000))
def test_c():
    print("C", np.random.randint(1_000_000))
def test_d():
    print("D", np.random.randint(1_000_000))
def test_param(objparam):
    print("P", np.random.randint(1_000_000))
