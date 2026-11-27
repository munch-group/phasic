import numpy as np, pytest
def cb1(): pass
def cb2(): pass
@pytest.mark.parametrize("cb", [cb1, cb2])
def test_direct_param(cb):
    print("Q", np.random.randint(1_000_000))
