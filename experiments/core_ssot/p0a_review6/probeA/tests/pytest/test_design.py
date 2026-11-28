import random, pytest
@pytest.fixture
def seeding_on(monkeypatch):
    monkeypatch.setenv("PHASIC_TEST_SEEDING", "1")
def test_sess(seeding_on, sess_fx):
    print(f"\nDESIGN sess_fx={sess_fx!r}")
