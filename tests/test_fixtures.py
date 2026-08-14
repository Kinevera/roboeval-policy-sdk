import numpy as np

from roboeval_policy_sdk.abi import openarm_v1 as abi
from roboeval_policy_sdk.fixtures.format import load_fixture, save_fixture
from roboeval_policy_sdk.fixtures.synthetic import make_synthetic_fixture


def test_synthetic_fixture_is_abi_valid():
    fx = make_synthetic_fixture(n_episodes=2, n_steps=3, seed=0)
    assert fx.policy_api == abi.POLICY_API and len(fx.episodes) == 2
    for ep in fx.episodes:
        assert len(ep.steps) == 3
        for obs in ep.steps:
            abi.validate_observation(obs)


def test_synthetic_fixture_deterministic():
    a = make_synthetic_fixture(seed=7)
    b = make_synthetic_fixture(seed=7)
    assert np.array_equal(a.episodes[0].steps[0].images["front"],
                          b.episodes[0].steps[0].images["front"])


def test_save_load_roundtrip(tmp_path):
    fx = make_synthetic_fixture(n_episodes=1, n_steps=2, seed=1)
    path = tmp_path / "fx.npz"
    save_fixture(fx, path)
    loaded = load_fixture(path)
    assert loaded.name == fx.name and loaded.policy_api == fx.policy_api
    assert loaded.episodes[0].seed == fx.episodes[0].seed
    assert loaded.episodes[0].language == fx.episodes[0].language
    assert np.array_equal(loaded.episodes[0].steps[1].state, fx.episodes[0].steps[1].state)
    assert np.array_equal(loaded.episodes[0].steps[1].images["wrist_left"],
                          fx.episodes[0].steps[1].images["wrist_left"])
