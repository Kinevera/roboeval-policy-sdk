import dataclasses
import typing

import numpy as np
import pytest

from roboeval_policy_sdk import ContractViolation, Observation, ParticipantVisibleError
from roboeval_policy_sdk.abi import openarm_code_v1, openarm_v1
from roboeval_policy_sdk.abi.registry import SUPPORTED_POLICY_APIS, get_policy_api
from roboeval_policy_sdk.fixtures.format import Fixture
from roboeval_policy_sdk.fixtures.synthetic import make_synthetic_fixture
from roboeval_policy_sdk.observation import CodeObservation
from roboeval_policy_sdk.submission.schema import SubmissionManifest


def test_supported_policy_apis():
    assert SUPPORTED_POLICY_APIS == ("openarm-v1", "openarm-code-v1")


def test_supported_policy_apis_are_the_registry_keys():
    from roboeval_policy_sdk.abi import registry

    assert SUPPORTED_POLICY_APIS == tuple(registry._POLICY_APIS)


def test_manifest_literal_matches_the_registry():
    annotation = SubmissionManifest.model_fields["policy_api"].annotation
    assert typing.get_args(annotation) == SUPPORTED_POLICY_APIS


def test_openarm_v1_entry():
    api = get_policy_api("openarm-v1")
    assert api.name == "openarm-v1"
    assert api.observation_class is Observation
    assert api.validate_observation is openarm_v1.validate_observation
    assert api.validate_action is openarm_v1.validate_action
    assert api.camera_keys == openarm_v1.CAMERA_KEYS
    fx = api.synthetic_fixture(n_episodes=1, n_steps=2)
    assert isinstance(fx, Fixture)
    assert fx.policy_api == "openarm-v1"
    ref = make_synthetic_fixture(n_episodes=1, n_steps=2)
    for got, want in zip(fx.episodes[0].steps, ref.episodes[0].steps, strict=True):
        assert np.array_equal(got.state, want.state)
        for cam in openarm_v1.CAMERA_KEYS:
            assert np.array_equal(got.images[cam], want.images[cam])


def test_openarm_code_v1_entry():
    api = get_policy_api("openarm-code-v1")
    assert api.name == "openarm-code-v1"
    assert api.observation_class is CodeObservation
    assert api.validate_observation is openarm_code_v1.validate_observation
    assert api.validate_action is openarm_code_v1.validate_action
    assert api.camera_keys == openarm_code_v1.CAMERA_KEYS
    fx = api.synthetic_fixture(n_episodes=1, n_steps=2)
    assert isinstance(fx, Fixture)
    assert fx.policy_api == "openarm-code-v1"
    ref = make_synthetic_fixture(1, 2, policy_api="openarm-code-v1")
    for got, want in zip(fx.episodes[0].steps, ref.episodes[0].steps, strict=True):
        assert np.array_equal(got.state, want.state)
        for cam in openarm_code_v1.CAMERA_KEYS:
            assert np.array_equal(got.images[cam], want.images[cam])
            assert np.array_equal(got.depth[cam], want.depth[cam])
            assert np.array_equal(got.intrinsics[cam], want.intrinsics[cam])
            assert np.array_equal(got.camera_to_base[cam], want.camera_to_base[cam])


def test_policy_api_is_frozen():
    api = get_policy_api("openarm-v1")
    with pytest.raises(dataclasses.FrozenInstanceError):
        api.name = "x"  # type: ignore[misc]


@pytest.mark.parametrize("name", ["openarm-v9", None, ["x"], {}, 5])
def test_unknown_policy_api_is_a_participant_visible_error(name):
    with pytest.raises(ParticipantVisibleError) as info:
        get_policy_api(name)
    assert not isinstance(info.value, ContractViolation)
    msg = str(info.value)
    assert repr(name) in msg
    assert "openarm-v1" in msg and "openarm-code-v1" in msg
