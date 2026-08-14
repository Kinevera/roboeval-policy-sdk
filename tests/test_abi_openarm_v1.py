import numpy as np
import pytest

from roboeval_policy_sdk import ContractViolation, Observation, Verdict
from roboeval_policy_sdk.abi import openarm_v1 as abi


def _valid_obs():
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    return Observation(
        images={k: img.copy() for k in abi.CAMERA_KEYS},
        state=np.zeros(16, dtype=np.float32),
        language="Pack one required item into the carton and leave it stable.",
    )


def test_constants_frozen():
    assert abi.POLICY_API == "openarm-v1"
    assert abi.CAMERA_KEYS == ("front", "high_opposite", "wrist_left", "wrist_right")
    assert abi.IMAGE_SHAPE == (360, 640, 3)
    assert abi.STATE_DIM == abi.ACTION_DIM == 16
    assert abi.STATE_LAYOUT == (
        ("left_arm", 7), ("left_gripper", 1), ("right_arm", 7), ("right_gripper", 1))
    assert len(abi.JOINT_NAMES) == 16
    assert abi.JOINT_NAMES[7] == "openarm_left_finger_joint1"
    assert abi.CONTROL_RATE_HZ == 60


def test_validate_action_accepts_and_casts():
    out = abi.validate_action(np.zeros(16, dtype=np.float64))
    assert out.dtype == np.float32 and out.shape == (16,)


@pytest.mark.parametrize("bad,verdict", [
    (np.zeros(18, np.float32), Verdict.WRONG_SHAPE),
    (np.zeros((16, 1), np.float32), Verdict.WRONG_SHAPE),
    (np.zeros(16, np.int32), Verdict.WRONG_DTYPE),
    (np.full(16, np.nan, np.float32), Verdict.NON_FINITE),
])
def test_validate_action_rejects(bad, verdict):
    with pytest.raises(ContractViolation) as e:
        abi.validate_action(bad)
    assert e.value.verdict is verdict


def test_validate_action_rejects_a_ragged_sequence_as_a_typed_verdict():
    """A ragged list from predict() is the policy's fault, not a raw numpy ValueError."""
    with pytest.raises(ContractViolation) as e:
        abi.validate_action([[0.0, 0.0], [0.0]])
    assert e.value.verdict is Verdict.WRONG_SHAPE


def test_validate_action_joint_limits_when_provided():
    limits = np.stack([np.full(16, -1.0), np.full(16, 1.0)], axis=1).astype(np.float32)
    abi.validate_action(np.zeros(16, np.float32), joint_limits=limits)
    with pytest.raises(ContractViolation) as e:
        abi.validate_action(np.full(16, 2.0, np.float32), joint_limits=limits)
    assert e.value.verdict is Verdict.JOINT_LIMIT


def test_load_joint_limits_none_until_frozen_file_lands():
    assert abi.load_joint_limits() is None


def test_validate_observation_accepts_valid():
    abi.validate_observation(_valid_obs())


def test_validate_observation_rejects_missing_camera():
    obs = _valid_obs()
    del obs.images["wrist_right"]
    with pytest.raises(ContractViolation) as e:
        abi.validate_observation(obs)
    assert e.value.verdict is Verdict.MISSING_CAMERA


def test_validate_observation_rejects_a_non_array_image():
    """Reached before .shape: a list image would otherwise surface as an AttributeError."""
    obs = _valid_obs()
    obs.images["front"] = [[0, 0, 0]]
    with pytest.raises(ContractViolation) as e:
        abi.validate_observation(obs)
    assert e.value.verdict is Verdict.BAD_OBSERVATION
    assert "front" in str(e.value)


@pytest.mark.parametrize("mutate,verdict", [
    (lambda o: o.images.update(extra=np.zeros((360, 640, 3), np.uint8)), Verdict.BAD_OBSERVATION),
    (lambda o: o.images.update(front=np.zeros((480, 640, 3), np.uint8)), Verdict.WRONG_SHAPE),
    (lambda o: o.images.update(front=np.zeros((360, 640, 3), np.float32)), Verdict.WRONG_DTYPE),
    (lambda o: setattr(o, "state", np.zeros(18, np.float32)), Verdict.WRONG_SHAPE),
    (lambda o: setattr(o, "language", ""), Verdict.BAD_OBSERVATION),
])
def test_validate_observation_rejects(mutate, verdict):
    obs = _valid_obs()
    mutate(obs)
    with pytest.raises(ContractViolation) as e:
        abi.validate_observation(obs)
    assert e.value.verdict is verdict
