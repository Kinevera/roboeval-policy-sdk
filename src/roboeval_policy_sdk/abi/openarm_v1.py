"""The frozen openarm-v1 canonical ABI: constants and validators.

The trusted evaluator presents exactly this view to every policy; the SDK
validates against the same constants so local runs match scored runs.
"""
from __future__ import annotations

import json
from importlib import resources

import numpy as np

from roboeval_policy_sdk.errors import ContractViolation, Verdict
from roboeval_policy_sdk.observation import Observation

POLICY_API = "openarm-v1"
CAMERA_KEYS = ("front", "high_opposite", "wrist_left", "wrist_right")
IMAGE_SHAPE = (360, 640, 3)
STATE_DIM = 16
ACTION_DIM = 16
STATE_LAYOUT = (("left_arm", 7), ("left_gripper", 1), ("right_arm", 7), ("right_gripper", 1))
JOINT_NAMES = tuple(
    [f"openarm_left_joint{i}" for i in range(1, 8)]
    + ["openarm_left_finger_joint1"]
    + [f"openarm_right_joint{i}" for i in range(1, 8)]
    + ["openarm_right_finger_joint1"]
)
CONTROL_RATE_HZ = 60

_LIMITS_RESOURCE = "openarm_v1_limits.json"
_LIMIT_TOLERANCE = 1e-6


def load_joint_limits() -> np.ndarray | None:
    """Return the frozen (16, 2) lo/hi joint limits, or None until the file lands.

    The authoritative source is the evaluator's robot metadata/USD; the frozen
    copy is generated from that authority (spec §3.1), never hand-typed here.
    """
    path = resources.files("roboeval_policy_sdk.abi").joinpath(f"data/{_LIMITS_RESOURCE}")
    if not path.is_file():
        return None
    limits = np.asarray(
        json.loads(path.read_text(encoding="utf-8"))["limits"], dtype=np.float32)
    if limits.shape != (ACTION_DIM, 2):
        raise ValueError(f"corrupt joint-limits file: shape {limits.shape}")
    return limits


def validate_action(action, joint_limits: np.ndarray | None = None) -> np.ndarray:
    """Validate one predicted action; return it cast to float32. No silent coercion."""
    # Type-check first: np.asarray itself raises on a ragged sequence, and that raw numpy
    # ValueError would escape the participant-attributed region as a harness fault.
    try:
        arr = np.asarray(action)
    except (ValueError, TypeError) as exc:
        raise ContractViolation(
            Verdict.WRONG_SHAPE,
            f"action is not a numeric array of shape ({ACTION_DIM},): {exc}") from exc
    if arr.shape != (ACTION_DIM,):
        raise ContractViolation(
            Verdict.WRONG_SHAPE, f"action must have shape ({ACTION_DIM},), got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.floating):
        raise ContractViolation(
            Verdict.WRONG_DTYPE, f"action must be a floating dtype, got {arr.dtype}")
    arr = arr.astype(np.float32)
    if not np.all(np.isfinite(arr)):
        raise ContractViolation(Verdict.NON_FINITE, "action contains NaN or infinite values")
    limits = joint_limits if joint_limits is not None else load_joint_limits()
    if limits is not None:
        lo, hi = limits[:, 0] - _LIMIT_TOLERANCE, limits[:, 1] + _LIMIT_TOLERANCE
        bad = np.where((arr < lo) | (arr > hi))[0]
        if bad.size:
            names = ", ".join(JOINT_NAMES[i] for i in bad[:4])
            raise ContractViolation(
                Verdict.JOINT_LIMIT, f"action exceeds joint limits at: {names}")
    return arr


def validate_observation(obs: Observation) -> None:
    """Validate a canonical observation. Raises ContractViolation on any defect."""
    for key in CAMERA_KEYS:
        if key not in obs.images:
            raise ContractViolation(Verdict.MISSING_CAMERA, f"missing camera image: {key!r}")
    extra = set(obs.images) - set(CAMERA_KEYS)
    if extra:
        raise ContractViolation(
            Verdict.BAD_OBSERVATION, f"unexpected camera keys: {sorted(extra)}")
    for key in CAMERA_KEYS:
        img = obs.images[key]
        # Before .shape: a list image would otherwise surface as a bare AttributeError.
        if not isinstance(img, np.ndarray):
            raise ContractViolation(
                Verdict.BAD_OBSERVATION, f"image {key!r} is not an ndarray")
        if img.shape != IMAGE_SHAPE:
            raise ContractViolation(
                Verdict.WRONG_SHAPE, f"image {key!r} must be {IMAGE_SHAPE}, got {img.shape}")
        if img.dtype != np.uint8:
            raise ContractViolation(
                Verdict.WRONG_DTYPE, f"image {key!r} must be uint8, got {img.dtype}")
    state = np.asarray(obs.state)
    if state.shape != (STATE_DIM,):
        raise ContractViolation(
            Verdict.WRONG_SHAPE, f"state must have shape ({STATE_DIM},), got {state.shape}")
    if state.dtype != np.float32:
        raise ContractViolation(
            Verdict.WRONG_DTYPE, f"state must be float32, got {state.dtype}")
    if not isinstance(obs.language, str) or not obs.language:
        raise ContractViolation(Verdict.BAD_OBSERVATION, "language must be a non-empty string")
