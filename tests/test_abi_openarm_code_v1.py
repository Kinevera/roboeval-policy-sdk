"""The openarm-code-v1 contract: constants, ContractSpec and validators."""
from __future__ import annotations

import ast
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

from roboeval_policy_sdk import ContractViolation, Verdict
from roboeval_policy_sdk.abi import openarm_code_v1, openarm_v1
from roboeval_policy_sdk.abi.openarm_code_v1 import (
    ACTION_DIM,
    BASE_FRAME,
    BASE_POLICY_API,
    CAMERA_FRAME_CONVENTION,
    CAMERA_KEYS,
    CONTROL_RATE_HZ,
    DEPTH_INVALID,
    DEPTH_SHAPE,
    IMAGE_SHAPE,
    JOINT_NAMES,
    OPENARM_CODE_V1,
    POLICY_API,
    STATE_DIM,
    STATE_LAYOUT,
    ContractSpec,
    validate_action,
)

# The one literal the frame name is pinned to; the name is a contract value.
EXPECTED_BASE_FRAME = "arm_origin"

SMALL = ContractSpec(
    policy_api="small-code-v1",
    camera_keys=("front", "wrist_left"),
    image_shape=IMAGE_SHAPE,
    depth_shape=DEPTH_SHAPE,
    joint_names=JOINT_NAMES[:8],
    state_layout=(("left_arm", 7), ("left_gripper", 1)),
    control_rate_hz=30,
    base_frame=BASE_FRAME,
)


def test_constants():
    assert POLICY_API == "openarm-code-v1"
    assert BASE_POLICY_API == "openarm-v1"
    assert DEPTH_SHAPE == (360, 640)
    assert DEPTH_INVALID == 0.0
    assert CAMERA_FRAME_CONVENTION == "opencv"
    assert BASE_FRAME == EXPECTED_BASE_FRAME


def test_shared_constants_are_openarm_v1s():
    assert openarm_code_v1.CAMERA_KEYS is openarm_v1.CAMERA_KEYS
    assert openarm_code_v1.JOINT_NAMES is openarm_v1.JOINT_NAMES
    assert openarm_code_v1.STATE_LAYOUT is openarm_v1.STATE_LAYOUT
    assert openarm_code_v1.IMAGE_SHAPE == openarm_v1.IMAGE_SHAPE
    assert openarm_code_v1.STATE_DIM == openarm_v1.STATE_DIM
    assert openarm_code_v1.ACTION_DIM == openarm_v1.ACTION_DIM
    assert openarm_code_v1.CONTROL_RATE_HZ == openarm_v1.CONTROL_RATE_HZ


def test_default_spec_is_openarm_code_v1():
    assert OPENARM_CODE_V1.policy_api == POLICY_API
    assert OPENARM_CODE_V1.camera_keys == CAMERA_KEYS
    assert OPENARM_CODE_V1.image_shape == IMAGE_SHAPE
    assert OPENARM_CODE_V1.depth_shape == DEPTH_SHAPE
    assert OPENARM_CODE_V1.joint_names == JOINT_NAMES
    assert OPENARM_CODE_V1.state_layout == STATE_LAYOUT
    assert OPENARM_CODE_V1.control_rate_hz == CONTROL_RATE_HZ
    assert OPENARM_CODE_V1.base_frame == BASE_FRAME
    assert OPENARM_CODE_V1.state_dim == STATE_DIM == 16
    assert OPENARM_CODE_V1.action_dim == ACTION_DIM == 16


def test_spec_is_frozen_and_keyword_only():
    with pytest.raises(dataclasses.FrozenInstanceError):
        OPENARM_CODE_V1.policy_api = "x"  # type: ignore[misc]
    with pytest.raises(TypeError):
        ContractSpec("x")  # type: ignore[misc]


def test_spec_rejects_inconsistent_fields():
    with pytest.raises(ValueError, match="state_layout"):
        dataclasses.replace(SMALL, state_layout=(("left_arm", 7),))
    with pytest.raises(ValueError, match="camera_keys"):
        dataclasses.replace(SMALL, camera_keys=("front", "front"))
    with pytest.raises(ValueError, match="control_rate_hz"):
        dataclasses.replace(SMALL, control_rate_hz=0)
    with pytest.raises(ValueError, match="joint_names"):
        dataclasses.replace(SMALL, joint_names=(JOINT_NAMES[0],) * 8)


def test_module_imports_only_stdlib_numpy_and_the_sdk():
    for module in (openarm_code_v1,):
        path = Path(module.__file__)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                roots = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    continue
                roots = [(node.module or "").split(".")[0]]
            else:
                continue
            for root in roots:
                allowed = root in sys.stdlib_module_names or root in {
                    "numpy", "__future__", "roboeval_policy_sdk"}
                assert allowed, f"{path.name} imports {root!r}"


# --- validate_action ---------------------------------------------------------------------

LIMITS = np.tile(np.array([[-1.0, 1.0]], dtype=np.float32), (ACTION_DIM, 1))


def _verdict(action, **kw):
    with pytest.raises(ContractViolation) as info:
        validate_action(action, **kw)
    return info.value.verdict


def test_float32_accepted():
    a = np.zeros(ACTION_DIM, np.float32)
    out = validate_action(a)
    assert out.dtype == np.float32
    assert np.array_equal(out, a)


def test_float64_accepted_and_cast():
    out = validate_action(np.full(ACTION_DIM, 0.5, np.float64))
    assert out.dtype == np.float32


def test_wrong_shape():
    assert _verdict(np.zeros(15, np.float32)) is Verdict.WRONG_SHAPE


def test_ragged_list():
    assert _verdict([[1.0, 2.0], [3.0]]) is Verdict.WRONG_SHAPE


def test_integer_dtype():
    assert _verdict(np.zeros(ACTION_DIM, np.int64)) is Verdict.WRONG_DTYPE


def test_nan():
    a = np.zeros(ACTION_DIM, np.float32)
    a[3] = np.nan
    assert _verdict(a) is Verdict.NON_FINITE


def test_out_of_limit():
    a = np.zeros(ACTION_DIM, np.float32)
    a[2] = 1.5
    assert _verdict(a, joint_limits=LIMITS) is Verdict.JOINT_LIMIT


def test_within_tolerance_accepted():
    a = np.zeros(ACTION_DIM, np.float32)
    a[2] = 1.0 + 5e-7
    validate_action(a, joint_limits=LIMITS)


def test_limits_skipped_when_none():
    validate_action(np.full(ACTION_DIM, 100.0, np.float32))


BAD_LIMITS = [
    np.zeros((1, 2)),
    np.zeros(ACTION_DIM),
    np.zeros((ACTION_DIM + 1, 2)),
    np.where(np.arange(ACTION_DIM * 2).reshape(ACTION_DIM, 2) == 3, np.nan, 0.0),
    np.tile(np.array([[1.0, -1.0]]), (ACTION_DIM, 1)),
    [[0.0, 1.0]] * (ACTION_DIM - 1) + [[0.0]],
]


@pytest.mark.parametrize(
    "limits", BAD_LIMITS, ids=["one-row", "1d", "17-rows", "nan", "lo-gt-hi", "ragged"])
def test_invalid_joint_limits_raise_value_error(limits):
    with pytest.raises(ValueError) as info:
        validate_action(np.zeros(ACTION_DIM, np.float32), joint_limits=limits)
    assert not isinstance(info.value, ContractViolation)


def test_huge_float64_action_is_non_finite_without_warning():
    import warnings

    a = np.zeros(ACTION_DIM, np.float64)
    a[0] = 1e300
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _verdict(a) is Verdict.NON_FINITE


def test_action_without_limits_file_is_returned_unchanged():
    assert openarm_v1.load_joint_limits() is None  # the SDK ships no limits file
    a = np.full(ACTION_DIM, 100.0, np.float32)
    out = validate_action(a)
    assert out.dtype == np.float32
    assert np.array_equal(out, a)


def test_action_outside_passed_limits_is_joint_limit():
    limits = np.tile([[-1.0, 1.0]], (ACTION_DIM, 1))
    a = np.zeros(ACTION_DIM, np.float32)
    a[5] = 1.5
    with pytest.raises(ContractViolation, match=JOINT_NAMES[5]) as info:
        validate_action(a, joint_limits=limits)
    assert info.value.verdict is Verdict.JOINT_LIMIT
    a[5] = 1.0 + 5e-7
    validate_action(a, joint_limits=limits)


def test_limits_fallback_uses_the_packaged_file(monkeypatch):
    monkeypatch.setattr(
        openarm_v1, "load_joint_limits",
        lambda: np.tile(np.array([[-1.0, 1.0]], np.float32), (ACTION_DIM, 1)))
    a = np.zeros(ACTION_DIM, np.float32)
    a[1] = 1.5
    assert _verdict(a) is Verdict.JOINT_LIMIT


def test_limits_fallback_is_only_for_the_openarm_joint_set(monkeypatch):
    calls = []

    def packaged():
        calls.append(1)
        return np.tile(np.array([[-1.0, 1.0]], np.float32), (ACTION_DIM, 1))

    monkeypatch.setattr(openarm_v1, "load_joint_limits", packaged)
    out = validate_action(np.zeros(8, np.float32), spec=SMALL)
    assert out.shape == (8,)
    assert calls == []


def test_passed_limits_are_checked_before_the_action():
    with pytest.raises(ValueError):
        validate_action(np.zeros(15, np.float32), joint_limits=np.zeros((1, 2)))
