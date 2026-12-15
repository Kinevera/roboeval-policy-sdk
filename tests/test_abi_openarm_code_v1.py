"""The openarm-code-v1 contract: constants, ContractSpec and validators."""
from __future__ import annotations

import ast
import dataclasses
import sys
from pathlib import Path

import pytest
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
)

from roboeval_policy_sdk.abi import openarm_code_v1, openarm_v1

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
