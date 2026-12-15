"""The openarm-code-v1 contract: constants and validators.

openarm-code-v1 is openarm-v1 plus, for every camera, a depth image, the pinhole
intrinsics and the camera-to-robot-base transform. Actions are unchanged.
See docs/openarm-code-v1.md in this repository for the field definitions.
"""
from __future__ import annotations

from dataclasses import dataclass

from roboeval_policy_sdk.abi.openarm_v1 import (
    ACTION_DIM,
    CAMERA_KEYS,
    CONTROL_RATE_HZ,
    IMAGE_SHAPE,
    JOINT_NAMES,
    STATE_DIM,
    STATE_LAYOUT,
)

__all__ = [
    "ACTION_DIM", "BASE_FRAME", "BASE_POLICY_API", "CAMERA_FRAME_CONVENTION", "CAMERA_KEYS",
    "CONTROL_RATE_HZ", "DEPTH_INVALID", "DEPTH_SHAPE", "IMAGE_SHAPE", "JOINT_NAMES",
    "OPENARM_CODE_V1", "POLICY_API", "STATE_DIM", "STATE_LAYOUT", "ContractSpec",
]

POLICY_API = "openarm-code-v1"
BASE_POLICY_API = "openarm-v1"

DEPTH_SHAPE = (360, 640)
DEPTH_INVALID = 0.0
CAMERA_FRAME_CONVENTION = "opencv"
# Robot base frame: the OpenArm v2 bimanual model's root frame, the parent of both arm base
# links (x forward, z up).
BASE_FRAME = "arm_origin"


@dataclass(frozen=True, kw_only=True)
class ContractSpec:
    """The shape of a Policy API contract: what the validators check an observation and an
    action against. ``OPENARM_CODE_V1`` is openarm-code-v1.

    Standard library only, like the rest of this package. Both ``validate_*`` functions take it
    as the keyword ``spec=`` and default to ``OPENARM_CODE_V1``.
    """

    policy_api: str
    camera_keys: tuple[str, ...]
    image_shape: tuple[int, int, int]  # (height, width, 3), uint8
    depth_shape: tuple[int, int]  # (height, width), float32 metres
    joint_names: tuple[str, ...]  # state and action order
    state_layout: tuple[tuple[str, int], ...]  # (segment name, length), in state order
    control_rate_hz: int
    base_frame: str  # the frame of camera_to_base

    def __post_init__(self) -> None:
        if not self.camera_keys or len(set(self.camera_keys)) != len(self.camera_keys):
            raise ValueError(f"camera_keys must be non-empty and distinct, got {self.camera_keys}")
        if not self.joint_names or len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError(f"joint_names must be non-empty and distinct, got {self.joint_names}")
        if sum(n for _, n in self.state_layout) != len(self.joint_names):
            raise ValueError("state_layout must cover every joint in joint_names exactly once")
        if self.control_rate_hz < 1:
            raise ValueError(f"control_rate_hz must be at least 1, got {self.control_rate_hz}")

    @property
    def state_dim(self) -> int:
        return len(self.joint_names)

    @property
    def action_dim(self) -> int:
        return len(self.joint_names)


OPENARM_CODE_V1 = ContractSpec(
    policy_api=POLICY_API,
    camera_keys=CAMERA_KEYS,
    image_shape=IMAGE_SHAPE,
    depth_shape=DEPTH_SHAPE,
    joint_names=JOINT_NAMES,
    state_layout=STATE_LAYOUT,
    control_rate_hz=CONTROL_RATE_HZ,
    base_frame=BASE_FRAME,
)
