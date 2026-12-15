"""The openarm-code-v1 contract: constants and validators.

openarm-code-v1 is openarm-v1 plus, for every camera, a depth image, the pinhole
intrinsics and the camera-to-robot-base transform. Actions are unchanged.
See docs/openarm-code-v1.md in this repository for the field definitions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from roboeval_policy_sdk.abi import openarm_v1
from roboeval_policy_sdk.abi.openarm_v1 import (
    ACTION_DIM,
    CAMERA_KEYS,
    CONTROL_RATE_HZ,
    IMAGE_SHAPE,
    JOINT_NAMES,
    STATE_DIM,
    STATE_LAYOUT,
)
from roboeval_policy_sdk.errors import ContractViolation, Verdict
from roboeval_policy_sdk.observation import CodeObservation

__all__ = [
    "ACTION_DIM", "BASE_FRAME", "BASE_POLICY_API", "CAMERA_FRAME_CONVENTION", "CAMERA_KEYS",
    "CONTROL_RATE_HZ", "DEPTH_INVALID", "DEPTH_SHAPE", "IMAGE_SHAPE", "JOINT_NAMES",
    "OPENARM_CODE_V1", "POLICY_API", "STATE_DIM", "STATE_LAYOUT", "ContractSpec",
    "validate_action", "validate_observation",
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
        # Exact types, never coerced: a list, a bool or a numpy integer is refused here.
        # camera_keys and joint_names entries, policy_api and base_frame: exactly a non-empty
        # str. state_layout segment names: non-empty and distinct.
        for field in ("camera_keys", "joint_names"):
            value = getattr(self, field)
            if type(value) is not tuple or not all(type(name) is str for name in value):
                raise ValueError(f"{field} must be a tuple of str, got {value!r}")
            if "" in value:
                raise ValueError(f"{field} must not contain an empty name, got {value!r}")
        for field in ("image_shape", "depth_shape"):
            value = getattr(self, field)
            if type(value) is not tuple or not all(type(n) is int and n > 0 for n in value):
                raise ValueError(f"{field} must be a tuple of positive int, got {value!r}")
        if len(self.image_shape) != 3 or self.image_shape[2] != 3:
            raise ValueError(f"image_shape must be (height, width, 3), got {self.image_shape!r}")
        if len(self.depth_shape) != 2:
            raise ValueError(f"depth_shape must be (height, width), got {self.depth_shape!r}")
        if self.depth_shape != self.image_shape[:2]:
            raise ValueError(
                f"depth_shape must equal the image's (height, width) {self.image_shape[:2]!r}, "
                f"got {self.depth_shape!r}"
            )
        layout = self.state_layout
        if type(layout) is not tuple or not all(
            type(seg) is tuple
            and len(seg) == 2
            and type(seg[0]) is str
            and type(seg[1]) is int
            and seg[1] > 0
            for seg in layout
        ):
            raise ValueError(
                f"state_layout must be a tuple of (str, positive int) pairs, got {layout!r}"
            )
        names = tuple(name for name, _ in layout)
        if not all(names) or len(set(names)) != len(names):
            raise ValueError(
                f"state_layout segment names must be non-empty and distinct, got {names!r}"
            )
        for field in ("policy_api", "base_frame"):
            value = getattr(self, field)
            if type(value) is not str or not value:
                raise ValueError(f"{field} must be a non-empty str, got {value!r}")
        if type(self.control_rate_hz) is not int:
            raise ValueError(f"control_rate_hz must be an int, got {self.control_rate_hz!r}")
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

_INTRINSICS_SHAPE = (3, 3)
_TRANSFORM_SHAPE = (4, 4)
_ROTATION_TOLERANCE = 1e-5
_LIMIT_TOLERANCE = 1e-6
_LAST_ROW_TOLERANCE = 1e-9


def _check_limits(joint_limits, spec: ContractSpec) -> np.ndarray:
    try:
        limits = np.asarray(joint_limits, dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"joint_limits is not a numeric array: {exc}") from exc
    if limits.shape != (spec.action_dim, 2):
        raise ValueError(f"joint_limits must have shape ({spec.action_dim}, 2), got {limits.shape}")
    if not np.all(np.isfinite(limits)):
        raise ValueError("joint_limits contains NaN or infinite values")
    if np.any(limits[:, 0] > limits[:, 1]):
        raise ValueError("joint_limits has lo > hi for at least one joint")
    return limits


def validate_action(
    action, joint_limits: np.ndarray | None = None, *, spec: ContractSpec = OPENARM_CODE_V1
) -> np.ndarray:
    """Validate one predicted action; return it cast to float32. No silent coercion.

    Same checks and verdict order as the openarm-v1 action check. Limits are checked when
    ``joint_limits`` is passed: a finite (``spec.action_dim``, 2) array with lo <= hi; anything
    else raises ValueError (a harness fault, not a verdict). When it is None and ``spec`` has the
    OpenArm joint set, the packaged limits file (``openarm_v1.load_joint_limits()``) is used; it
    returns None while this SDK ships no limits file, so an evaluator must pass its own limits.
    Another spec gets no fallback.
    """
    if joint_limits is not None:
        limits = _check_limits(joint_limits, spec)
    elif spec.joint_names == openarm_v1.JOINT_NAMES:
        # Provisional (absent joint limits): the packaged file does not exist yet. Called
        # through the module so a test can replace it.
        packaged = openarm_v1.load_joint_limits()
        limits = None if packaged is None else _check_limits(packaged, spec)
    else:
        limits = None
    # Type-check first: np.asarray itself raises on a ragged sequence, and that raw numpy
    # ValueError would escape the participant-attributed region as a harness fault.
    try:
        arr = np.asarray(action)
    except (ValueError, TypeError) as exc:
        raise ContractViolation(
            Verdict.WRONG_SHAPE,
            f"action is not a numeric array of shape ({spec.action_dim},): {exc}",
        ) from exc
    if arr.shape != (spec.action_dim,):
        raise ContractViolation(
            Verdict.WRONG_SHAPE, f"action must have shape ({spec.action_dim},), got {arr.shape}"
        )
    if not np.issubdtype(arr.dtype, np.floating):
        raise ContractViolation(
            Verdict.WRONG_DTYPE, f"action must be a floating dtype, got {arr.dtype}"
        )
    # Values beyond float32 range overflow to inf here; that is NON_FINITE, not a warning.
    with np.errstate(all="ignore"):
        arr = arr.astype(np.float32)
        finite = np.all(np.isfinite(arr))
    if not finite:
        raise ContractViolation(Verdict.NON_FINITE, "action contains NaN or infinite values")
    if limits is not None:
        lo, hi = limits[:, 0] - _LIMIT_TOLERANCE, limits[:, 1] + _LIMIT_TOLERANCE
        bad = np.where((arr < lo) | (arr > hi))[0]
        if bad.size:
            names = ", ".join(spec.joint_names[i] for i in bad[:4])
            raise ContractViolation(Verdict.JOINT_LIMIT, f"action exceeds joint limits at: {names}")
    return arr


def _check_keys(field: str, mapping: dict, spec: ContractSpec) -> None:
    """Every camera present (MISSING_CAMERA) and no extras (BAD_OBSERVATION)."""
    # Exactly a dict: a subclass can answer iteration, `in` and indexing differently.
    if type(mapping) is not dict:
        raise ContractViolation(
            Verdict.BAD_OBSERVATION,
            f"{field} must be a dict keyed by camera name, got {type(mapping).__name__}",
        )
    for key in spec.camera_keys:
        if key not in mapping:
            raise ContractViolation(Verdict.MISSING_CAMERA, f"missing {field} for camera {key!r}")
    extra = set(mapping) - set(spec.camera_keys)
    if extra:
        raise ContractViolation(
            Verdict.BAD_OBSERVATION,
            f"unexpected camera keys in {field}: {', '.join(sorted(map(repr, extra)))}",
        )


def _check_array(
    field: str,
    key: str,
    value,
    shape: tuple[int, ...],
    dtype: type[np.generic],
) -> np.ndarray:
    """Common type, shape, dtype and finiteness checks for a per-camera array."""
    # Before .shape: a list would otherwise surface as a bare AttributeError.
    # Exactly an ndarray: a subclass (np.ma.MaskedArray, np.matrix) changes array semantics.
    if type(value) is not np.ndarray:
        raise ContractViolation(
            Verdict.BAD_OBSERVATION,
            f"{field} {key!r} must be exactly an np.ndarray, got {type(value).__name__}",
        )
    if value.shape != shape:
        raise ContractViolation(
            Verdict.WRONG_SHAPE, f"{field} {key!r} must be {shape}, got {value.shape}"
        )
    if value.dtype != dtype:
        raise ContractViolation(
            Verdict.WRONG_DTYPE,
            f"{field} {key!r} must be {np.dtype(dtype).name}, got {value.dtype}",
        )
    return value


def _check_finite(field: str, key: str, value: np.ndarray) -> None:
    if not np.all(np.isfinite(value)):
        raise ContractViolation(
            Verdict.NON_FINITE, f"{field} {key!r} contains NaN or infinite values"
        )


def _validate_depth(depth: dict, spec: ContractSpec) -> None:
    _check_keys("depth", depth, spec)
    for key in spec.camera_keys:
        d = _check_array("depth", key, depth[key], spec.depth_shape, np.float32)
        _check_finite("depth", key, d)
        if np.any(d < 0):
            raise ContractViolation(
                Verdict.BAD_OBSERVATION,
                f"depth {key!r} has negative values; invalid pixels must be 0.0",
            )


def _validate_intrinsics(intrinsics: dict, spec: ContractSpec) -> None:
    _check_keys("intrinsics", intrinsics, spec)
    width, height = spec.depth_shape[1], spec.depth_shape[0]
    for key in spec.camera_keys:
        k = _check_array("intrinsics", key, intrinsics[key], _INTRINSICS_SHAPE, np.float64)
        _check_finite("intrinsics", key, k)

        def bad(problem: str, key: str = key) -> ContractViolation:
            return ContractViolation(Verdict.BAD_OBSERVATION, f"intrinsics {key!r}: {problem}")

        if not k[0, 0] > 0 or not k[1, 1] > 0:
            raise bad(f"focal lengths must be positive, got fx={k[0, 0]}, fy={k[1, 1]}")
        if k[1, 0] != 0 or k[2, 0] != 0 or k[2, 1] != 0 or k[2, 2] != 1:
            raise bad("bottom row and K[1,0] must be [0, 0, 1] and 0 (pinhole matrix)")
        if k[0, 1] != 0:
            raise bad(f"skew K[0,1] must be 0, got {k[0, 1]}")
        if not 0 <= k[0, 2] <= width or not 0 <= k[1, 2] <= height:
            raise bad(
                f"principal point ({k[0, 2]}, {k[1, 2]}) must lie inside the {width}x{height} image"
            )


def _validate_camera_to_base(transforms: dict, spec: ContractSpec) -> None:
    _check_keys("camera_to_base", transforms, spec)
    for key in spec.camera_keys:
        t = _check_array("camera_to_base", key, transforms[key], _TRANSFORM_SHAPE, np.float64)
        _check_finite("camera_to_base", key, t)

        def bad(problem: str, key: str = key) -> ContractViolation:
            return ContractViolation(Verdict.BAD_OBSERVATION, f"camera_to_base {key!r}: {problem}")

        if not np.allclose(t[3], [0.0, 0.0, 0.0, 1.0], rtol=0, atol=_LAST_ROW_TOLERANCE):
            raise bad(f"last row must be [0, 0, 0, 1] (tolerance 1e-9), got {t[3].tolist()}")
        r = t[:3, :3]
        # Huge finite entries overflow here; that must be a BAD_OBSERVATION, not a warning.
        with np.errstate(all="ignore"):
            err = np.max(np.abs(r.T @ r - np.eye(3)))
            det = np.linalg.det(r)
        if not err <= _ROTATION_TOLERANCE:
            raise bad(f"rotation block is not orthonormal (max |R^T R - I| = {err:.3g})")
        if not abs(det - 1.0) <= _ROTATION_TOLERANCE:
            raise bad(f"rotation block must have determinant +1, got {det:.6g}")


def validate_observation(obs: CodeObservation, *, spec: ContractSpec = OPENARM_CODE_V1) -> None:
    """Validate an openarm-code-v1 observation. Raises ContractViolation on any defect.

    Order: shared openarm-v1 fields, then depth, intrinsics, camera_to_base. ``spec`` names the
    cameras, shapes and state length (default: openarm-code-v1). The shared-field checks are
    openarm-v1's, plus additions for openarm-code-v1 only: ``obs`` must be exactly a
    ``CodeObservation``, ``state`` must be exactly an ``np.ndarray`` and each per-camera mapping
    exactly a ``dict`` (``bad_observation``; nothing is coerced), and a non-finite state is
    ``non_finite``.
    """
    # Exactly a CodeObservation: a subclass can answer attribute reads differently later.
    if type(obs) is not CodeObservation:
        raise ContractViolation(
            Verdict.BAD_OBSERVATION,
            f"observation must be a CodeObservation, got {type(obs).__name__}",
        )
    _check_keys("images", obs.images, spec)
    for key in spec.camera_keys:
        _check_array("image", key, obs.images[key], spec.image_shape, np.uint8)
    # Exactly an ndarray: a list, a masked array or any object with __array__ would otherwise
    # reach the policy as it is. Nothing is converted, so ``state`` is the array itself.
    if type(obs.state) is not np.ndarray:
        raise ContractViolation(
            Verdict.BAD_OBSERVATION,
            f"state must be exactly an np.ndarray, got {type(obs.state).__name__}",
        )
    state = obs.state
    if state.shape != (spec.state_dim,):
        raise ContractViolation(
            Verdict.WRONG_SHAPE, f"state must have shape ({spec.state_dim},), got {state.shape}"
        )
    if state.dtype != np.float32:
        raise ContractViolation(Verdict.WRONG_DTYPE, f"state must be float32, got {state.dtype}")
    if not np.all(np.isfinite(state)):
        raise ContractViolation(Verdict.NON_FINITE, "state contains NaN or infinite values")
    if not isinstance(obs.language, str) or not obs.language:
        raise ContractViolation(Verdict.BAD_OBSERVATION, "language must be a non-empty string")
    _validate_depth(obs.depth, spec)
    _validate_intrinsics(obs.intrinsics, spec)
    _validate_camera_to_base(obs.camera_to_base, spec)
