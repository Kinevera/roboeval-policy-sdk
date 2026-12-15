"""The openarm-code-v1 contract: constants, ContractSpec and validators."""
from __future__ import annotations

import ast
import dataclasses
import sys
from pathlib import Path

import numpy as np
import pytest

from roboeval_policy_sdk import ContractViolation, Observation, Verdict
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
    validate_observation,
)
from roboeval_policy_sdk.observation import CodeObservation
from tests._codev1 import make_code_observation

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


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("camera_keys", ["front", "wrist_left"]),
        ("camera_keys", ("front", 1)),
        ("camera_keys", ("front", b"wrist_left")),
        ("camera_keys", "front"),
        ("joint_names", list(JOINT_NAMES[:8])),
        ("joint_names", JOINT_NAMES[:7] + (7,)),
        ("image_shape", [360, 640, 3]),
        ("image_shape", (360.0, 640, 3)),
        ("image_shape", (360, 640, True)),
        ("image_shape", (360, 0, 3)),
        ("image_shape", (360, -640, 3)),
        ("image_shape", (np.int64(360), 640, 3)),
        ("depth_shape", [360, 640]),
        ("depth_shape", (360, "640")),
        ("depth_shape", (True, 640)),
        ("depth_shape", (0, 640)),
        ("control_rate_hz", True),
        ("control_rate_hz", 30.0),
        ("control_rate_hz", "30"),
        ("control_rate_hz", None),
        ("control_rate_hz", np.int64(30)),
        ("control_rate_hz", -1),
    ],
)
def test_spec_refuses_a_wrong_value_at_construction_and_names_the_field(field, value):
    with pytest.raises(ValueError, match=field):
        dataclasses.replace(SMALL, **{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("state_layout", [("left_arm", 7), ("left_gripper", 1)]),
        ("state_layout", [["left_arm", 7], ["left_gripper", 1]]),
        ("state_layout", (["left_arm", 7], ["left_gripper", 1])),
        ("state_layout", None),
        ("state_layout", "left_arm"),
        ("state_layout", (("left_arm", "7"), ("left_gripper", 1))),
        ("state_layout", (("left_arm", 7.0), ("left_gripper", 1))),
        ("state_layout", (("left_arm", True), ("left_gripper", 7))),
        ("state_layout", (("left_arm", np.int64(7)), ("left_gripper", 1))),
        ("state_layout", (("left_arm", 9), ("left_gripper", -1))),
        ("state_layout", (("left_arm", 8), ("left_gripper", 0))),
        ("state_layout", ((1, 7), ("left_gripper", 1))),
        ("state_layout", (("left_arm", 7, 0), ("left_gripper", 1))),
        ("state_layout", (("left_arm",), ("left_gripper", 1))),
        ("state_layout", ("left_arm", "left_gripper")),
        ("image_shape", (360, 640)),
        ("image_shape", (360, 640, 3, 1)),
        ("image_shape", ()),
        ("image_shape", (360, 640, 4)),
        ("depth_shape", (360,)),
        ("depth_shape", (360, 640, 1)),
        ("depth_shape", ()),
        ("depth_shape", (180, 320)),
        ("depth_shape", (360, 641)),
    ],
)
def test_spec_refuses_a_wrong_layout_or_shape_length_and_names_the_field(field, value):
    with pytest.raises(ValueError, match=field):
        dataclasses.replace(SMALL, **{field: value})


class _StrSubclass(str):
    pass


@pytest.mark.parametrize(
    "layout",
    [
        (("", 7), ("left_gripper", 1)),
        (("left_arm", 7), ("", 1)),
        (("left_arm", 7), ("left_arm", 1)),
    ],
)
def test_spec_refuses_an_empty_or_duplicate_segment_name_with_the_full_message(layout):
    names = tuple(name for name, _ in layout)
    with pytest.raises(ValueError) as caught:
        dataclasses.replace(SMALL, state_layout=layout)
    assert str(caught.value) == (
        f"state_layout segment names must be non-empty and distinct, got {names!r}"
    )


@pytest.mark.parametrize("field", ["policy_api", "base_frame"])
@pytest.mark.parametrize(
    "value",
    [None, "", b"openarm", 5, ["a"], _StrSubclass("openarm"), np.str_("openarm")],
    ids=["none", "empty", "bytes", "int", "list", "str-subclass", "np-str"],
)
def test_spec_refuses_a_policy_api_or_base_frame_that_is_not_a_non_empty_str(field, value):
    with pytest.raises(ValueError) as caught:
        dataclasses.replace(SMALL, **{field: value})
    assert str(caught.value) == f"{field} must be a non-empty str, got {value!r}"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("camera_keys", ("", "wrist_left")),
        ("camera_keys", ("front", "")),
        ("camera_keys", ("", "")),
        ("joint_names", ("",) + JOINT_NAMES[1:8]),
        ("joint_names", JOINT_NAMES[:7] + ("",)),
    ],
)
def test_spec_refuses_an_empty_camera_key_or_joint_name_with_the_full_message(field, value):
    with pytest.raises(ValueError) as caught:
        dataclasses.replace(SMALL, **{field: value})
    assert str(caught.value) == f"{field} must not contain an empty name, got {value!r}"


def test_spec_accepts_a_whitespace_only_name_because_only_the_empty_str_is_empty():
    # No normalisation: " " is a name. A segment name, a camera key and a joint name.
    dataclasses.replace(SMALL, state_layout=((" ", 7), ("left_gripper", 1)))
    dataclasses.replace(SMALL, camera_keys=(" ", "wrist_left"))
    dataclasses.replace(SMALL, joint_names=(" ",) + JOINT_NAMES[1:8])


_J = JOINT_NAMES

# Every adjacent pair of checks in ContractSpec.__post_init__, in their order. Each row builds a
# spec wrong in two fields at once; the message of the EARLIER check must win, so moving any
# check past its neighbour changes a result.
_ORDER = [
    ("1 camera_keys type, 2 camera_keys empty",
     {"camera_keys": ("", 5)},
     "camera_keys must be a tuple of str, got ('', 5)"),
    ("2 camera_keys empty, 3 joint_names type",
     {"camera_keys": ("", "x"), "joint_names": list(_J[:8])},
     "camera_keys must not contain an empty name, got ('', 'x')"),
    ("3 joint_names type, 4 joint_names empty",
     {"joint_names": _J[:6] + ("", 5)},
     f"joint_names must be a tuple of str, got {_J[:6] + ('', 5)!r}"),
    ("4 joint_names empty, 5 image_shape type",
     {"joint_names": _J[:7] + ("",), "image_shape": [360, 640, 3]},
     f"joint_names must not contain an empty name, got {_J[:7] + ('',)!r}"),
    ("5 image_shape type, 6 depth_shape type",
     {"image_shape": [360, 640, 3], "depth_shape": [360, 640]},
     "image_shape must be a tuple of positive int, got [360, 640, 3]"),
    ("6 depth_shape type, 7 image_shape length",
     {"depth_shape": [360, 640], "image_shape": (360, 640)},
     "depth_shape must be a tuple of positive int, got [360, 640]"),
    ("7 image_shape length, 8 depth_shape length",
     {"image_shape": (360, 640), "depth_shape": (360,)},
     "image_shape must be (height, width, 3), got (360, 640)"),
    ("8 depth_shape length, 9 depth equals image",
     {"depth_shape": (360, 640, 1)},
     "depth_shape must be (height, width), got (360, 640, 1)"),
    ("9 depth equals image, 10 state_layout shape",
     {"depth_shape": (180, 320), "state_layout": [("left_arm", 8)]},
     "depth_shape must equal the image's (height, width) (360, 640), got (180, 320)"),
    ("10 state_layout shape, 11 segment names",
     {"state_layout": (("", 0),)},
     "state_layout must be a tuple of (str, positive int) pairs, got (('', 0),)"),
    ("11 segment names, 12 policy_api",
     {"state_layout": (("a", 7), ("a", 1)), "policy_api": ""},
     "state_layout segment names must be non-empty and distinct, got ('a', 'a')"),
    ("12 policy_api, 13 base_frame",
     {"policy_api": None, "base_frame": ""},
     "policy_api must be a non-empty str, got None"),
    ("13 base_frame, 14 control_rate_hz type",
     {"base_frame": "", "control_rate_hz": None},
     "base_frame must be a non-empty str, got ''"),
    ("14 control_rate_hz type, 15 camera_keys distinct",
     {"control_rate_hz": 1.5, "camera_keys": ("front", "front")},
     "control_rate_hz must be an int, got 1.5"),
    ("15 camera_keys distinct, 16 joint_names distinct",
     {"camera_keys": ("front", "front"), "joint_names": (_J[0],) * 8},
     "camera_keys must be non-empty and distinct, got ('front', 'front')"),
    ("16 joint_names distinct, 17 coverage",
     {"joint_names": (_J[0],) * 2},
     f"joint_names must be non-empty and distinct, got {(_J[0],) * 2}"),
    ("17 coverage, 18 control_rate_hz at least 1",
     {"state_layout": (("left_arm", 7),), "control_rate_hz": 0},
     "state_layout must cover every joint in joint_names exactly once"),
]


@pytest.mark.parametrize(
    ("changes", "message"), [row[1:] for row in _ORDER], ids=[row[0] for row in _ORDER]
)
def test_spec_checks_run_in_a_fixed_order_across_fields(changes, message):
    with pytest.raises(ValueError) as caught:
        dataclasses.replace(SMALL, **changes)
    assert str(caught.value) == message


def test_spec_is_hashable_because_every_field_is_immutable():
    assert hash(SMALL) == hash(dataclasses.replace(SMALL))
    assert hash(OPENARM_CODE_V1) == hash(dataclasses.replace(OPENARM_CODE_V1))


def test_spec_constructs_the_shipped_spec_and_never_coerces():
    assert dataclasses.replace(SMALL) == SMALL
    assert type(OPENARM_CODE_V1.camera_keys) is tuple
    assert type(OPENARM_CODE_V1.control_rate_hz) is int


def test_module_imports_only_stdlib_numpy_and_the_sdk():
    from roboeval_policy_sdk.abi import registry

    for module in (openarm_code_v1, registry):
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


# --- validate_observation ----------------------------------------------------------------

V = Verdict


def _k():
    return np.array([[457.0, 0.0, 320.0], [0.0, 457.0, 180.0], [0.0, 0.0, 1.0]])


def _t():
    from tests._codev1 import camera_to_base
    return camera_to_base()


def _set(field, value, cam=None):
    def mutate(o, camera):
        getattr(o, field)[cam or camera] = value
    return mutate


def _delete(field):
    def mutate(o, camera):
        del getattr(o, field)[camera]
    return mutate


def _edit(field, fn):
    def mutate(o, camera):
        a = getattr(o, field)[camera].copy()
        fn(a)
        getattr(o, field)[camera] = a
    return mutate


def _item(idx, value):
    def fn(a):
        a[idx] = value
    return fn


def _flip_z_column(a):
    a[:3, 2] = -a[:3, 2]


def _masked(field):
    def mutate(o, camera):
        getattr(o, field)[camera] = np.ma.masked_array(getattr(o, field)[camera])
    return mutate


def _matrix(o, camera):
    o.intrinsics[camera] = np.matrix(_k())


_IMG = np.zeros((360, 640, 3), np.uint8)
_DEPTH = np.zeros(DEPTH_SHAPE, np.float32)
_NDA = "must be exactly an np.ndarray, got"
_NF = "NaN or infinite"

# (id, mutate(obs, camera), verdict, field word, rule word)
CASES = [
    ("images-missing", _delete("images"), V.MISSING_CAMERA, "images", "missing"),
    ("depth-missing", _delete("depth"), V.MISSING_CAMERA, "depth", "missing"),
    ("intrinsics-missing", _delete("intrinsics"), V.MISSING_CAMERA, "intrinsics", "missing"),
    ("camera_to_base-missing", _delete("camera_to_base"), V.MISSING_CAMERA,
     "camera_to_base", "missing"),
    ("image-not-ndarray", _set("images", [[1.0]]), V.BAD_OBSERVATION, "image", _NDA),
    ("depth-not-ndarray", _set("depth", [[1.0]]), V.BAD_OBSERVATION, "depth", _NDA),
    ("intrinsics-not-ndarray", _set("intrinsics", [[1.0]]), V.BAD_OBSERVATION,
     "intrinsics", _NDA),
    ("camera_to_base-not-ndarray", _set("camera_to_base", [[1.0]]), V.BAD_OBSERVATION,
     "camera_to_base", _NDA),
    ("depth-masked", _masked("depth"), V.BAD_OBSERVATION, "depth", _NDA),
    ("intrinsics-matrix", _matrix, V.BAD_OBSERVATION, "intrinsics", _NDA),
    ("camera_to_base-masked", _masked("camera_to_base"), V.BAD_OBSERVATION,
     "camera_to_base", _NDA),
    ("image-shape", _set("images", np.zeros((10, 10, 3), np.uint8)), V.WRONG_SHAPE,
     "image", "must be"),
    ("depth-shape", _set("depth", np.zeros((10, 10), np.float32)), V.WRONG_SHAPE,
     "depth", "must be"),
    ("intrinsics-shape", _set("intrinsics", np.eye(4)), V.WRONG_SHAPE, "intrinsics", "must be"),
    ("camera_to_base-shape", _set("camera_to_base", np.eye(3)), V.WRONG_SHAPE,
     "camera_to_base", "must be"),
    ("image-dtype", _set("images", np.zeros((360, 640, 3), np.float32)), V.WRONG_DTYPE,
     "image", "got"),
    ("depth-dtype", _set("depth", np.zeros(DEPTH_SHAPE, np.float64)), V.WRONG_DTYPE,
     "depth", "got"),
    ("intrinsics-dtype", _set("intrinsics", _k().astype(np.float32)), V.WRONG_DTYPE,
     "intrinsics", "got"),
    ("camera_to_base-dtype", _set("camera_to_base", _t().astype(np.float32)), V.WRONG_DTYPE,
     "camera_to_base", "got"),
    ("depth-nan", _edit("depth", _item((5, 5), np.nan)), V.NON_FINITE, "depth", _NF),
    ("depth-inf", _edit("depth", _item((5, 5), np.inf)), V.NON_FINITE, "depth", _NF),
    ("depth--inf", _edit("depth", _item((5, 5), -np.inf)), V.NON_FINITE, "depth", _NF),
    ("K-nan", _edit("intrinsics", _item((0, 0), np.nan)), V.NON_FINITE, "intrinsics", _NF),
    ("K-inf", _edit("intrinsics", _item((0, 0), np.inf)), V.NON_FINITE, "intrinsics", _NF),
    ("T-nan", _edit("camera_to_base", _item((0, 3), np.nan)), V.NON_FINITE,
     "camera_to_base", _NF),
    ("T-inf", _edit("camera_to_base", _item((0, 3), np.inf)), V.NON_FINITE,
     "camera_to_base", _NF),
    ("depth-negative", _edit("depth", _item((5, 5), -0.1)), V.BAD_OBSERVATION,
     "depth", "negative"),
    ("K-fx", _edit("intrinsics", _item((0, 0), 0.0)), V.BAD_OBSERVATION, "intrinsics", "focal"),
    ("K-fy", _edit("intrinsics", _item((1, 1), -1.0)), V.BAD_OBSERVATION, "intrinsics", "focal"),
    ("K-K10", _edit("intrinsics", _item((1, 0), 0.1)), V.BAD_OBSERVATION,
     "intrinsics", "pinhole"),
    ("K-K20", _edit("intrinsics", _item((2, 0), 0.1)), V.BAD_OBSERVATION,
     "intrinsics", "pinhole"),
    ("K-K21", _edit("intrinsics", _item((2, 1), 0.1)), V.BAD_OBSERVATION,
     "intrinsics", "pinhole"),
    ("K-K22", _edit("intrinsics", _item((2, 2), 2.0)), V.BAD_OBSERVATION,
     "intrinsics", "pinhole"),
    ("K-skew", _edit("intrinsics", _item((0, 1), 0.5)), V.BAD_OBSERVATION, "intrinsics", "skew"),
    ("K-cx-negative", _edit("intrinsics", _item((0, 2), -1.0)), V.BAD_OBSERVATION,
     "intrinsics", "principal point"),
    ("K-cx-large", _edit("intrinsics", _item((0, 2), 641.0)), V.BAD_OBSERVATION,
     "intrinsics", "principal point"),
    ("K-cy-negative", _edit("intrinsics", _item((1, 2), -1.0)), V.BAD_OBSERVATION,
     "intrinsics", "principal point"),
    ("K-cy-large", _edit("intrinsics", _item((1, 2), 361.0)), V.BAD_OBSERVATION,
     "intrinsics", "principal point"),
    ("T-last-row-33", _edit("camera_to_base", _item((3, 3), 2.0)), V.BAD_OBSERVATION,
     "camera_to_base", "last row"),
    ("T-last-row-30", _edit("camera_to_base", _item((3, 0), 0.5)), V.BAD_OBSERVATION,
     "camera_to_base", "last row"),
    ("T-orthonormal", _edit("camera_to_base", _item((0, 0), 1.5)), V.BAD_OBSERVATION,
     "camera_to_base", "orthonormal"),
    ("T-reflection", _edit("camera_to_base", _flip_z_column), V.BAD_OBSERVATION,
     "camera_to_base", "determinant"),
]


def _violation(obs, **kw):
    with pytest.raises(ContractViolation) as info:
        validate_observation(obs, **kw)
    return info.value


def test_valid_observation_accepted():
    assert validate_observation(make_code_observation()) is None


def test_all_zero_depth_is_valid():
    obs = make_code_observation()
    obs.depth["front"] = np.zeros(DEPTH_SHAPE, np.float32)
    validate_observation(obs)


@pytest.mark.filterwarnings("ignore::PendingDeprecationWarning")  # the np.matrix case
@pytest.mark.parametrize("camera", CAMERA_KEYS)
@pytest.mark.parametrize(
    ("mutate", "verdict", "field", "rule"), [pytest.param(*c[1:], id=c[0]) for c in CASES])
def test_rule_violation_has_verdict_and_names_field_camera_rule(
        mutate, verdict, field, rule, camera):
    obs = make_code_observation()
    mutate(obs, camera)
    err = _violation(obs)
    msg = str(err)
    assert err.verdict is verdict
    assert field in msg
    assert repr(camera) in msg
    assert rule in msg


@pytest.mark.parametrize("field", ["images", "depth", "intrinsics", "camera_to_base"])
def test_extra_camera_key_is_bad_observation_and_named(field):
    obs = make_code_observation()
    getattr(obs, field)["extra"] = getattr(obs, field)["front"]
    err = _violation(obs)
    assert err.verdict is V.BAD_OBSERVATION
    assert field in str(err)
    assert "'extra'" in str(err)
    assert "unexpected camera keys" in str(err)


@pytest.mark.parametrize("field", ["images", "depth", "intrinsics", "camera_to_base"])
def test_extra_camera_keys_are_listed_once_quoted_and_sorted(field):
    obs = make_code_observation()
    getattr(obs, field)["zz"] = getattr(obs, field)["front"]
    getattr(obs, field)["extra"] = getattr(obs, field)["front"]
    assert str(_violation(obs)) == f"unexpected camera keys in {field}: 'extra', 'zz'"


@pytest.mark.parametrize(
    ("field", "make", "type_name"),
    [
        ("image", lambda o: o.images.update(front=np.ma.masked_array(o.images["front"])),
         "MaskedArray"),
        ("depth", lambda o: o.depth.update(front=[[1.0]]), "list"),
        ("intrinsics", lambda o: o.intrinsics.update(front=np.ma.masked_array(_k())),
         "MaskedArray"),
        ("camera_to_base", lambda o: o.camera_to_base.update(front=None), "NoneType"),
    ],
)
def test_per_camera_type_message_names_the_type_it_got(field, make, type_name):
    obs = make_code_observation()
    make(obs)
    assert str(_violation(obs)) == (
        f"{field} 'front' must be exactly an np.ndarray, got {type_name}"
    )


@pytest.mark.parametrize("field", ["images", "depth"])
def test_mixed_type_extra_keys_give_bad_observation(field):
    obs = make_code_observation()
    getattr(obs, field)[1] = getattr(obs, field)["front"]
    getattr(obs, field)["x"] = getattr(obs, field)["front"]
    assert _violation(obs).verdict is V.BAD_OBSERVATION


@pytest.mark.parametrize("field", ["images", "depth", "intrinsics", "camera_to_base"])
@pytest.mark.parametrize("bad", [None, [1, 2]], ids=["none", "list"])
def test_observation_level_violation_names_field_and_rule(field, bad):
    obs = make_code_observation()
    setattr(obs, field, bad)
    err = _violation(obs)
    assert err.verdict is V.BAD_OBSERVATION
    assert field in str(err)
    assert "must be a dict" in str(err)


def test_foreign_observation_types_are_bad_observation():
    from dataclasses import dataclass

    @dataclass
    class V1Fields:
        images: dict
        state: np.ndarray
        language: str

    base = make_code_observation()
    for foreign in (V1Fields(base.images, base.state, base.language),
                    Observation(base.images, base.state, base.language)):
        err = _violation(foreign)
        assert err.verdict is V.BAD_OBSERVATION
        assert "CodeObservation" in str(err)


@pytest.mark.parametrize("bad", ["", 5], ids=["empty", "non-string"])
def test_bad_language_is_bad_observation(bad):
    obs = make_code_observation()
    obs.language = bad
    err = _violation(obs)
    assert err.verdict is V.BAD_OBSERVATION
    assert "language" in str(err)


def test_shared_fields_are_checked_before_depth():
    obs = make_code_observation()
    obs.language = ""
    del obs.depth["front"]
    assert _violation(obs).verdict is V.BAD_OBSERVATION


def test_depth_checked_before_intrinsics_before_transform():
    obs = make_code_observation()
    del obs.camera_to_base["front"]
    obs.intrinsics["front"] = np.eye(3, dtype=np.float32)
    obs.depth["front"] = np.zeros((1, 1), np.float32)
    assert _violation(obs).verdict is V.WRONG_SHAPE
    obs.depth["front"] = np.zeros(DEPTH_SHAPE, np.float32)
    assert _violation(obs).verdict is V.WRONG_DTYPE


def test_last_row_float_noise_accepted_and_1e6_rejected():
    obs = make_code_observation()
    t = _t()
    t[3] = [1e-16, 0.0, 0.0, 1.0 - 1e-16]
    obs.camera_to_base["front"] = t
    validate_observation(obs)
    t = _t()
    t[3] = [1e-6, 0.0, 0.0, 1.0]
    obs.camera_to_base["front"] = t
    assert _violation(obs).verdict is V.BAD_OBSERVATION


def test_huge_rotation_entries_give_bad_observation_without_warnings():
    import warnings

    obs = make_code_observation()
    t = _t()
    t[0, 0] = 1e200
    obs.camera_to_base["front"] = t
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _violation(obs).verdict is V.BAD_OBSERVATION


@pytest.mark.parametrize(
    ("idx", "value"), [((0, 2), 0.0), ((0, 2), 640.0), ((1, 2), 0.0), ((1, 2), 360.0)])
def test_principal_point_boundaries_accepted(idx, value):
    obs = make_code_observation()
    k = _k()
    k[idx] = value
    obs.intrinsics["front"] = k
    validate_observation(obs)


@pytest.mark.parametrize(
    ("idx", "value"), [((0, 2), -0.1), ((0, 2), 640.1), ((1, 2), -0.1), ((1, 2), 360.1)])
def test_principal_point_just_outside_rejected(idx, value):
    obs = make_code_observation()
    k = _k()
    k[idx] = value
    obs.intrinsics["front"] = k
    assert _violation(obs).verdict is V.BAD_OBSERVATION


@pytest.mark.parametrize(("err", "ok"), [(5e-6, True), (1e-4, False)])
def test_rotation_tolerance(err, ok):
    obs = make_code_observation()
    t = _t()
    t[:3, :3] *= 1 + err / 2  # max |R^T R - I| is about err
    obs.camera_to_base["front"] = t
    if ok:
        validate_observation(obs)
    else:
        assert _violation(obs).verdict is V.BAD_OBSERVATION


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_state_is_non_finite(bad):
    obs = make_code_observation()
    s = np.zeros(16, np.float32)
    s[2] = bad
    obs.state = s
    assert _violation(obs).verdict is V.NON_FINITE


def test_ragged_state_is_bad_observation_as_a_list_and_wrong_shape_as_an_array():
    obs = make_code_observation()
    obs.state = [[1.0, 2.0], [3.0]]
    assert _violation(obs).verdict is V.BAD_OBSERVATION
    ragged = np.empty(2, dtype=object)
    ragged[0], ragged[1] = [1.0, 2.0], [3.0]
    obs.state = ragged
    assert _violation(obs).verdict is V.WRONG_SHAPE


def test_images_must_be_a_dict():
    obs = make_code_observation()
    obs.images = [1, 2]
    err = _violation(obs)
    assert err.verdict is V.BAD_OBSERVATION
    assert "images" in str(err)


def test_openarm_v1_validator_is_unchanged_by_the_new_api():
    state = np.zeros(16, np.float32)
    state[0] = np.nan
    obs = Observation(
        images={c: np.zeros((360, 640, 3), np.uint8) for c in CAMERA_KEYS},
        state=state, language="x")
    openarm_v1.validate_observation(obs)  # openarm-v1 does not check finiteness


def _small_obs(keys=("front", "wrist_left"), state_dim=8) -> CodeObservation:
    base = make_code_observation()
    return CodeObservation(
        images={c: base.images[c] for c in keys},
        state=np.zeros(state_dim, np.float32),
        language=base.language,
        depth={c: base.depth[c] for c in keys},
        intrinsics={c: base.intrinsics[c] for c in keys},
        camera_to_base={c: base.camera_to_base[c] for c in keys},
    )


def test_validators_accept_a_smaller_spec():
    validate_observation(_small_obs(), spec=SMALL)
    out = validate_action(np.zeros(8, np.float32), np.tile([-1.0, 1.0], (8, 1)), spec=SMALL)
    assert out.shape == (8,) and out.dtype == np.float32


def test_a_smaller_spec_names_its_own_cameras_state_and_actions():
    assert _violation(_small_obs(keys=("front",)), spec=SMALL).verdict is V.MISSING_CAMERA
    three = ("front", "wrist_left", "wrist_right")
    assert _violation(_small_obs(keys=three), spec=SMALL).verdict is V.BAD_OBSERVATION
    assert _violation(_small_obs(state_dim=16), spec=SMALL).verdict is V.WRONG_SHAPE
    with pytest.raises(ContractViolation) as err:
        validate_action(np.zeros(16, np.float32), spec=SMALL)
    assert err.value.verdict is V.WRONG_SHAPE
    action = np.zeros(8, np.float32)
    action[3] = 2.0
    with pytest.raises(ContractViolation, match=JOINT_NAMES[3]) as err:
        validate_action(action, np.tile([-1.0, 1.0], (8, 1)), spec=SMALL)
    assert err.value.verdict is V.JOINT_LIMIT
    with pytest.raises(ValueError, match=r"\(8, 2\)"):
        validate_action(np.zeros(8, np.float32), np.zeros((16, 2)), spec=SMALL)


def test_the_default_spec_rejects_a_smaller_robots_data():
    assert _violation(_small_obs()).verdict is V.MISSING_CAMERA
    with pytest.raises(ContractViolation) as err:
        validate_action(np.zeros(8, np.float32))
    assert err.value.verdict is V.WRONG_SHAPE


def test_spec_is_keyword_only():
    with pytest.raises(TypeError):
        validate_action(np.zeros(16, np.float32), None, SMALL)  # type: ignore[misc]
    with pytest.raises(TypeError):
        validate_observation(make_code_observation(), SMALL)  # type: ignore[misc]


# --- openarm-code-v1 takes a plain ndarray state and plain dict mappings (no coercion) -------------


class _ArrayLike:
    """Not an ndarray, but np.asarray reads it through __array__."""

    def __array__(self, dtype=None, copy=None):
        return np.zeros(16, np.float32)


class _SubArray(np.ndarray):
    pass


def _state_masked():
    return np.ma.masked_array(np.zeros(16, np.float32))


def _state_subclass():
    return np.zeros(16, np.float32).view(_SubArray)


STATE_REFUSED = {
    "list": lambda: [0.0] * 16,
    "tuple": lambda: tuple([0.0] * 16),
    "list-of-float32": lambda: [np.float32(0.0)] * 16,
    "masked": _state_masked,
    "subclass": _state_subclass,
    "array-like": _ArrayLike,
    "memoryview": lambda: memoryview(np.zeros(16, np.float32)),
}


@pytest.mark.parametrize("make", STATE_REFUSED.values(), ids=STATE_REFUSED.keys())
def test_state_that_is_not_exactly_an_ndarray_is_bad_observation(make):
    obs = make_code_observation()
    obs.state = make()
    err = _violation(obs)
    assert err.verdict is V.BAD_OBSERVATION
    assert "state" in str(err)
    assert str(err) == f"state must be exactly an np.ndarray, got {type(obs.state).__name__}"


def _read_only_state():
    s = np.zeros(16, np.float32)
    s.setflags(write=False)
    return s


def _non_contiguous_state():
    return np.zeros(32, np.float32)[::2]


@pytest.mark.parametrize("make", [_read_only_state, _non_contiguous_state],
                         ids=["read-only", "non-contiguous"])
def test_an_exact_ndarray_state_stays_accepted_when_read_only_or_strided(make):
    obs = make_code_observation()
    obs.state = make()
    assert validate_observation(obs) is None


def test_the_state_type_is_checked_before_its_shape_and_dtype():
    obs = make_code_observation()
    obs.state = [1, 2, 3]
    assert _violation(obs).verdict is V.BAD_OBSERVATION


@pytest.mark.parametrize(
    ("make", "verdict"),
    [(lambda: np.zeros(15, np.float32), V.WRONG_SHAPE), (lambda: np.zeros(16), V.WRONG_DTYPE)],
    ids=["shape", "dtype"],
)
def test_state_shape_and_dtype_checks_are_unchanged(make, verdict):
    obs = make_code_observation()
    obs.state = make()
    assert _violation(obs).verdict is verdict


class _HideIter(dict):
    """A dict whose __iter__ hides the 'extra' key the validator would otherwise refuse."""

    def __iter__(self):
        return iter([k for k in dict.__iter__(self) if k != "extra"])


class _Lying(dict):
    def __getitem__(self, key):
        return dict.__getitem__(self, key)

    def __contains__(self, key):
        return True


def _ordered(d):
    from collections import OrderedDict
    return OrderedDict(d)


def _default(d):
    from collections import defaultdict
    return defaultdict(None, d)


MAPPING_REFUSED = {
    "OrderedDict": _ordered,
    "defaultdict": _default,
    "dict-subclass": lambda d: _Lying(d),
    "hidden-key-subclass": lambda d: _HideIter(d, extra=d["front"]),
}


@pytest.mark.parametrize("make", MAPPING_REFUSED.values(), ids=MAPPING_REFUSED.keys())
@pytest.mark.parametrize("field", ["images", "depth", "intrinsics", "camera_to_base"])
def test_a_mapping_that_is_not_exactly_a_dict_is_bad_observation(field, make):
    obs = make_code_observation()
    mapping = make(getattr(obs, field))
    setattr(obs, field, mapping)
    err = _violation(obs)
    assert err.verdict is V.BAD_OBSERVATION
    assert field in str(err)
    assert "must be a dict" in str(err)
    assert type(mapping).__name__ in str(err)


def test_a_plain_dict_is_still_accepted_for_every_mapping():
    obs = make_code_observation()
    for field in ("images", "depth", "intrinsics", "camera_to_base"):
        assert type(getattr(obs, field)) is dict
    assert validate_observation(obs) is None


@pytest.mark.parametrize("camera", CAMERA_KEYS)
@pytest.mark.parametrize("kind", ["masked", "subclass"])
def test_an_image_that_is_not_exactly_an_ndarray_is_bad_observation(kind, camera):
    obs = make_code_observation()
    image = np.zeros((360, 640, 3), np.uint8)
    obs.images[camera] = np.ma.masked_array(image) if kind == "masked" else image.view(_SubArray)
    err = _violation(obs)
    assert err.verdict is V.BAD_OBSERVATION
    assert "image" in str(err)
    assert repr(camera) in str(err)


# --- the observation is exactly a CodeObservation -----------------------------------------------


class _SubObservation(CodeObservation):
    pass


class _Flip(CodeObservation):
    """Answers `state` with the real array for the validator's reads and a list afterwards."""

    def __getattribute__(self, name):
        if name == "state":
            reads = object.__getattribute__(self, "__dict__").setdefault("_reads", [0])
            reads[0] += 1
            real = object.__getattribute__(self, "__dict__")["state"]
            return real if reads[0] <= 8 else [0.0] * 16
        return object.__getattribute__(self, name)


@pytest.mark.parametrize("cls", [_SubObservation, _Flip], ids=["subclass", "flip"])
def test_a_subclass_of_code_observation_is_refused(cls):
    base = make_code_observation()
    obs = cls(**{f.name: getattr(base, f.name) for f in dataclasses.fields(CodeObservation)})
    err = _violation(obs)
    assert err.verdict is V.BAD_OBSERVATION
    assert str(err) == f"observation must be a CodeObservation, got {cls.__name__}"
