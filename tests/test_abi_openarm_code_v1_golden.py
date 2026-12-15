"""Golden table for openarm-code-v1 validate_observation: input -> verdict and exact message.

Each row starts from a valid observation and applies one or more faults (functions that edit it
in place), then pins the verdict AND the whole message. Rows with two faults pin the ORDER of
the checks. The table is the contract's check order and wording; an implementation in another
project must agree with it row by row. Rows that differ between numpy versions (numpy string
scalars as camera keys) are left out.
"""
from __future__ import annotations

import collections
import types

import numpy as np

from roboeval_policy_sdk import ContractViolation, Observation
from roboeval_policy_sdk.abi.openarm_code_v1 import validate_observation
from roboeval_policy_sdk.observation import CodeObservation
from tests._codev1 import make_code_observation


class _Sub(np.ndarray):
    pass


class _StrKey(str):
    pass


class _DictSub(dict):
    pass


class _ObsSub(CodeObservation):
    pass


def _set(field, value, camera=None):
    """Replace a top-level field, or one camera's value of a per-camera field."""
    def fault(obs):
        if camera is None:
            setattr(obs, field, value() if callable(value) else value)
        else:
            getattr(obs, field)[camera] = value() if callable(value) else value
    return fault


def _map(field, edit):
    def fault(obs):
        edit(getattr(obs, field))
    return fault


def _replace_mapping(field, make):
    def fault(obs):
        setattr(obs, field, make(getattr(obs, field)))
    return fault


def _drop(field, camera):
    return _map(field, lambda m: m.pop(camera))


def _add(field, key):
    return _map(field, lambda m: m.__setitem__(key, m["wrist_left"]))


def _edit(field, edit, camera="front"):
    def fault(obs):
        a = getattr(obs, field)[camera].copy()
        edit(a)
        getattr(obs, field)[camera] = a
    return fault


def _readonly_valid(field):
    """The valid value of one camera, made read-only."""
    def fault(obs):
        getattr(obs, field)["front"].setflags(write=False)
    return fault


def _float(shape, dtype, value):
    def make():
        a = np.zeros(shape, dtype)
        a.flat[3] = value
        return a
    return make


def _object(shape):
    return lambda: np.zeros(shape, object)


def _ragged():
    a = np.empty(2, object)
    a[0], a[1] = [1.0], [2.0, 3.0]
    return a


def _readonly_state(shape, dtype):
    def make():
        a = np.zeros(shape, dtype)
        a.setflags(write=False)
        return a
    return make


def _big(shape, dtype):
    return lambda: np.zeros(shape, np.dtype(dtype).newbyteorder(">"))


def _masked(shape, dtype):
    return lambda: np.ma.masked_array(np.zeros(shape, dtype))


def _structured(shape, code):
    return lambda: np.zeros(shape, [("a", code)])


def _identity(shape):
    return lambda: np.eye(shape[0])


S = (16,)
IMG = (360, 640, 3)
DEP = (360, 640)
K = (3, 3)
T = (4, 4)

# field -> (shape, dtype, name used in messages, faults that apply)
PER_CAMERA = {
    "images": (IMG, np.uint8, "image"),
    "depth": (DEP, np.float32, "depth"),
    "intrinsics": (K, np.float64, "intrinsics"),
    "camera_to_base": (T, np.float64, "camera_to_base"),
}

ROWS: dict[str, list] = {}


def row(name, *faults):
    assert name not in ROWS, name
    ROWS[name] = list(faults)


# --- the observation itself -----------------------------------------------------------------------
row("valid")
# The observation object itself is swapped for these three (see SWAPPED).
row("obs/v1-Observation")
row("obs/subclass")
row("obs/namespace")

# --- state ---------------------------------------------------------------------------------------
for label, value in {
    "list": lambda: [0.0] * 16,
    "tuple": lambda: (0.0,) * 16,
    "masked": _masked(S, np.float32),
    "subclass": lambda: np.zeros(S, np.float32).view(_Sub),
    "memoryview": lambda: memoryview(np.zeros(S, np.float32)),
    "none": lambda: None,
    "np-scalar": lambda: np.float32(0.0),
}.items():
    row(f"state/{label}", _set("state", value))
row("state/0d", _set("state", lambda: np.zeros((), np.float32)))
row("state/object-16", _set("state", _object(S)))
row("state/object-ragged-2", _set("state", _ragged))
row("state/structured", _set("state", _structured(S, "<f4")))
row("state/big-endian", _set("state", _big(S, np.float32)))
row("state/float64", _set("state", lambda: np.zeros(S)))
row("state/short", _set("state", lambda: np.zeros(15, np.float32)))
row("state/nan", _set("state", _float(S, np.float32, np.nan)))
row("state/inf", _set("state", _float(S, np.float32, np.inf)))
row("state/-inf", _set("state", _float(S, np.float32, -np.inf)))
row("state/read-only", _set("state", _readonly_state(S, np.float32)))
row("state/non-contiguous", _set("state", lambda: np.zeros(32, np.float32)[::2]))

# --- language ------------------------------------------------------------------------------------
row("language/empty", _set("language", ""))
row("language/none", _set("language", None))
row("language/bytes", _set("language", b"pick"))
row("language/str-subclass", _set("language", _StrKey("pick")))

# --- the per-camera values -----------------------------------------------------------------------
for field, (shape, dtype, _) in PER_CAMERA.items():
    other = {np.uint8: np.float64, np.float32: np.float64, np.float64: np.float32}[dtype]
    row(f"{field}/list", _set(field, [[1.0]], "front"))
    row(f"{field}/masked", _set(field, _masked(shape, dtype), "front"))
    row(f"{field}/subclass", _set(field, lambda s=shape, d=dtype: np.zeros(s, d).view(_Sub), "front"))
    row(f"{field}/none", _set(field, None, "front"))
    row(f"{field}/np-scalar", _set(field, lambda d=dtype: d(0), "front"))
    row(f"{field}/0d", _set(field, lambda d=dtype: np.zeros((), d), "front"))
    row(f"{field}/object", _set(field, _object(shape), "front"))
    row(f"{field}/object-ragged-2", _set(field, _ragged, "front"))
    row(f"{field}/structured", _set(field, _structured(shape, np.dtype(dtype).str), "front"))
    row(f"{field}/big-endian", _set(field, _big(shape, dtype), "front"))
    row(f"{field}/other-dtype", _set(field, lambda s=shape, o=other: np.zeros(s, o), "front"))
    row(f"{field}/read-only", _readonly_valid(field))
    row(f"{field}/wrist_right-list", _set(field, [[1.0]], "wrist_right"))
    if field != "images":
        row(f"{field}/nan", _set(field, _float(shape, dtype, np.nan), "front"))
        row(f"{field}/inf", _set(field, _float(shape, dtype, np.inf), "front"))
        row(f"{field}/-inf", _set(field, _float(shape, dtype, -np.inf), "front"))
row("images/wrong-shape", _set("images", lambda: np.zeros((10, 10, 3), np.uint8), "front"))
row("depth/wrong-shape", _set("depth", lambda: np.zeros((10, 10), np.float32), "front"))
row("intrinsics/wrong-shape", _set("intrinsics", _identity((4, 4)), "front"))
row("camera_to_base/wrong-shape", _set("camera_to_base", _identity((3, 3)), "front"))
row("depth/negative", _edit("depth", lambda d: d.__setitem__((5, 5), -1e-9)))
row("depth/negative-zero", _edit("depth", lambda d: d.__setitem__((5, 5), -0.0)))

# --- the mappings --------------------------------------------------------------------------------
for field in PER_CAMERA:
    for label, make in {
        "ordered-dict": lambda m: collections.OrderedDict(m),
        "defaultdict": lambda m: collections.defaultdict(None, m),
        "mappingproxy": lambda m: types.MappingProxyType(dict(m)),
        "dict-subclass": lambda m: _DictSub(m),
        "list": lambda m: list(m),
        "none": lambda m: None,
    }.items():
        row(f"{field}{{}}/{label}", _replace_mapping(field, make))
    row(f"{field}{{}}/missing-front", _drop(field, "front"))
    row(f"{field}{{}}/missing-wrist_right", _drop(field, "wrist_right"))
    row(f"{field}{{}}/extra-str", _add(field, "extra"))
    row(f"{field}{{}}/extra-int", _add(field, 1))
    row(f"{field}{{}}/extra-mixed", _add(field, "zz"), _add(field, 1))
    row(f"{field}{{}}/extra-two-str", _add(field, "zz"), _add(field, "aa"))
    row(f"{field}{{}}/missing-and-extra", _drop(field, "front"), _add(field, "extra"))
    row(f"{field}{{}}/str-subclass-key", _map(
        field, lambda m: m.__setitem__(_StrKey("front"), m["front"])))
    row(f"{field}{{}}/bytes-key", _map(field, lambda m: m.__setitem__(b"front", m.pop("front"))))
    row(f"{field}{{}}/reversed-key-order", _replace_mapping(
        field, lambda m: dict(reversed(list(m.items())))))

# --- the camera calibration ----------------------------------------------------------------------
row("intrinsics/cx-at-width", _edit("intrinsics", lambda k: k.__setitem__((0, 2), 640.0)))
row("intrinsics/cx-beyond-width", _edit("intrinsics", lambda k: k.__setitem__((0, 2), 640.0001)))
row("intrinsics/cy-negative", _edit("intrinsics", lambda k: k.__setitem__((1, 2), -1.0)))
row("intrinsics/fx-zero", _edit("intrinsics", lambda k: k.__setitem__((0, 0), 0.0)))
row("intrinsics/fy-negative", _edit("intrinsics", lambda k: k.__setitem__((1, 1), -1.0)))
row("intrinsics/skew", _edit("intrinsics", lambda k: k.__setitem__((0, 1), 1e-12)))
row("intrinsics/k10", _edit("intrinsics", lambda k: k.__setitem__((1, 0), 1e-12)))
row("intrinsics/k22", _edit("intrinsics", lambda k: k.__setitem__((2, 2), 2.0)))
row("camera_to_base/reflection", _edit(
    "camera_to_base", lambda t: t.__setitem__((slice(0, 3), 2), -t[:3, 2])))
row("camera_to_base/last-row-within-tolerance", _edit(
    "camera_to_base", lambda t: t.__setitem__((3, 0), 5e-10)))
row("camera_to_base/last-row-off", _edit(
    "camera_to_base", lambda t: t.__setitem__((3, 0), 1e-8)))
row("camera_to_base/not-orthonormal", _edit(
    "camera_to_base", lambda t: t.__setitem__((slice(0, 3), slice(0, 3)), 2.0 * t[:3, :3])))
row("camera_to_base/huge-rotation", _edit(
    "camera_to_base", lambda t: t.__setitem__((slice(0, 3), slice(0, 3)), 1e200 * t[:3, :3])))

# --- two faults at once: the ORDER of the checks -------------------------------------------------
_BAD_IMG = _set("images", [[1.0]], "front")
_BAD_STATE = _set("state", [1.0])
_SHORT_STATE = _set("state", lambda: np.zeros(15, np.float32))
_BAD_LANG = _set("language", "")
row("order/obs-type-before-everything", _set("images", None))
row("order/obs-type-before-image-keys", _drop("images", "front"))
row("order/images-two-missing-cameras-first-in-camera-order",
    _drop("images", "wrist_right"), _drop("images", "front"))
row("order/depth-two-missing-cameras-first-in-camera-order",
    _drop("depth", "wrist_right"), _drop("depth", "front"))
row("order/intrinsics-cameras-in-camera-order",
    _set("intrinsics", [[1.0]], "wrist_right"), _set("intrinsics", [[1.0]], "front"))
row("order/camera_to_base-cameras-in-camera-order",
    _set("camera_to_base", [[1.0]], "wrist_right"), _set("camera_to_base", [[1.0]], "front"))
row("order/images-mapping-before-missing-key", _replace_mapping("images", lambda m: None),
    _drop("depth", "front"))
row("order/missing-before-extra", _drop("images", "wrist_right"), _add("images", "extra"))
row("order/images-keys-before-image-arrays", _drop("images", "wrist_right"),
    _set("images", [[1.0]], "front"))
row("order/extra-key-before-image-arrays", _add("images", "extra"), _BAD_IMG)
row("order/image-cameras-in-camera-order", _set("images", [[1.0]], "wrist_left"),
    _set("images", np.zeros((1,), np.uint8), "front"))
row("order/image-type-before-state", _BAD_IMG, _BAD_STATE)
row("order/image-shape-before-state", _set("images", np.zeros((1,), np.uint8), "front"), _BAD_STATE)
row("order/image-dtype-before-state", _set("images", lambda: np.zeros(IMG, np.float64), "front"),
    _BAD_STATE)
row("order/image-shape-before-dtype", _set("images", lambda: np.zeros((1,), np.float64), "front"))
row("order/state-before-language", _BAD_STATE, _BAD_LANG)
row("order/state-shape-before-dtype", _set("state", lambda: np.zeros(15, np.float64)))
row("order/state-dtype-before-finite", _set("state", _float(S, np.float64, np.nan)))
row("order/state-finite-before-language", _set("state", _float(S, np.float32, np.nan)), _BAD_LANG)
row("order/state-shape-before-language", _SHORT_STATE, _BAD_LANG)
row("order/language-before-depth", _BAD_LANG, _replace_mapping("depth", lambda m: None))
row("order/depth-before-intrinsics", _replace_mapping("depth", lambda m: None),
    _replace_mapping("intrinsics", lambda m: None))
row("order/intrinsics-before-camera_to_base", _replace_mapping("intrinsics", lambda m: None),
    _replace_mapping("camera_to_base", lambda m: None))
row("order/depth-keys-before-arrays", _drop("depth", "wrist_right"),
    _set("depth", [[1.0]], "front"))
row("order/depth-cameras-in-camera-order", _set("depth", [[1.0]], "wrist_left"),
    _set("depth", lambda: np.zeros((1,), np.float32), "front"))
row("order/depth-shape-before-dtype", _set("depth", lambda: np.zeros((1,), np.float64), "front"))
row("order/depth-dtype-before-finite", _set("depth", _float(DEP, np.float64, np.nan), "front"))
row("order/depth-finite-before-negative", _edit("depth", lambda d: (
    d.__setitem__((5, 5), -1.0), d.__setitem__((6, 6), np.nan))))
row("order/intrinsics-finite-before-focal", _edit("intrinsics", lambda k: (
    k.__setitem__((0, 0), -1.0), k.__setitem__((0, 2), np.nan))))
row("order/intrinsics-focal-before-bottom-row", _edit("intrinsics", lambda k: (
    k.__setitem__((0, 0), 0.0), k.__setitem__((2, 2), 2.0))))
row("order/intrinsics-bottom-row-before-skew", _edit("intrinsics", lambda k: (
    k.__setitem__((2, 2), 2.0), k.__setitem__((0, 1), 1.0))))
row("order/intrinsics-skew-before-principal-point", _edit("intrinsics", lambda k: (
    k.__setitem__((0, 1), 1.0), k.__setitem__((0, 2), 900.0))))
row("order/transform-finite-before-last-row", _edit("camera_to_base", lambda t: (
    t.__setitem__((3, 0), 1.0), t.__setitem__((0, 3), np.nan))))
row("order/transform-last-row-before-rotation", _edit("camera_to_base", lambda t: (
    t.__setitem__((3, 0), 1.0), t.__setitem__((slice(0, 3), slice(0, 3)), 2.0 * t[:3, :3]))))
row("order/transform-orthonormal-before-determinant", _edit("camera_to_base", lambda t: (
    t.__setitem__((slice(0, 3), slice(0, 3)), -2.0 * t[:3, :3]))))

# Rows whose observation object is not the CodeObservation the helper built.
SWAPPED = {
    "obs/v1-Observation": lambda b: Observation(b.images, b.state, b.language),
    "obs/subclass": lambda b: _ObsSub(b.images, b.state, b.language, b.depth, b.intrinsics,
                                      b.camera_to_base),
    "obs/namespace": lambda b: types.SimpleNamespace(images=b.images, state=b.state,
                                                     language=b.language),
    "order/obs-type-before-everything": lambda b: types.SimpleNamespace(
        images=None, state=[1.0], language=""),
    "order/obs-type-before-image-keys": lambda b: Observation(b.images, b.state, b.language),
}


def build(name):
    obs = make_code_observation()
    for fault in ROWS[name]:
        fault(obs)
    return SWAPPED[name](obs) if name in SWAPPED else obs


def outcome(name):
    try:
        validate_observation(build(name))
    except ContractViolation as err:
        return (err.verdict.value, str(err))
    return ("ok", None)


# Observed by running the validator, then reviewed row by row against the contract page.
EXPECTED: dict[str, tuple[str, str | None]] = {
    'valid': ('ok', None),
    'obs/v1-Observation': ('bad_observation', 'observation must be a CodeObservation, got Observation'),
    'obs/subclass': ('bad_observation', 'observation must be a CodeObservation, got _ObsSub'),
    'obs/namespace': ('bad_observation', 'observation must be a CodeObservation, got SimpleNamespace'),
    'state/list': ('bad_observation', 'state must be exactly an np.ndarray, got list'),
    'state/tuple': ('bad_observation', 'state must be exactly an np.ndarray, got tuple'),
    'state/masked': ('bad_observation', 'state must be exactly an np.ndarray, got MaskedArray'),
    'state/subclass': ('bad_observation', 'state must be exactly an np.ndarray, got _Sub'),
    'state/memoryview': ('bad_observation', 'state must be exactly an np.ndarray, got memoryview'),
    'state/none': ('bad_observation', 'state must be exactly an np.ndarray, got NoneType'),
    'state/np-scalar': ('bad_observation', 'state must be exactly an np.ndarray, got float32'),
    'state/0d': ('wrong_shape', 'state must have shape (16,), got ()'),
    'state/object-16': ('wrong_dtype', 'state must be float32, got object'),
    'state/object-ragged-2': ('wrong_shape', 'state must have shape (16,), got (2,)'),
    'state/structured': ('wrong_dtype', "state must be float32, got [('a', '<f4')]"),
    'state/big-endian': ('wrong_dtype', 'state must be float32, got >f4'),
    'state/float64': ('wrong_dtype', 'state must be float32, got float64'),
    'state/short': ('wrong_shape', 'state must have shape (16,), got (15,)'),
    'state/nan': ('non_finite', 'state contains NaN or infinite values'),
    'state/inf': ('non_finite', 'state contains NaN or infinite values'),
    'state/-inf': ('non_finite', 'state contains NaN or infinite values'),
    'state/read-only': ('ok', None),
    'state/non-contiguous': ('ok', None),
    'language/empty': ('bad_observation', 'language must be a non-empty string'),
    'language/none': ('bad_observation', 'language must be a non-empty string'),
    'language/bytes': ('bad_observation', 'language must be a non-empty string'),
    'language/str-subclass': ('ok', None),
    'images/list': ('bad_observation', "image 'front' must be exactly an np.ndarray, got list"),
    'images/masked': ('bad_observation', "image 'front' must be exactly an np.ndarray, got MaskedArray"),
    'images/subclass': ('bad_observation', "image 'front' must be exactly an np.ndarray, got _Sub"),
    'images/none': ('bad_observation', "image 'front' must be exactly an np.ndarray, got NoneType"),
    'images/np-scalar': ('bad_observation', "image 'front' must be exactly an np.ndarray, got uint8"),
    'images/0d': ('wrong_shape', "image 'front' must be (360, 640, 3), got ()"),
    'images/object': ('wrong_dtype', "image 'front' must be uint8, got object"),
    'images/object-ragged-2': ('wrong_shape', "image 'front' must be (360, 640, 3), got (2,)"),
    'images/structured': ('wrong_dtype', "image 'front' must be uint8, got [('a', 'u1')]"),
    'images/big-endian': ('ok', None),
    'images/other-dtype': ('wrong_dtype', "image 'front' must be uint8, got float64"),
    'images/read-only': ('ok', None),
    'images/wrist_right-list': ('bad_observation', "image 'wrist_right' must be exactly an np.ndarray, got list"),
    'depth/list': ('bad_observation', "depth 'front' must be exactly an np.ndarray, got list"),
    'depth/masked': ('bad_observation', "depth 'front' must be exactly an np.ndarray, got MaskedArray"),
    'depth/subclass': ('bad_observation', "depth 'front' must be exactly an np.ndarray, got _Sub"),
    'depth/none': ('bad_observation', "depth 'front' must be exactly an np.ndarray, got NoneType"),
    'depth/np-scalar': ('bad_observation', "depth 'front' must be exactly an np.ndarray, got float32"),
    'depth/0d': ('wrong_shape', "depth 'front' must be (360, 640), got ()"),
    'depth/object': ('wrong_dtype', "depth 'front' must be float32, got object"),
    'depth/object-ragged-2': ('wrong_shape', "depth 'front' must be (360, 640), got (2,)"),
    'depth/structured': ('wrong_dtype', "depth 'front' must be float32, got [('a', '<f4')]"),
    'depth/big-endian': ('wrong_dtype', "depth 'front' must be float32, got >f4"),
    'depth/other-dtype': ('wrong_dtype', "depth 'front' must be float32, got float64"),
    'depth/read-only': ('ok', None),
    'depth/wrist_right-list': ('bad_observation', "depth 'wrist_right' must be exactly an np.ndarray, got list"),
    'depth/nan': ('non_finite', "depth 'front' contains NaN or infinite values"),
    'depth/inf': ('non_finite', "depth 'front' contains NaN or infinite values"),
    'depth/-inf': ('non_finite', "depth 'front' contains NaN or infinite values"),
    'intrinsics/list': ('bad_observation', "intrinsics 'front' must be exactly an np.ndarray, got list"),
    'intrinsics/masked': ('bad_observation', "intrinsics 'front' must be exactly an np.ndarray, got MaskedArray"),
    'intrinsics/subclass': ('bad_observation', "intrinsics 'front' must be exactly an np.ndarray, got _Sub"),
    'intrinsics/none': ('bad_observation', "intrinsics 'front' must be exactly an np.ndarray, got NoneType"),
    'intrinsics/np-scalar': ('bad_observation', "intrinsics 'front' must be exactly an np.ndarray, got float64"),
    'intrinsics/0d': ('wrong_shape', "intrinsics 'front' must be (3, 3), got ()"),
    'intrinsics/object': ('wrong_dtype', "intrinsics 'front' must be float64, got object"),
    'intrinsics/object-ragged-2': ('wrong_shape', "intrinsics 'front' must be (3, 3), got (2,)"),
    'intrinsics/structured': ('wrong_dtype', "intrinsics 'front' must be float64, got [('a', '<f8')]"),
    'intrinsics/big-endian': ('wrong_dtype', "intrinsics 'front' must be float64, got >f8"),
    'intrinsics/other-dtype': ('wrong_dtype', "intrinsics 'front' must be float64, got float32"),
    'intrinsics/read-only': ('ok', None),
    'intrinsics/wrist_right-list': ('bad_observation', "intrinsics 'wrist_right' must be exactly an np.ndarray, got list"),
    'intrinsics/nan': ('non_finite', "intrinsics 'front' contains NaN or infinite values"),
    'intrinsics/inf': ('non_finite', "intrinsics 'front' contains NaN or infinite values"),
    'intrinsics/-inf': ('non_finite', "intrinsics 'front' contains NaN or infinite values"),
    'camera_to_base/list': ('bad_observation', "camera_to_base 'front' must be exactly an np.ndarray, got list"),
    'camera_to_base/masked': ('bad_observation', "camera_to_base 'front' must be exactly an np.ndarray, got MaskedArray"),
    'camera_to_base/subclass': ('bad_observation', "camera_to_base 'front' must be exactly an np.ndarray, got _Sub"),
    'camera_to_base/none': ('bad_observation', "camera_to_base 'front' must be exactly an np.ndarray, got NoneType"),
    'camera_to_base/np-scalar': ('bad_observation', "camera_to_base 'front' must be exactly an np.ndarray, got float64"),
    'camera_to_base/0d': ('wrong_shape', "camera_to_base 'front' must be (4, 4), got ()"),
    'camera_to_base/object': ('wrong_dtype', "camera_to_base 'front' must be float64, got object"),
    'camera_to_base/object-ragged-2': ('wrong_shape', "camera_to_base 'front' must be (4, 4), got (2,)"),
    'camera_to_base/structured': ('wrong_dtype', "camera_to_base 'front' must be float64, got [('a', '<f8')]"),
    'camera_to_base/big-endian': ('wrong_dtype', "camera_to_base 'front' must be float64, got >f8"),
    'camera_to_base/other-dtype': ('wrong_dtype', "camera_to_base 'front' must be float64, got float32"),
    'camera_to_base/read-only': ('ok', None),
    'camera_to_base/wrist_right-list': ('bad_observation', "camera_to_base 'wrist_right' must be exactly an np.ndarray, got list"),
    'camera_to_base/nan': ('non_finite', "camera_to_base 'front' contains NaN or infinite values"),
    'camera_to_base/inf': ('non_finite', "camera_to_base 'front' contains NaN or infinite values"),
    'camera_to_base/-inf': ('non_finite', "camera_to_base 'front' contains NaN or infinite values"),
    'images/wrong-shape': ('wrong_shape', "image 'front' must be (360, 640, 3), got (10, 10, 3)"),
    'depth/wrong-shape': ('wrong_shape', "depth 'front' must be (360, 640), got (10, 10)"),
    'intrinsics/wrong-shape': ('wrong_shape', "intrinsics 'front' must be (3, 3), got (4, 4)"),
    'camera_to_base/wrong-shape': ('wrong_shape', "camera_to_base 'front' must be (4, 4), got (3, 3)"),
    'depth/negative': ('bad_observation', "depth 'front' has negative values; invalid pixels must be 0.0"),
    'depth/negative-zero': ('ok', None),
    'images{}/ordered-dict': ('bad_observation', 'images must be a dict keyed by camera name, got OrderedDict'),
    'images{}/defaultdict': ('bad_observation', 'images must be a dict keyed by camera name, got defaultdict'),
    'images{}/mappingproxy': ('bad_observation', 'images must be a dict keyed by camera name, got mappingproxy'),
    'images{}/dict-subclass': ('bad_observation', 'images must be a dict keyed by camera name, got _DictSub'),
    'images{}/list': ('bad_observation', 'images must be a dict keyed by camera name, got list'),
    'images{}/none': ('bad_observation', 'images must be a dict keyed by camera name, got NoneType'),
    'images{}/missing-front': ('missing_camera', "missing images for camera 'front'"),
    'images{}/missing-wrist_right': ('missing_camera', "missing images for camera 'wrist_right'"),
    'images{}/extra-str': ('bad_observation', "unexpected camera keys in images: 'extra'"),
    'images{}/extra-int': ('bad_observation', 'unexpected camera keys in images: 1'),
    'images{}/extra-mixed': ('bad_observation', "unexpected camera keys in images: 'zz', 1"),
    'images{}/extra-two-str': ('bad_observation', "unexpected camera keys in images: 'aa', 'zz'"),
    'images{}/missing-and-extra': ('missing_camera', "missing images for camera 'front'"),
    'images{}/str-subclass-key': ('ok', None),
    'images{}/bytes-key': ('missing_camera', "missing images for camera 'front'"),
    'images{}/reversed-key-order': ('ok', None),
    'depth{}/ordered-dict': ('bad_observation', 'depth must be a dict keyed by camera name, got OrderedDict'),
    'depth{}/defaultdict': ('bad_observation', 'depth must be a dict keyed by camera name, got defaultdict'),
    'depth{}/mappingproxy': ('bad_observation', 'depth must be a dict keyed by camera name, got mappingproxy'),
    'depth{}/dict-subclass': ('bad_observation', 'depth must be a dict keyed by camera name, got _DictSub'),
    'depth{}/list': ('bad_observation', 'depth must be a dict keyed by camera name, got list'),
    'depth{}/none': ('bad_observation', 'depth must be a dict keyed by camera name, got NoneType'),
    'depth{}/missing-front': ('missing_camera', "missing depth for camera 'front'"),
    'depth{}/missing-wrist_right': ('missing_camera', "missing depth for camera 'wrist_right'"),
    'depth{}/extra-str': ('bad_observation', "unexpected camera keys in depth: 'extra'"),
    'depth{}/extra-int': ('bad_observation', 'unexpected camera keys in depth: 1'),
    'depth{}/extra-mixed': ('bad_observation', "unexpected camera keys in depth: 'zz', 1"),
    'depth{}/extra-two-str': ('bad_observation', "unexpected camera keys in depth: 'aa', 'zz'"),
    'depth{}/missing-and-extra': ('missing_camera', "missing depth for camera 'front'"),
    'depth{}/str-subclass-key': ('ok', None),
    'depth{}/bytes-key': ('missing_camera', "missing depth for camera 'front'"),
    'depth{}/reversed-key-order': ('ok', None),
    'intrinsics{}/ordered-dict': ('bad_observation', 'intrinsics must be a dict keyed by camera name, got OrderedDict'),
    'intrinsics{}/defaultdict': ('bad_observation', 'intrinsics must be a dict keyed by camera name, got defaultdict'),
    'intrinsics{}/mappingproxy': ('bad_observation', 'intrinsics must be a dict keyed by camera name, got mappingproxy'),
    'intrinsics{}/dict-subclass': ('bad_observation', 'intrinsics must be a dict keyed by camera name, got _DictSub'),
    'intrinsics{}/list': ('bad_observation', 'intrinsics must be a dict keyed by camera name, got list'),
    'intrinsics{}/none': ('bad_observation', 'intrinsics must be a dict keyed by camera name, got NoneType'),
    'intrinsics{}/missing-front': ('missing_camera', "missing intrinsics for camera 'front'"),
    'intrinsics{}/missing-wrist_right': ('missing_camera', "missing intrinsics for camera 'wrist_right'"),
    'intrinsics{}/extra-str': ('bad_observation', "unexpected camera keys in intrinsics: 'extra'"),
    'intrinsics{}/extra-int': ('bad_observation', 'unexpected camera keys in intrinsics: 1'),
    'intrinsics{}/extra-mixed': ('bad_observation', "unexpected camera keys in intrinsics: 'zz', 1"),
    'intrinsics{}/extra-two-str': ('bad_observation', "unexpected camera keys in intrinsics: 'aa', 'zz'"),
    'intrinsics{}/missing-and-extra': ('missing_camera', "missing intrinsics for camera 'front'"),
    'intrinsics{}/str-subclass-key': ('ok', None),
    'intrinsics{}/bytes-key': ('missing_camera', "missing intrinsics for camera 'front'"),
    'intrinsics{}/reversed-key-order': ('ok', None),
    'camera_to_base{}/ordered-dict': ('bad_observation', 'camera_to_base must be a dict keyed by camera name, got OrderedDict'),
    'camera_to_base{}/defaultdict': ('bad_observation', 'camera_to_base must be a dict keyed by camera name, got defaultdict'),
    'camera_to_base{}/mappingproxy': ('bad_observation', 'camera_to_base must be a dict keyed by camera name, got mappingproxy'),
    'camera_to_base{}/dict-subclass': ('bad_observation', 'camera_to_base must be a dict keyed by camera name, got _DictSub'),
    'camera_to_base{}/list': ('bad_observation', 'camera_to_base must be a dict keyed by camera name, got list'),
    'camera_to_base{}/none': ('bad_observation', 'camera_to_base must be a dict keyed by camera name, got NoneType'),
    'camera_to_base{}/missing-front': ('missing_camera', "missing camera_to_base for camera 'front'"),
    'camera_to_base{}/missing-wrist_right': ('missing_camera', "missing camera_to_base for camera 'wrist_right'"),
    'camera_to_base{}/extra-str': ('bad_observation', "unexpected camera keys in camera_to_base: 'extra'"),
    'camera_to_base{}/extra-int': ('bad_observation', 'unexpected camera keys in camera_to_base: 1'),
    'camera_to_base{}/extra-mixed': ('bad_observation', "unexpected camera keys in camera_to_base: 'zz', 1"),
    'camera_to_base{}/extra-two-str': ('bad_observation', "unexpected camera keys in camera_to_base: 'aa', 'zz'"),
    'camera_to_base{}/missing-and-extra': ('missing_camera', "missing camera_to_base for camera 'front'"),
    'camera_to_base{}/str-subclass-key': ('ok', None),
    'camera_to_base{}/bytes-key': ('missing_camera', "missing camera_to_base for camera 'front'"),
    'camera_to_base{}/reversed-key-order': ('ok', None),
    'intrinsics/cx-at-width': ('ok', None),
    'intrinsics/cx-beyond-width': ('bad_observation', "intrinsics 'front': principal point (640.0001, 180.0) must lie inside the 640x360 image"),
    'intrinsics/cy-negative': ('bad_observation', "intrinsics 'front': principal point (320.0, -1.0) must lie inside the 640x360 image"),
    'intrinsics/fx-zero': ('bad_observation', "intrinsics 'front': focal lengths must be positive, got fx=0.0, fy=457.0"),
    'intrinsics/fy-negative': ('bad_observation', "intrinsics 'front': focal lengths must be positive, got fx=457.0, fy=-1.0"),
    'intrinsics/skew': ('bad_observation', "intrinsics 'front': skew K[0,1] must be 0, got 1e-12"),
    'intrinsics/k10': ('bad_observation', "intrinsics 'front': bottom row and K[1,0] must be [0, 0, 1] and 0 (pinhole matrix)"),
    'intrinsics/k22': ('bad_observation', "intrinsics 'front': bottom row and K[1,0] must be [0, 0, 1] and 0 (pinhole matrix)"),
    'camera_to_base/reflection': ('bad_observation', "camera_to_base 'front': rotation block must have determinant +1, got -1"),
    'camera_to_base/last-row-within-tolerance': ('ok', None),
    'camera_to_base/last-row-off': ('bad_observation', "camera_to_base 'front': last row must be [0, 0, 0, 1] (tolerance 1e-9), got [1e-08, 0.0, 0.0, 1.0]"),
    'camera_to_base/not-orthonormal': ('bad_observation', "camera_to_base 'front': rotation block is not orthonormal (max |R^T R - I| = 3)"),
    'camera_to_base/huge-rotation': ('bad_observation', "camera_to_base 'front': rotation block is not orthonormal (max |R^T R - I| = inf)"),
    'order/obs-type-before-everything': ('bad_observation', 'observation must be a CodeObservation, got SimpleNamespace'),
    'order/obs-type-before-image-keys': ('bad_observation', 'observation must be a CodeObservation, got Observation'),
    'order/images-two-missing-cameras-first-in-camera-order': ('missing_camera', "missing images for camera 'front'"),
    'order/depth-two-missing-cameras-first-in-camera-order': ('missing_camera', "missing depth for camera 'front'"),
    'order/intrinsics-cameras-in-camera-order': ('bad_observation', "intrinsics 'front' must be exactly an np.ndarray, got list"),
    'order/camera_to_base-cameras-in-camera-order': ('bad_observation', "camera_to_base 'front' must be exactly an np.ndarray, got list"),
    'order/images-mapping-before-missing-key': ('bad_observation', 'images must be a dict keyed by camera name, got NoneType'),
    'order/missing-before-extra': ('missing_camera', "missing images for camera 'wrist_right'"),
    'order/images-keys-before-image-arrays': ('missing_camera', "missing images for camera 'wrist_right'"),
    'order/extra-key-before-image-arrays': ('bad_observation', "unexpected camera keys in images: 'extra'"),
    'order/image-cameras-in-camera-order': ('wrong_shape', "image 'front' must be (360, 640, 3), got (1,)"),
    'order/image-type-before-state': ('bad_observation', "image 'front' must be exactly an np.ndarray, got list"),
    'order/image-shape-before-state': ('wrong_shape', "image 'front' must be (360, 640, 3), got (1,)"),
    'order/image-dtype-before-state': ('wrong_dtype', "image 'front' must be uint8, got float64"),
    'order/image-shape-before-dtype': ('wrong_shape', "image 'front' must be (360, 640, 3), got (1,)"),
    'order/state-before-language': ('bad_observation', 'state must be exactly an np.ndarray, got list'),
    'order/state-shape-before-dtype': ('wrong_shape', 'state must have shape (16,), got (15,)'),
    'order/state-dtype-before-finite': ('wrong_dtype', 'state must be float32, got float64'),
    'order/state-finite-before-language': ('non_finite', 'state contains NaN or infinite values'),
    'order/state-shape-before-language': ('wrong_shape', 'state must have shape (16,), got (15,)'),
    'order/language-before-depth': ('bad_observation', 'language must be a non-empty string'),
    'order/depth-before-intrinsics': ('bad_observation', 'depth must be a dict keyed by camera name, got NoneType'),
    'order/intrinsics-before-camera_to_base': ('bad_observation', 'intrinsics must be a dict keyed by camera name, got NoneType'),
    'order/depth-keys-before-arrays': ('missing_camera', "missing depth for camera 'wrist_right'"),
    'order/depth-cameras-in-camera-order': ('wrong_shape', "depth 'front' must be (360, 640), got (1,)"),
    'order/depth-shape-before-dtype': ('wrong_shape', "depth 'front' must be (360, 640), got (1,)"),
    'order/depth-dtype-before-finite': ('wrong_dtype', "depth 'front' must be float32, got float64"),
    'order/depth-finite-before-negative': ('non_finite', "depth 'front' contains NaN or infinite values"),
    'order/intrinsics-finite-before-focal': ('non_finite', "intrinsics 'front' contains NaN or infinite values"),
    'order/intrinsics-focal-before-bottom-row': ('bad_observation', "intrinsics 'front': focal lengths must be positive, got fx=0.0, fy=457.0"),
    'order/intrinsics-bottom-row-before-skew': ('bad_observation', "intrinsics 'front': bottom row and K[1,0] must be [0, 0, 1] and 0 (pinhole matrix)"),
    'order/intrinsics-skew-before-principal-point': ('bad_observation', "intrinsics 'front': skew K[0,1] must be 0, got 1.0"),
    'order/transform-finite-before-last-row': ('non_finite', "camera_to_base 'front' contains NaN or infinite values"),
    'order/transform-last-row-before-rotation': ('bad_observation', "camera_to_base 'front': last row must be [0, 0, 0, 1] (tolerance 1e-9), got [1.0, 0.0, 0.0, 1.0]"),
    'order/transform-orthonormal-before-determinant': ('bad_observation', "camera_to_base 'front': rotation block is not orthonormal (max |R^T R - I| = 3)"),
}


def test_golden_table_of_verdicts_and_messages():
    assert set(EXPECTED) == set(ROWS)
    got = {n: outcome(n) for n in ROWS}
    wrong = [f"{n}: got {got[n]}, expected {EXPECTED[n]}" for n in ROWS if got[n] != EXPECTED[n]]
    assert not wrong, "\n".join(wrong)
