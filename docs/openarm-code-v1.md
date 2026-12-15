# openarm-code-v1

`openarm-code-v1` is the observation and action contract for code policies. It is
`openarm-v1` plus, for every camera, a depth image, the camera intrinsics and the
camera-to-robot-base transform. Actions are unchanged: `float32[16]` absolute joint
targets at 60 Hz.

The code is `roboeval_policy_sdk.abi.openarm_code_v1`, with the observation container
`roboeval_policy_sdk.observation.CodeObservation` (also exported from the package root).
The module uses only the standard library, numpy and this SDK. It adds no verdict: the
`Verdict` enum keeps its eleven members and every check below maps onto one of them.

## Choosing the API

`policy_api` in `submission.yaml` selects the API: `openarm-v1` or `openarm-code-v1`.
`roboeval-sdk validate` and `package` accept both. `roboeval-sdk test` uses the synthetic
fixture of the bundle's API and refuses a `--fixture` recorded for the other API with exit
code 2. In this version `roboeval-sdk test` cannot run an `openarm-code-v1` bundle: there is
no synthetic `openarm-code-v1` fixture, and the `.npz` fixture format does not yet carry depth
or calibration, so `--fixture` does not help either (issue #4 adds both). To test a code
policy today, call `run_contract_test` from Python with a `Fixture` whose steps are
`CodeObservation`s. `run_contract_test` validates with the Policy API named by the fixture,
so every step of an `openarm-code-v1` fixture must be a `CodeObservation`.

## `ContractSpec`

The shape of a contract (camera keys, image and depth shapes, joint names, state layout,
control rate, base frame) is data: a frozen, keyword-only `ContractSpec`. `OPENARM_CODE_V1`
is this contract's spec, built from the module constants, and `validate_action` and
`validate_observation` take it as the keyword `spec=` (default `OPENARM_CODE_V1`). The module
constants stay the authoritative definition of `openarm-code-v1`.

`ContractSpec` checks its values when it is built and never coerces them: `camera_keys` and
`joint_names` must be tuples of non-empty `str` (only `""` is empty; a name of spaces is
accepted), `image_shape` and `depth_shape` tuples of positive `int`, `state_layout` a tuple of
`(str, positive int)` pairs, and `control_rate_hz` a positive `int` (a `bool` is not an `int`,
nor is a numpy integer). `image_shape` has three entries and ends in 3, `depth_shape` has two
and equals the image's height and width (depth is pixel-aligned with the image). The
`state_layout` segment names are non-empty and distinct, and `policy_api` and `base_frame` are
each exactly a non-empty `str` (a `str` subclass, `bytes`, `None` or `""` is refused). A wrong value raises `ValueError` naming the field.

## Differences from openarm-v1

The shared fields and `validate_action` follow the `openarm-v1` checks, with these
differences, all for `openarm-code-v1` only (the `openarm-v1` validators are unchanged):

1. `validate_action` checks joint limits when `joint_limits` is passed. When it is `None`
   and the spec has the OpenArm joint set, it falls back to the packaged joint-limits file
   (`load_joint_limits()` in `openarm_v1`). That file is absent in this release, so no limit
   check runs unless the caller passes limits. Passed limits must be a finite (16, 2) array
   with lo <= hi, otherwise `validate_action` raises `ValueError` (a harness fault, not a
   verdict). A spec with another joint set gets no fallback.
2. The shared fields are stricter: `state` must be finite (`non_finite`), `state` must be
   exactly an `np.ndarray` and the observation must be exactly a `CodeObservation`, not a
   subclass (`bad_observation`). A list, tuple, masked array, other `ndarray` subclass,
   `__array__` object or `memoryview` is refused, never coerced; a read-only or non-contiguous
   `np.ndarray` is accepted. An object-dtype array is checked like any `ndarray`:
   `wrong_shape` when its shape is not the required one, otherwise `wrong_dtype`.
3. Hardening of the per-camera arrays: `images`, `depth`, `intrinsics` and `camera_to_base`
   values must be exactly `np.ndarray` (subclasses such as `np.ma.MaskedArray` and
   `np.matrix` are `bad_observation`), and extra camera keys of mixed types still give
   `bad_observation`. The message names the type it got, for example
   `depth 'front' must be exactly an np.ndarray, got MaskedArray` (the state message reads
   `state must be exactly an np.ndarray, got list`), and the extra keys are listed once-quoted
   and sorted, for example `unexpected camera keys in depth: 'aa', 'zz'`.
4. `images` and the three new fields must be exactly a `dict`; any other mapping, including
   an `OrderedDict`, a `defaultdict` or any `dict` subclass, gets `bad_observation`. The
   validators never coerce, so a producer must send plain `dict`s and an `np.ndarray` state.

## Observation fields

The first three fields (`images`, `state`, `language`) are the same as `Observation`'s.
Three fields are new: `depth`, `intrinsics` and `camera_to_base`. They are sent on every
observation, because the wrist cameras move with the arms.

Cameras are `front`, `high_opposite`, `wrist_left` and `wrist_right`. Each dict field is
keyed by camera name and holds exactly these four keys.

| Field | Shape | dtype | Units | Frame or convention | Notes |
|---|---|---|---|---|---|
| `images` | (360, 640, 3) per camera | uint8 | pixel values | RGB | Same as openarm-v1. |
| `state` | (16,) | float32 | rad (gripper: joint units) | joint order below | Same as openarm-v1; must be exactly an `np.ndarray`. |
| `language` | n/a | str | n/a | n/a | Task instruction, non-empty. |
| `depth` | (360, 640) per camera | float32 | metres | z-depth | Pixel-aligned with that camera's `images` entry. |
| `intrinsics` | (3, 3) per camera | float64 | pixels | pinhole, no distortion | Matrix K for the 640x360 image. |
| `camera_to_base` | (4, 4) per camera | float64 | metres | OpenCV camera frame to robot base frame | `p_base = T @ p_cam`. |

State and action layout (16 values): left arm joints 1 to 7, left gripper, right arm
joints 1 to 7, right gripper (`STATE_LAYOUT`, `JOINT_NAMES`).

## Action

`float32[16]`, absolute joint targets in the same order as `state`, sent at 60 Hz
(`CONTROL_RATE_HZ`). A float64 array is accepted and cast to float32. Integer arrays are
rejected. Joint limits are checked (tolerance 1e-6) when a limits array of shape (16, 2) is
passed to `validate_action`; with no `joint_limits`, the OpenArm joint set falls back to the
packaged limits file, which is absent in this release, so no limit check runs.

## Depth

- z-depth: the distance along the camera's optical axis, not the length of the ray.
- Metres, `float32`, shape (360, 640).
- A pixel with no valid return is exactly `0.0` (`DEPTH_INVALID`). A producer writes `0.0`
  for no return; an infinite value is `non_finite`, not a way to say "no return".
- Valid: every value finite and >= 0.

## Intrinsics

K is the 3x3 pinhole matrix for the 640x360 image, with no lens distortion:

```
[[fx, 0, cx],
 [ 0, fy, cy],
 [ 0,  0,  1]]
```

Pixel convention: continuous coordinates, the image spans [0, 640] x [0, 360], and the
pixel at array index (row, col) has centre (u, v) = (col + 0.5, row + 0.5). A centred
principal point is therefore cx = 320, cy = 180.

Valid: all values finite; `fx > 0`; `fy > 0`; `K[1,0] = K[2,0] = K[2,1] = 0` and
`K[2,2] = 1` exactly; skew `K[0,1] = 0`; `0 <= cx <= 640`; `0 <= cy <= 360`.

## camera_to_base

- Camera frame: OpenCV convention. +x right, +y down, +z forward along the optical axis.
- Robot base frame (`BASE_FRAME = "arm_origin"`): the OpenArm v2 bimanual model's root
  frame, the parent of both arm base links (x forward, z up).
- `camera_to_base` is given at the time of the observation; if the base frame moves, the
  transforms of fixed cameras change.
- `T` is homogeneous, so `p_base = T @ p_cam`.

Valid: all values finite; last row `[0, 0, 0, 1]` within 1e-9 per element; rotation block R
satisfies `max|R^T R - I| <= 1e-5` and `|det(R) - 1| <= 1e-5`. The producer should compute T
in float64 from normalised quaternions (or re-orthonormalise R) before sending.

## Verdicts

Checks run in this order: shared fields (images, state, language), then `depth`, then
`intrinsics`, then `camera_to_base`. Messages name the field, the camera and the rule.

| Verdict | When it fires |
|---|---|
| `wrong_shape` | An image, state, depth, K or T array, or an action, has the wrong shape (or a ragged action). |
| `wrong_dtype` | Wrong dtype. No coercion, except that an action may be any float dtype. |
| `non_finite` | NaN or infinity in an action, state, depth, K or T. |
| `joint_limit` | An action is outside the supplied joint limits. |
| `missing_camera` | A camera is missing from `images`, `depth`, `intrinsics` or `camera_to_base` (the message names the field and the camera). |
| `bad_observation` | A per-camera field (`images`, `depth`, `intrinsics`, `camera_to_base`) that is not exactly a `dict`, a `state` that is not exactly an `np.ndarray`, an extra camera key in any dict, a value not exactly an `np.ndarray`, an observation that is not exactly a `CodeObservation`, an empty or non-string `language`, a negative depth value, or a broken K rule or T rule above (the message names the field, the camera and the rule). |
| `deadline` | Runtime verdict from the SDK, not raised by the validators. |
| `budget_exceeded` | Runtime verdict from the SDK, not raised by the validators. |
| `load_timeout` | Runtime verdict from the SDK, not raised by the validators. |
| `bad_entrypoint` | Runtime verdict from the SDK, not raised by the validators. |
| `policy_error` | Runtime verdict from the SDK, not raised by the validators. |
