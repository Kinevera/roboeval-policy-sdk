# Fixture format

A fixture is a recorded or synthetic sequence of observations of one Policy API. This is
the on-disk format that `save_fixture` writes and `load_fixture` reads, and that
`roboeval-sdk test --fixture` takes.

## File

One file, a NumPy `.npz` written with `np.savez_compressed`. There is no pickle: no member
is an object array, and the loader reads with `allow_pickle=False`. A file that is not a
valid `.npz` archive is reported as `unreadable fixture: ...`.

## `meta`

`meta` is a 0-d unicode array holding one JSON object:

```json
{"name": "str", "policy_api": "str",
 "episodes": [{"seed": 0, "language": "str", "n_steps": 5}]}
```

`seed` is an int or `null`; `n_steps` is an int >= 0. Extra top-level keys and extra
episode keys are allowed and ignored by `load_fixture` (a recorder may add some).

## Members

For episode `i` (0-based) and camera `c`, one of `front`, `high_opposite`, `wrist_left`,
`wrist_right`. `T` is the number of steps of the episode.

| Member | Policy API | dtype | Shape | Content |
|---|---|---|---|---|
| `ep{i}_{c}` | both | `uint8` | (T, 360, 640, 3) | RGB image |
| `ep{i}_state` | both | `float32` | (T, 16) | proprioceptive state |
| `ep{i}_{c}_depth` | `openarm-code-v1` only | `float32` | (T, 360, 640) | depth in metres |
| `ep{i}_{c}_K` | `openarm-code-v1` only | `float64` | (T, 3, 3) | pinhole intrinsics |
| `ep{i}_{c}_T` | `openarm-code-v1` only | `float64` | (T, 4, 4) | camera to `BASE_FRAME` |

The leading axis `T` of every member of an episode equals that episode's `n_steps`, and
index `t` of every member is the same step. The field rules for the code-v1 members are in
[openarm-code-v1.md](openarm-code-v1.md).

## Reading

- `load_fixture` returns `CodeObservation` steps for `policy_api == "openarm-code-v1"` and
  `Observation` steps for any other `policy_api`.
- Members that the format does not name are ignored.
- A missing member, a member whose leading axis is not `n_steps`, or a non-integer
  `n_steps` is the error `unreadable fixture: ...`, not a traceback.
- `load_fixture` does not change values. Depth must already be finite and `>= 0`, with
  `0.0` for no return: a producer maps a "no hit" `+inf` to `0.0` before writing.
  `roboeval-sdk test` reports a non-finite depth as a tool error (exit 2).
- Fixtures that 0.1.0's `save_fixture` wrote (the `openarm-v1` members only) load unchanged. A
  hand-made file whose member holds more steps than `n_steps` used to load with the extra frames
  dropped; it is now refused as above.

## Sizes

Per camera and step: image 691 200 bytes, depth 921 600, K 72, T 128. State is 64 bytes
per step. One `openarm-code-v1` step is therefore 6 452 064 bytes uncompressed (an
`openarm-v1` step: 2 764 864). A member holds `T` times its per-step size.

`load_fixture` enforces no size limit and reads the whole file into memory; a reader that
needs a bound computes it from these sizes and its maximum `T`.

## Stability

The member names, dtypes and meta keys of both layouts are part of the Policy API's fixture
format.
