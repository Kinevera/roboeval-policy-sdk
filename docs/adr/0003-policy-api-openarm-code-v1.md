# ADR-0003: A second Policy API, `openarm-code-v1`

Status: Accepted (2026-11-27, owner decision; recorded with the change that implements it)

## Context

Code policies (policies that compute from geometry rather than only from pixels) need depth and
camera calibration on every observation. `openarm-v1` is frozen: its constants, the `Observation`
class and the eleven `Verdict` values cannot grow a field. The request is tracked in issues #3
and #4.

## Decision

Add a second Policy API, `openarm-code-v1`, next to the frozen one.

- Content: `openarm-v1` plus, per camera, `depth`, `intrinsics` and `camera_to_base`, in a new
  container, `CodeObservation`. Actions are unchanged. The definitions are in
  `docs/openarm-code-v1.md`.
- `abi/openarm_v1.py`, `Observation` and `Verdict` are untouched; tests pin them
  (`tests/test_frozen_contract.py`).
- No new verdict. Every check maps onto one of the eleven existing ones (the table in the
  document).
- A registry (`abi/registry.py`) maps a `policy_api` name to its observation class, validators,
  camera keys and synthetic fixture. The runner and the CLI look the API up there.
- `run_contract_test` dispatches on the fixture's `policy_api`. `roboeval-sdk test` refuses a
  `--fixture` whose API differs from the bundle manifest's (exit 2), and an unsupported name is
  refused before the policy is built.
- The stricter shared-field checks (finite state, the observation exactly a `CodeObservation`, `state` exactly an
  `np.ndarray`, the per-camera mappings exactly `dict`s) apply to `openarm-code-v1` only; the
  validators never coerce, and `openarm-v1` behaves as in 0.1.0.
- `BASE_FRAME = "arm_origin"`: the OpenArm v2 bimanual model's root frame.
- `validate_action` falls back to the packaged joint-limits file when no limits are passed, for
  the OpenArm joint set only. The file does not exist yet, so the fallback is provisional.
- `ContractSpec`, `PolicyApi` and `DEPTH_INVALID` are public; `ContractSpec` and `PolicyApi` are
  frozen dataclasses; `ContractSpec` checks its values at construction (tuples of non-empty
  `str`, positive `int` shapes of the right length, a `state_layout` of `(str, positive int)`
  pairs with non-empty, distinct names, a depth shape aligned with the image, a positive `int`
  control rate, and a non-empty `str` for `policy_api` and `base_frame`) and never coerces.
- The validator module was contributed under Apache-2.0 by its author.
- `abi/openarm_code_v1.py` is frozen from the v0.2.0 tag, like `abi/openarm_v1.py`.

## Consequences

- Two validators must be kept in step on the shared fields.
- A fixture's `policy_api` now matters to `run_contract_test`; 0.1.0 validated every fixture as
  `openarm-v1`. A fixture for `openarm-code-v1` must hold `CodeObservation` steps.
- Messages for the same shared-field defect differ between the two APIs in wording (they name the
  same field and camera).
- `roboeval-sdk test` runs an `openarm-code-v1` bundle: the Policy API has a synthetic fixture, and
  the `.npz` fixture format carries depth and calibration for it (see `docs/fixture-format.md`).
  `run_contract_test` with `CodeObservation` steps remains available from Python.

## Accepted as frozen behaviour

The validator of `openarm-code-v1` is frozen from 0.2.0, so three loose points of it are
frozen too. They are accepted as they are, not left open, and a change to any of them needs a
new Policy API version:

- A `camera_to_base` whose translation column has any finite size passes. Only the rotation
  block, the last row and finiteness are checked; the size of the translation is not.
- A depth of `-0.0` passes as a valid value (it equals `0.0`, which marks no return), while a
  strictly negative depth is refused.
- A `str` subclass is accepted where a `str` is expected as the `language` or as a camera key
  of a per-camera mapping.
