# RoboEval Policy SDK

The public participant-facing contract for RoboEval robot-policy
competitions. Definitions here mirror the RoboEval backend's domain language
from the participant's side of the trust boundary.

## Language

**Policy API**:
The versioned participant contract: the `Policy` class shape plus the Canonical Policy ABI, versioned per embodiment (first: `openarm-v1`), independent of this package's semver.
_Avoid_: SDK package version, IPC protocol, RoboEval's internal plugin interface

**Canonical Policy ABI**:
The frozen observation/action contract of `openarm-v1`: images keyed `front`/`high_opposite`/`wrist_left`/`wrist_right` at 640×360 (W×H) HWC RGB uint8 — arrays of shape (360, 640, 3), state `float32[16]` grouped (left arm ×7, left gripper, right arm ×7, right gripper) in radians, action `float32[16]` absolute joint targets.
_Avoid_: raw simulator view, scene camera names, 18-wide interleaved state

**Policy**:
The participant-authored class (`entrypoint: policy:Policy`) with named-injected `__init__(resources_dir, device)`, per-episode `reset()`, single-action `predict(observation)`, and optional idempotent `close()`.
_Avoid_: pickled policy object, RoboEval PolicyPlugin

**ChunkedPolicy**:
The optional SDK base class that manages the per-step action queue for chunk-emitting models; subclasses implement `predict_chunk()`.
_Avoid_: mandatory base class, evaluator-side replanning

**Named injection**:
Binding harness-provided values to policy parameters by name (`smart_call`), so new harness parameters never break existing policies.
_Avoid_: positional calling convention, typed dispatch

**Verdict**:
The typed classification of a contract failure (wrong shape, non-finite, deadline, …) attached to every `ContractViolation` and recorded per episode.
_Avoid_: bare exception, untyped error string

**Contract Test**:
The local replay of a fixture through a policy under compute budgets (`roboeval-sdk test`), enforcing the same validators and budget semantics as scored evaluation.
_Avoid_: simulator smoke test, cloud preflight

**Fixture**:
A recorded or synthetic sequence of canonical observations (single `.npz`, no pickle) used by the Contract Test.
_Avoid_: benchmark episode, hidden evaluation data

**Budgets**:
The policy compute limits (model load, first-predict warmup, per-predict deadline, per-episode compute); provisional values until frozen against the official baseline on competition hardware.
_Avoid_: episode wall-clock timeout, simulator step budget

**Submission Bundle**:
The immutable artifact pair: a code bundle (`submission.yaml`, `policy.py`, optional source packages) plus the digest-identified weight artifact in `resources/`, reusable across code revisions.
_Avoid_: single monolithic zip, external weight URL

**Runtime Profile**:
A versioned dependency manifest (exact Python/framework pins) built into a public, digest-pinned policy-runtime image; declared in `submission.yaml`.
_Avoid_: participant-chosen dependencies, unpinned image tag

**ParticipantVisibleError**:
The error tier whose message is safe to show a participant verbatim; everything else stays hidden to avoid leaking evaluator internals.
_Avoid_: raw internal traceback, sanitized-into-uselessness error

## Relationships

- A **Policy** is loaded once per evaluation run; `reset(seed=...)` runs once per episode; `predict()` returns exactly one action per call.
- The **Contract Test** and the trusted evaluator enforce the same **Canonical Policy ABI**, **Budgets**, and **Verdicts** — local results predict scored-run behavior.
- A **Submission Bundle** declares exactly one **Runtime Profile**; unchanged weight artifacts are referenced by digest across code revisions.
- A **Verdict** ends the episode it occurs in; remaining episodes still run.

## Example dialogue

> **Participant:** "My model outputs 16 actions at a time — do I need to return them all from `predict()`?"
> **Maintainer:** "No — `predict()` returns one action per call. Subclass **ChunkedPolicy**, implement `predict_chunk()`, and the SDK dispenses from the queue; `reset()` clears it between episodes."

## Flagged ambiguities

- "SDK version" vs "Policy API version": the package semver moves freely; `openarm-v1` is frozen. A submission pins `policy_api`, not the package version.
