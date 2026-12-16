# RoboEval Policy SDK

The public participant-facing contract for RoboEval robot-policy
competitions. Definitions here mirror the RoboEval backend's domain language
from the participant's side of the trust boundary.

## Language

**Policy API**:
The versioned participant contract: the policy object shape (`reset`/`predict`/`close`) plus the Canonical Policy ABI, versioned per embodiment (first: `openarm-v1`; second: `openarm-code-v1`), independent of this package's semver.
_Avoid_: SDK package version, IPC protocol, RoboEval's internal plugin interface

**Canonical Policy ABI**:
The frozen observation/action contract of `openarm-v1` (`openarm-code-v1` extends it, see below; the action contract is shared): images keyed `front`/`high_opposite`/`wrist_left`/`wrist_right` at 640×360 (W×H) HWC RGB uint8 — arrays of shape (360, 640, 3), state `float32[16]` grouped (left arm ×7, left gripper, right arm ×7, right gripper) in radians, action `float32[16]` absolute joint targets.
_Avoid_: raw simulator view, scene camera names, 18-wide interleaved state

**Code observation**:
The `openarm-code-v1` observation (`CodeObservation`): the openarm-v1 fields plus, per camera, `depth` (float32 metres, z-depth, `0.0` = no valid return), `intrinsics` (float64 pinhole K) and `camera_to_base` (float64, OpenCV camera frame to `BASE_FRAME`), sent on every observation.
_Avoid_: depth frame, RGB-D observation, a subclass of `Observation`

**Policy API registry**:
`abi.registry`: the one table that maps a `policy_api` name to its observation class, validators, camera keys and synthetic fixture; every dispatch site uses it.
_Avoid_: string comparisons on `policy_api` scattered through the code

**Policy**:
The participant-authored object (`entrypoint: policy:Policy`) with named-injected construction (`resources_dir`, `device`, `budgets`), per-episode `reset()`, single-action `predict(observation)`, and optional idempotent `close()`; subclassing the SDK's optional `Policy` base buys IDE and type-checker support, never required — duck typing is the contract.
_Avoid_: pickled policy object, RoboEval PolicyPlugin, mandatory SDK base class

**ChunkedPolicy**:
The optional SDK base class that manages the per-step action queue for chunk-emitting models; subclasses implement `predict_chunk()`.
_Avoid_: mandatory base class, evaluator-side replanning

**Factory entrypoint**:
The callable named by `module:name` in `submission.yaml` that returns the policy — a factory function is as valid an entrypoint as a class, and both are called with `resources_dir`, `device`, and `budgets` injected by name (`model_directory_path` and `budget` are accepted spellings of `resources_dir` and `budgets`).
_Avoid_: scanning the module for a policy, a manifest flag for factory vs class

**Named injection**:
Binding harness-provided values to policy parameters by name (`smart_call`), so new harness parameters never break existing policies; a declared parameter the SDK does not know keeps its default, or receives `None` when it has none.
_Avoid_: positional calling convention, typed dispatch

**Verdict**:
The typed classification of a contract failure (wrong shape, non-finite, deadline, …) attached to every `ContractViolation` and recorded per episode.
_Avoid_: bare exception, untyped error string

**Self-verdict**:
A policy's optional claim about its own episode, returned by `verdict()` as `{outcome: done|failed, reason}`; recorded with the runner's step and a status (`ok`, `absent`, `malformed`, `error`), never used for scoring.
_Avoid_: Verdict (the contract-failure taxonomy), success, result

**Episode report**:
A policy's optional JSON object from `episode_report()`, requested once per episode, bounded at 1 048 576 bytes inclusive; recorded as a status (`ok`, `absent`, `error`, `not_json`, `too_large`) and a size.
_Avoid_: log upload, evaluator record

**Contract Test**:
The local replay of a fixture through a policy under compute budgets (`roboeval-sdk test`), enforcing the same validators and budget semantics as scored evaluation.
_Avoid_: simulator smoke test, cloud preflight

**Fixture**:
A recorded or synthetic sequence of observations of one Policy API (single `.npz`, no pickle; `openarm-code-v1` fixtures add per-camera depth, K and T members) used by the Contract Test.
_Avoid_: benchmark episode, hidden evaluation data

**Budgets**:
The policy compute limits (model load, first-predict warmup, per-predict deadline, per-episode compute); provisional values until frozen against the official baseline on competition hardware.
_Avoid_: episode wall-clock timeout, simulator step budget

**Submission Bundle**:
The immutable artifact pair: a code bundle (`submission.yaml`, `policy.py`, optional source packages) plus the digest-identified weight artifact in `resources/`, reusable across code revisions.
_Avoid_: single monolithic zip, external weight URL

**Runtime Profile**:
A versioned dependency manifest (Python version plus package requirements: PEP 440 ranges while unfrozen, exact pins once frozen) built into a public, digest-pinned policy-runtime image; declared in `submission.yaml`. `numpy` is the minimal profile for code policies (Python 3.11, numpy `>=1.26,<3`).
_Avoid_: participant-chosen dependencies, unpinned image tag

**ParticipantVisibleError**:
The error tier whose message is safe to show a participant verbatim; everything else stays hidden to avoid leaking evaluator internals.
_Avoid_: raw internal traceback, sanitized-into-uselessness error

## Relationships

- A **Policy** is loaded once per evaluation run; `reset(seed=...)` runs once per episode; `predict()` returns exactly one action per call.
- The **Contract Test** and the trusted evaluator enforce the same **Canonical Policy ABI**, **Budgets**, and **Verdicts** — local results predict scored-run behavior.
- A **Submission Bundle** declares exactly one **Runtime Profile**; unchanged weight artifacts are referenced by digest across code revisions.
- A **Verdict** ends the episode it occurs in; remaining episodes still run.
- A **Policy** may be produced by a **Factory entrypoint** or by instantiating a class; both receive the same named-injected values, including **Budgets**.

## Example dialogue

> **Participant:** "My model outputs 16 actions at a time — do I need to return them all from `predict()`?"
> **Maintainer:** "No — `predict()` returns one action per call. Subclass **ChunkedPolicy**, implement `predict_chunk()`, and the SDK dispenses from the queue; `reset()` clears it between episodes."

## Flagged ambiguities

- "SDK version" vs "Policy API version": the package semver moves freely; `openarm-v1` is frozen. A submission pins `policy_api`, not the package version.
- "ADR-000N" now names two sequences: this repo's `docs/adr/` (SDK-owned decisions, from 0001) and the RoboEval monorepo's (founding Policy API decisions 0002–0005; mirroring them here is deferred) — resolved: a bare ADR-000N means this repo; monorepo records are cited as "RoboEval monorepo ADR-000N".
- "`openarm-v2`" is not a Policy API: the OpenArm v2 model is the robot both APIs describe; the APIs are `openarm-v1` and `openarm-code-v1`.
- `BASE_FRAME` ("`arm_origin`") names the OpenArm v2 bimanual model's root frame, the frame `camera_to_base` maps into; it is one name for one frame, not a choice between names.
- Profile pins vs ranges: unfrozen profiles may hold ranges, frozen profiles hold exact pins (owner, 2026-12-15); RoboEval monorepo ADR-0005's "exact pins" describes frozen profiles.
- "Verdict" vs "self-verdict": a **Verdict** is the harness's typed contract failure and ends an episode; a **self-verdict** is the policy's claim and changes nothing (a `SystemExit` raised while making it is `policy_error`). A bad self-verdict is a status, never a Verdict.
- Self-verdict and episode report decisions (ADR-0004): both methods apply to both Policy APIs with no version change; `verdict()` is polled by the evaluator's rule (stop at the first non-`None` return or the first raise, and that first value decides `ok` or `malformed`), replacing the issue's "called after every predict"; reasons lose Unicode categories Cc, Cs, Zl and Zp before the 512-character cut; a report is a JSON object, at most 1 048 576 bytes inclusive of `json.dumps(report, allow_nan=False)` as UTF-8, and `None` means absent; a verdict in the step that ends the episode is kept; the report is requested after any episode verdict, including a failed `reset()`; the checks are public in `roboeval_policy_sdk.contract.self_verdict`.
- Fixture strictness (owner, 2026-12-15): extra fixture members and meta keys are ignored; a member's leading axis must equal its episode's `n_steps` (else `unreadable fixture`); there is no size cap, sizes are documented in `docs/fixture-format.md`.

## Recorded decisions

- **`code.zip` method**: `roboeval-sdk package` writes `code.zip` with every member stored uncompressed (not deflated) and with fixed metadata: member names sorted by relative POSIX path, date 1980-01-01 00:00:00, mode 0644, creating system 3 (Unix). The digest of `code.zip` is therefore the same on every host (Windows included) and on every Python version, and does not depend on the zlib build. A test pins the exact bytes of a fixed bundle by golden digest.
- **`SystemExit` from policy code** (owner, 2026-12-15): at the places where the tool runs and guards policy code (import and the entrypoint look-up, factory, `reset()`, `predict()` / `predict_chunk()`, the returned action while it is validated, `verdict()`, `episode_report()`, `close()` and its look-up) it is `policy_error` where it happened (`bad_entrypoint` at import), the run goes on, and `roboeval-sdk test` exits 1 with `FAIL`, never with the policy's code. From `verdict()` or `episode_report()` it is status `error` and also ends or fails the episode; from `close()` it sets `ContractReport.close_verdict`. `KeyboardInterrupt` and other `BaseException` subclasses still propagate. Limits: an exit raised while the exit itself is formatted, a caller of `run_contract_test` that skips the loader, `__del__`, threads and `atexit` are not covered; require the `PASS` line (README). Whether the evaluator agrees is not shown by this repository (ADR-0004).
- **Policy API `openarm-code-v1`** (owner, 2026-11-27; ADR-0003): a second Policy API is published beside `openarm-v1`, which stays frozen. Release 0.2.0 is the first to support both. From 0.2.0 on `abi/openarm_code_v1.py` is frozen like `abi/openarm_v1.py` (a byte pin in `tests/test_frozen_contract.py`; a change needs a new Policy API version). Three loose points of its validator are accepted as frozen behaviour (a `camera_to_base` translation of any finite size, a depth of `-0.0`, a `str` subclass as `language` or camera key); ADR-0003 lists them. `errors.py` has no byte pin of its own: its 11 `Verdict` members are pinned.
- **Releases** (owner, 2026-12-16): the tag is `vX.Y.Z`, first `v0.2.0`, and the tag is the release: no GitHub release object, no registry publish. The package version has one source, `__version__` in `src/roboeval_policy_sdk/__init__.py`, which the build reads. Release artefacts are built only from `git archive <commit>`, never from a working tree. The README installs the SDK from the tag. Nothing is added to `code.zip` for `openarm-code-v1`.
