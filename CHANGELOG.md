# Changelog

All notable changes to roboeval-policy-sdk. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/). A submission pins its `policy_api`,
not this package's version.

## [0.2.0] - 2026-12-16

Released as the git tag `v0.2.0`. The SDK is not on a package index; install it from the tag
(see the README).

### Added

- Policy API `openarm-code-v1` (#3): the `openarm-v1` observation plus, per camera, `depth`,
  `intrinsics` and `camera_to_base`, on every observation; the actions are unchanged. New:
  `CodeObservation`, `abi/openarm_code_v1.py` (with the public `ContractSpec` and
  `DEPTH_INVALID`), and `abi/registry.py` (with the public `PolicyApi`), which maps a
  `policy_api` name to its observation class, validators, camera keys and synthetic fixture.
  `SUPPORTED_POLICY_APIS` holds both names. The decision is recorded in ADR-0003; the rules are
  in `docs/openarm-code-v1.md`.
- Fixtures for `openarm-code-v1` (#4): the `.npz` fixture format carries depth, intrinsics and
  `camera_to_base` for it (`docs/fixture-format.md`), and the SDK has a synthetic code-v1
  fixture, so `roboeval-sdk test` runs a code-v1 bundle.
- Optional `verdict()` and `episode_report()` on a policy (#2, ADR-0004): claims the policy
  makes about its own episode, recorded on each `EpisodeResult` and printed by
  `roboeval-sdk test`. Their return value never decides `PASS`/`FAIL`, but a slow `verdict()` is
  timed with `predict` and counts toward its deadline, and a `SystemExit` from either method
  fails the episode (`policy_error`, unless it already has a verdict). The checks are public in
  `roboeval_policy_sdk.contract.self_verdict`.
- Runtime profile `numpy` (#1): Python 3.11, `numpy>=1.26,<3` while unfrozen.
- `roboeval_policy_sdk.__version__`, the single source of the package version.
- A CI workflow (lint and tests on Python 3.10 to 3.15) and Dependabot updates of its action pins.

### Changed

- `submission.yaml` `policy_api` accepts `openarm-code-v1`. `run_contract_test` dispatches on the
  fixture's Policy API, and `roboeval-sdk test --fixture` refuses a fixture whose Policy API
  differs from the manifest's (exit 2). A fixture whose Policy API is neither `openarm-v1` nor
  `openarm-code-v1` is refused with a `ParticipantVisibleError` before the policy is built;
  0.1.0 checked every fixture as `openarm-v1`.
- `load_fixture` refuses a `.npz` file whose arrays hold a different number of steps than its
  `n_steps` metadata (`roboeval-sdk test --fixture` exits 2); 0.1.0 loaded the first `n_steps`
  steps of a longer file and failed with an `IndexError` on a shorter one. Only hand-made files
  are affected.
- A policy that already has an unrelated callable attribute named `verdict` or `episode_report`
  now has it called by the contract test (ADR-0004), so a 0.1.0 bundle can go from `PASS` to
  `FAIL` (a slow `verdict()`, or a `SystemExit`). `roboeval-sdk test` prints a `self-verdict:`
  line after every episode, `self-verdict: absent` when the policy has no such method.
- The `unknown_profile` finding names the known profiles (#1). `package` still builds a bundle
  that names an unknown profile; `validate` refuses it.
- A `SystemExit` raised by policy code where the tool runs it is `policy_error`
  (`bad_entrypoint` at import) and never the exit status of `roboeval-sdk` (#15, ADR-0004).
- `validate` shows an import error of the profile registry as it is, instead of an unbound-name
  error (#10).
- `code.zip` members are written stored, with the creating-system byte fixed, so the file is
  the same on every host and Python version. For the same bundle the bytes are the same as
  0.1.0 on Linux and macOS.
- `abi/openarm_code_v1.py` is frozen from this release, like `abi/openarm_v1.py`: a change needs
  a new Policy API version.

### Unchanged

- `openarm-v1`, the `Observation` class and the 11 members of `Verdict`.

## [0.1.0] - 2026-08-18

First version. It was not tagged; the last commit with this version is `3ecf2f5`.
