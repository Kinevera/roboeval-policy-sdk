# roboeval-policy-sdk

The participant SDK for RoboEval robot-policy competitions. It defines the
two Policy APIs every submission implements, `openarm-v1` (camera images,
proprioceptive state, task instruction) and `openarm-code-v1` (the same, plus
per-camera depth, intrinsics and `camera_to_base`; the actions are the same),
the action contract, and the typed verdicts the evaluator reports when a
submission violates it. Writing against this SDK is how you find out on your
own machine, in seconds, what the graders would otherwise tell you hours
later.

## Policy APIs

`policy_api` in `submission.yaml` names the API your policy implements.

- `openarm-v1`: each observation is an `Observation` with `images` (four
  cameras), `state` and `language`. Frozen.
- `openarm-code-v1`: each observation is a `CodeObservation`: the same three
  fields plus, per camera, `depth` (float32 metres), `intrinsics` (the pinhole
  matrix K) and `camera_to_base` (the camera pose in the robot base frame).
  Actions are unchanged. Frozen from 0.2.0. The field definitions, rules and verdicts are in
  [docs/openarm-code-v1.md](docs/openarm-code-v1.md).

Fixtures for both APIs share one format, described in
[docs/fixture-format.md](docs/fixture-format.md); `roboeval-sdk test --fixture` refuses a
fixture of the other Policy API (exit 2).

The bundle directory is on `sys.path` only while the entry module executes;
modules it imports then (and submodules of packages it imported) still resolve
later. Threads are allowed. The contract test times `predict` (and an optional `verdict()`, see below); compute a
policy does in background threads is not timed per call, and an evaluator may
account a policy's total CPU time per episode.

## The four commands

The SDK is not on a package index: install it from a release tag. Then scaffold a
submission bundle:

```bash
pip install "roboeval-policy-sdk @ git+https://github.com/Kinevera/roboeval-policy-sdk@v0.2.0"
roboeval-sdk init my-submission
cd my-submission
```

`init` writes a runnable quickstarter `policy.py`, the `submission.yaml`
manifest, and an empty `resources/`. Put your weights in `resources/` and
declare each file in `submission.yaml` with its `path`, `sha256`, and `bytes` —
an undeclared file carries no digest, so validation refuses it. Write your model
into `predict()`, then run the remaining three commands in order:

```bash
roboeval-sdk validate .            # manifest, layout, digests, entrypoint import
roboeval-sdk test .                # replay a fixture through your policy under budgets
roboeval-sdk package . --out dist  # build the code.zip + SHA256SUMS you submit
```

`test` takes `--fixture PATH` for a recorded `.npz` fixture (the default is a
synthetic one for the bundle's Policy API, sized by `--episodes` and `--steps`) and
`--device` (default
`cpu`). It reports load time, predict-latency percentiles, peak RSS, and one
line per episode carrying the typed verdict when an episode ends early — the
same validators and budget semantics the graders apply. `--image`, which runs
the bundle inside the pinned runtime-profile image, is pending the
runtime-image release.

`runtime_profile` in `submission.yaml` names one of the runtime profiles listed in
[docs/runtime-profiles.md](docs/runtime-profiles.md); `numpy` is the minimal one for
policies that need only numpy.

The `entrypoint` in `submission.yaml` may name a class or a factory function:
`policy:create_policy` works as well as `policy:Policy`. Either way it must
return a policy object — an instance with `reset()` and `predict()`, never
`None` or the class itself. The harness injects `resources_dir` (a `str`
path), `device`, and `budgets` by name, so declare only the parameters you
want; a parameter this SDK does not know keeps its default, or receives `None`
if it has none — which is why a later SDK can add values without breaking your
policy. `model_directory_path` and `budget` are accepted spellings of the
first and last. `roboeval_policy_sdk.Policy` is an optional base class
(`reset`/`predict`/`close`) for IDE support; a plain class works too.

Exit codes are uniform: `0` success (`PASS` for `test`), `1` validation issues
or a contract-test `FAIL`, `2` a tool error — including `--image` until the
images ship.

A `SystemExit` raised by your code where the tool runs it (at import, including a module-level
`__getattr__` during the entrypoint look-up; in the factory, `reset()`, `predict()` or
`predict_chunk()`; while the returned action is converted and validated; in `verdict()`,
`episode_report()` or `close()`, including looking up an attribute of that name) does not set the
exit code: it is `policy_error` (`bad_entrypoint` at import) and `roboeval-sdk test` prints `FAIL`
and exits 1, whatever code or text the exit carried. `validate` and `package` report an import-time
exit as `bad_entrypoint`. Ctrl-C (`KeyboardInterrupt`) and every other `BaseException` still stop
the tool.

Limits. The tool cannot see: a process exit Python cannot intercept (`os._exit`, a signal); a
`sys.exit` in another thread, in `__del__` or in an `atexit` handler (these are ignored by Python,
or `os._exit` in them ends the process outright); an exit raised again while the tool is formatting
the first one (a `SystemExit` whose `__repr__` or `__notes__` itself exits); and a Python caller of
`run_contract_test` that hands it a policy without going through the loader (the check that the
object has `reset()` and `predict()` then runs outside the guard). A script should therefore require
the `PASS` line as well as exit `0`.

## Optional self-verdict and episode report

A policy may also define two optional methods. Both are **claims** the policy makes about
itself: the evaluator never uses them for success, and `PASS`/`FAIL` never depends on what they return,
with one exception: a `SystemExit`. From `verdict()` it is recorded as status `error` and ends the
episode with `policy_error`; from `episode_report()` it is status `error`, and `policy_error` only
if the episode had no verdict yet (an earlier one, such as `wrong_shape`, is kept). The time
`verdict()` takes counts like any other time the policy spends in a step. A
missing method is fine; the optional `Policy` base class has no-op versions that return `None`.

- `verdict()` returns `None` until the policy has decided, then
  `{"outcome": "done" | "failed", "reason": str}` and nothing else (no step: the harness records its
  own).
- `episode_report()` returns a JSON object (a `dict`), or `None`.

`verdict()` is called after `predict()` until it first returns something other than `None`, or
raises; that first value decides, and it is not called again in that episode. (The issue text
that proposed this feature says "called after every predict"; the evaluator's rule, which the
contract test mirrors, replaced it.) It runs inside the timed region of the step, so a slow
`verdict()` counts toward the `predict` deadline and the episode compute budget. The step
recorded is the 0-based index of the `predict()` call after which `verdict()` answered, and a
verdict returned in the step that ends the episode is kept. The reason loses control
characters (Unicode categories Cc, Cs, Zl and Zp) and is then cut to 512 characters.

`episode_report()` is requested once at the end of each episode, also after an episode ended
with a typed verdict or a failed `reset()`, and is not timed. It may be at most 1 048 576 bytes
(inclusive) of `json.dumps(report, allow_nan=False)` encoded as UTF-8. That measure escapes
non-ASCII text, so a character costs 6 bytes (12 above the Basic Multilingual Plane), not its
UTF-8 length. A report that is not a JSON object, or does not serialise (NaN, `numpy.float32`,
cycles, arbitrary objects), is refused.

The contract test records the result on each `EpisodeResult`:

| field | meaning |
| --- | --- |
| `policy_verdict` | `{"outcome", "reason"}` (reason sanitized), or `None` |
| `policy_verdict_step` | 0-based `predict()` index of that verdict, or `None` |
| `policy_verdict_status` | `ok`, `absent`, `malformed`, `error` |
| `policy_report_status` | `ok`, `absent`, `error`, `not_json`, `too_large` |
| `policy_report_bytes` | measured size for `ok` and `too_large`, else `None` |

A bad self-verdict is a status, never a `Verdict`. `roboeval-sdk test` prints one line after
each episode: `  self-verdict: <outcome> at step <k>: <reason>` when the status is `ok`, otherwise
`  self-verdict: absent`, `malformed` or `error`; when the report was refused it adds
`  report: <status>` (with ` (<n> bytes)` when the size is known). The checks live in
`roboeval_policy_sdk.contract.self_verdict` (`sanitize_reason`, `normalize_verdict`,
`measure_report`, `REPORT_LIMIT_BYTES`, `REASON_LIMIT_CHARS`).

A 0.1.0 policy that already has an unrelated callable attribute named `verdict` or `episode_report` is now
called by the contract test; the call is recorded as a status and never decides `PASS`/`FAIL` by its
return value, but a slow `verdict` is timed with `predict` and counts like any other time the policy
spends in the step (it can end the episode with a deadline failure).

Release 0.2.0 supports the Policy APIs `openarm-v1` and `openarm-code-v1`;
[CHANGELOG.md](CHANGELOG.md) lists the changes. The decision to publish `openarm-code-v1`
(2026-11-27) is recorded in [ADR-0003](docs/adr/0003-policy-api-openarm-code-v1.md) and in
[CONTEXT.md](CONTEXT.md).

Licensed under Apache-2.0.
