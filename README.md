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
  Actions are unchanged. The field definitions, rules and verdicts are in
  [docs/openarm-code-v1.md](docs/openarm-code-v1.md).

Fixtures for both APIs share one format, described in
[docs/fixture-format.md](docs/fixture-format.md); `roboeval-sdk test --fixture` refuses a
fixture of the other Policy API (exit 2).

The bundle directory is on `sys.path` only while the entry module executes;
modules it imports then (and submodules of packages it imported) still resolve
later. Threads are allowed. The contract test times only `predict`; compute a
policy does in background threads is not timed per call, and an evaluator may
account a policy's total CPU time per episode.

## The four commands

Install the SDK and scaffold a submission bundle:

```bash
pip install roboeval-policy-sdk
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

Licensed under Apache-2.0.
