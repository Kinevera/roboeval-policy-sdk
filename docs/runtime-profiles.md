# Runtime profiles

A runtime profile is a versioned dependency manifest (a Python version plus package
requirements) for the policy-runtime image a submission runs in. `submission.yaml` names
exactly one, in `runtime_profile`.

| Name | Display name | Python | Frozen | Packages |
|---|---|---|---|---|
| `groot-n17` | GR00T N1.7 | 3.11 | no | none yet |
| `lerobot` | LeRobot | 3.11 | no | none yet |
| `numpy` | NumPy | 3.11 | no | `numpy>=1.26,<3` |
| `pytorch-general` | General PyTorch | 3.11 | no | none yet |

(`roboeval_policy_sdk.profiles.registry.list_profiles()` and `get_profile(name)` return the
same data.)

## The `numpy` profile

The minimal profile, for code policies that need only the standard library and numpy
(`>=1.26,<3`) on Python 3.11. Name it with `runtime_profile: numpy`.

## Package values

Each value in a profile's `packages` is a PEP 440 specifier string. While a profile is
unfrozen (`frozen = false`) it may be a range, such as `>=1.26,<3`. Once the profile is
frozen, with the runtime-image release, the value is an exact `==` pin. No runtime image is
published yet, so `roboeval-sdk test --image` still exits 2.

## Unknown profile names

`roboeval-sdk validate` reports a name that is not in the table as `[unknown_profile]`
(exit 1), and the message lists the known names. `roboeval-sdk package` does not refuse an
unknown name: it still builds `code.zip`, because the profile check belongs to `validate`
and to the evaluator.
