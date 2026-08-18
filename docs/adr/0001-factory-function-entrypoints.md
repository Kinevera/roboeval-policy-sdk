# ADR-0001: Factory-function entrypoints

Status: Accepted (2026-08-17)

## Context

A submission names its entrypoint as `module:name` in `submission.yaml`, and the loader used to
require that name to resolve to a class: an attribute that was not a class was rejected as a
missing class, and the caller then instantiated what it got. A partner platform's convention is an
explicit factory `create_policy(model_directory_path, budget, ...)` that returns the object
carrying the inference methods. Code written that way had to be wrapped in a throwaway class to
load here, for no contract reason: the harness only ever calls the entrypoint and then uses
whatever it gets back.

RoboEval monorepo ADR-0002 already decided that no base class is required and that harness values
are bound to parameters by name rather than by position. Under both rules a class and a factory
function are the same thing to the harness — a callable that produces a policy.

## Decision

The entrypoint grammar is unchanged (`ENTRYPOINT_PATTERN`, `module:name`); the name it resolves to
may be any callable. `load_entrypoint()` looks the name up on the imported module with `getattr` —
it never scans module contents for something policy-shaped — and raises
`ContractViolation(Verdict.BAD_ENTRYPOINT)` when the name is absent ("entrypoint 'X' not found in
policy.py") or resolves to a non-callable ("... is not callable (expected a class or a factory
function)").

`instantiate_policy(entrypoint, *, resources_dir, device, budgets=PROVISIONAL_BUDGETS)` calls the
entrypoint through `smart_call` with the harness values that `INJECTED_ARGS` documents:
`resources_dir`, `device`, `budgets`. `POLICY_ARG_ALIASES` accepts `model_directory_path` as a
spelling of `resources_dir` and `budget` as a spelling of `budgets`, so a policy written to that
convention loads unchanged. A declared parameter the harness does not know keeps its default, or
receives `None` when it has none.

The callable's return value is the policy. `check_policy(policy)` states the rules in one place —
not `None`, not the class object itself, carrying callable `reset()` and `predict()` — and raises
`BAD_ENTRYPOINT` with a message naming the specific defect. Both `instantiate_policy` and the
contract runner call it, so the same defect earns the same verdict whichever path reached the
policy.

`instantiate_policy` is the single place that knows which names the harness offers. The
`roboeval-sdk test` command calls it, and the trusted evaluator is intended to call it rather than
re-derive the injection rule on its own side.

## Consequences

- A factory that returns nothing usable is a `BAD_ENTRYPOINT` verdict, not a crash: the contract
  runner catches a `ContractViolation` out of the factory and records its verdict as the run's
  `load_verdict`, as it already preserves the typed verdict of a violation raised in `reset()`
  (that one ends the episode). A factory that raises anything else is still `POLICY_ERROR`.
- Policies can learn their budgets at construction. Locally the CLI injects the same `Budgets`
  value it then enforces, so what the policy is told and what the runner measures cannot drift;
  today that value is `PROVISIONAL_BUDGETS`, and frozen numbers arrive by the same path.
- Adding a fourth injected value stays non-breaking, because existing signatures simply do not
  mention it.
- Loading stays explicit and unambiguous: a policy module may define any number of classes and
  helper functions, and only the manifest decides which one is the entrypoint.

## Alternatives considered

- **Keep classes only.** Rejected: it forces factory-style code into a wrapper class that exists
  only to satisfy the loader, and the loader gains nothing from knowing its target is a class — it
  calls the target either way.
- **A manifest field declaring factory vs class.** Rejected: the distinction is already discoverable
  at load time, and the field would make every submission answer a question the harness never needs
  to ask. The grammar stays one thing.
