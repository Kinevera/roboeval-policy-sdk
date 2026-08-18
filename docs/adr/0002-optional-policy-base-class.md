# ADR-0002: Optional `Policy` base class

Status: Accepted (2026-08-17)

## Context

RoboEval monorepo ADR-0002 deliberately required no base class: a policy is any object with
callable `reset()` and `predict()`, and the harness binds constructor arguments by name. That keeps
the one file the evaluator loads free of a mandatory SDK import and avoids metaclass conflicts with
model base classes participants already inherit from.

The cost surfaced when outside reviewers read the SDK: they went looking for a `Policy` class to
read the contract from, did not find one, and were left inferring the required methods from prose
and from the quickstarter template. Editors and type checkers had nothing to complete against
either.

Those are documentation and tooling problems, not contract problems. They are solved by shipping a
class, and only made worse by requiring one.

## Decision

Ship `roboeval_policy_sdk.Policy`, exported from the package root, declaring the whole contract:
`reset(seed=None)` and `close()` as documented no-ops, and `predict(observation)` raising
`NotImplementedError("Policy subclasses must implement predict()")`.

Subclassing is optional. Duck typing remains the contract: nothing in the loader, the contract
runner, or the validators ever tests a policy against this base. `check_policy` — shared by
`instantiate_policy` and the contract runner — tests `callable(getattr(policy, "reset", None))`
and the same for `predict()`; the bundle validator never instantiates a policy at all. Tests pin
that: plain classes that are not subclasses of `Policy` run through the contract runner, the
loader, and the CLI to a pass.

`Policy` is a plain class, not an ABC, so subclassing it costs nothing and `abstractmethod` cannot
make it read as mandatory, and a subclass that forgets `predict()` fails loudly on the first call
instead of at construction. `ChunkedPolicy` subclasses `Policy` rather than standing on its own, so
the two helpers read as one contract. The quickstarter written by `roboeval-sdk init` subclasses it
as well, with the template's docstring saying in as many words that this is optional and that a
plain class works just as well.

Nothing here reverses RoboEval monorepo ADR-0002. The base class is an aid to writing a policy, not
a requirement for having one.

## Consequences

- Participants get IDE completion, type-checker signal, and one importable place where the method
  names and signatures are stated.
- The SDK must keep every path free of `isinstance` checks against `Policy`, including future
  validators. The pinning test guards the contract-runner path; the plain-class fixtures in the
  loader, CLI, and validator tests guard the rest — those fixtures must stay plain, and a new path
  must add its own guard.
- The base is now part of the package's public surface: changing a signature on it is a
  participant-visible change, even though the underlying Policy API is what is actually versioned.
- Defaults are inherited silently. A subclass that omits `reset()` gets a no-op, which is right for
  a stateless policy but means any base carrying real state has to say so — as `ChunkedPolicy`
  does, telling subclasses that override `reset()` to call `super().reset(seed)` so the action
  queue is still cleared between episodes.

## Alternatives considered

- **`typing.Protocol` instead of a class.** Rejected: it gives type-checker support and nothing
  else — no runnable no-op `reset()`/`close()`, no loud `predict()` — and a template that references
  a protocol reads as indirection to a participant skimming it.
- **An ABC with an abstract `predict()`.** Rejected: abstract methods make the base read as
  mandatory, and they give nothing over a `NotImplementedError` that names the method to implement.
