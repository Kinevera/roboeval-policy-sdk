"""Load the participant's entrypoint — a class or a factory function — from a code bundle."""
from __future__ import annotations

import contextlib
import importlib.util
import re
import sys
from pathlib import Path

from roboeval_policy_sdk.contract.budgets import PROVISIONAL_BUDGETS, Budgets
from roboeval_policy_sdk.errors import ContractViolation, Verdict
from roboeval_policy_sdk.injection import smart_call
from roboeval_policy_sdk.submission.schema import ENTRYPOINT_PATTERN

#: Parameter names a policy class or factory may declare, and the harness value each receives.
#: An unknown name keeps its default, or receives None if it has none (see injection.smart_call),
#: so a policy may declare parameters this SDK version does not know about.
INJECTED_ARGS = ("resources_dir", "device", "budgets")

#: Alternate spellings accepted for the same values. Keys are participant parameter names,
#: values are the canonical names they draw from. `model_directory_path` and `budget` are the
#: names a partner platform's factory convention uses
#: (`create_policy(model_directory_path, budget, ...)`); a policy written for it loads unchanged.
POLICY_ARG_ALIASES: dict[str, tuple[str, ...]] = {
    "model_directory_path": ("resources_dir",),
    "budget": ("budgets",),
}


def load_entrypoint(code_dir: str | Path, entrypoint: str):
    # Re-check the manifest's entrypoint grammar here: this function is also reachable with a
    # string that never went through the schema, and an absolute or dotted-escape module name
    # would make the `code_dir / ...` join below resolve outside the bundle.
    if not re.fullmatch(ENTRYPOINT_PATTERN, entrypoint):
        raise ContractViolation(
            Verdict.BAD_ENTRYPOINT,
            f"entrypoint must look like 'module:name', got {entrypoint!r}")
    code_dir = Path(code_dir)
    module_name, _, name = entrypoint.partition(":")
    module_file = code_dir / (module_name.replace(".", "/") + ".py")
    if not module_file.is_file():
        raise ContractViolation(
            Verdict.BAD_ENTRYPOINT, f"entrypoint module not found: {module_file.name}")
    spec = importlib.util.spec_from_file_location(f"_participant_{module_name}", module_file)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(code_dir))
    try:
        spec.loader.exec_module(module)
    except (Exception, SystemExit) as exc:  # a module-level sys.exit() is a failed import too
        raise ContractViolation(
            Verdict.BAD_ENTRYPOINT, f"entrypoint module failed to import: {exc!r}") from exc
    finally:
        # Participant code that rebuilds or clears sys.path leaves nothing to remove; the
        # resulting ValueError would replace the BAD_ENTRYPOINT verdict being raised above.
        with contextlib.suppress(ValueError):
            sys.path.remove(str(code_dir))
    try:
        target = getattr(module, name, None)
    except SystemExit as exc:  # a module-level __getattr__ is participant code too
        raise ContractViolation(
            Verdict.BAD_ENTRYPOINT,
            f"entrypoint {name!r} look-up in {module_file.name} failed: {exc!r}") from exc
    if target is None:
        raise ContractViolation(
            Verdict.BAD_ENTRYPOINT, f"entrypoint {name!r} not found in {module_file.name}")
    # callable(), not isinstance(target, type): a factory function is as good an entrypoint as
    # a class, and the harness only ever calls it. A module attribute that is neither still
    # earns a verdict here rather than a TypeError later.
    if not callable(target):
        raise ContractViolation(
            Verdict.BAD_ENTRYPOINT,
            f"entrypoint {name!r} in {module_file.name} is not callable "
            "(expected a class or a factory function)")
    return target


def check_policy(policy) -> None:
    """Raise BAD_ENTRYPOINT unless `policy` is shaped like a policy object.

    A shape check on the object, never a base-class check: duck typing is the contract, so
    this asks only what the harness will actually call. Shared so that every path to a policy
    — instantiate_policy and the contract runner — earns the same verdict for the same defect.
    """
    if policy is None:
        raise ContractViolation(
            Verdict.BAD_ENTRYPOINT, "entrypoint returned None instead of a policy")
    # Before the method check: a class object usually carries both methods as plain functions,
    # so it would pass that check and only fail later, deep in an episode, on the missing self.
    if isinstance(policy, type):
        raise ContractViolation(
            Verdict.BAD_ENTRYPOINT,
            f"entrypoint returned the class {policy.__name__} itself instead of an instance; "
            "a factory must return a policy object")
    missing = [f"{m}()" for m in ("reset", "predict") if not callable(getattr(policy, m, None))]
    if missing:
        raise ContractViolation(
            Verdict.BAD_ENTRYPOINT,
            f"policy has no callable {' and '.join(missing)}; "
            "the Policy API requires reset() and predict()")


def instantiate_policy(entrypoint, *, resources_dir: str | Path, device: str,
                       budgets: Budgets = PROVISIONAL_BUDGETS):
    """Call the loaded entrypoint (class or factory) with harness values injected by name.

    Returns the policy object the entrypoint produced. Raises ContractViolation
    (BAD_ENTRYPOINT) when the entrypoint returns nothing usable: None, the class itself, or an
    object without callable reset() and predict(). Anything the entrypoint itself raises
    propagates unchanged; the contract runner classifies it.
    """
    # The one place that knows which names the harness offers; keep it and INJECTED_ARGS
    # together, since that constant is what documents them to participants.
    available = {"resources_dir": str(resources_dir), "device": device, "budgets": budgets}
    policy = smart_call(entrypoint, available, aliases=POLICY_ARG_ALIASES)
    check_policy(policy)
    return policy
