"""Load the participant's entrypoint class from a code bundle."""
from __future__ import annotations

import contextlib
import importlib.util
import re
import sys
from pathlib import Path

from roboeval_policy_sdk.errors import ContractViolation, Verdict
from roboeval_policy_sdk.submission.schema import ENTRYPOINT_PATTERN


def load_entrypoint(code_dir: str | Path, entrypoint: str):
    # Re-check the manifest's entrypoint grammar here: this function is also reachable with a
    # string that never went through the schema, and an absolute or dotted-escape module name
    # would make the `code_dir / ...` join below resolve outside the bundle.
    if not re.fullmatch(ENTRYPOINT_PATTERN, entrypoint):
        raise ContractViolation(
            Verdict.BAD_ENTRYPOINT,
            f"entrypoint must look like 'module:Class', got {entrypoint!r}")
    code_dir = Path(code_dir)
    module_name, _, class_name = entrypoint.partition(":")
    module_file = code_dir / (module_name.replace(".", "/") + ".py")
    if not module_file.is_file():
        raise ContractViolation(
            Verdict.BAD_ENTRYPOINT, f"entrypoint module not found: {module_file.name}")
    spec = importlib.util.spec_from_file_location(f"_participant_{module_name}", module_file)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(code_dir))
    try:
        spec.loader.exec_module(module)
    except Exception as exc:
        raise ContractViolation(
            Verdict.BAD_ENTRYPOINT, f"entrypoint module failed to import: {exc!r}") from exc
    finally:
        # Participant code that rebuilds or clears sys.path leaves nothing to remove; the
        # resulting ValueError would replace the BAD_ENTRYPOINT verdict being raised above.
        with contextlib.suppress(ValueError):
            sys.path.remove(str(code_dir))
    cls = getattr(module, class_name, None)
    if cls is None or not isinstance(cls, type):
        raise ContractViolation(
            Verdict.BAD_ENTRYPOINT,
            f"class {class_name!r} not found in {module_file.name}")
    return cls
