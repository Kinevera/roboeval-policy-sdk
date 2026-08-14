"""Load the participant's entrypoint class from a code bundle."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from roboeval_policy_sdk.errors import ContractViolation, Verdict


def load_entrypoint(code_dir: str | Path, entrypoint: str):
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
        sys.path.remove(str(code_dir))
    cls = getattr(module, class_name, None)
    if cls is None or not isinstance(cls, type):
        raise ContractViolation(
            Verdict.BAD_ENTRYPOINT,
            f"class {class_name!r} not found in {module_file.name}")
    return cls
