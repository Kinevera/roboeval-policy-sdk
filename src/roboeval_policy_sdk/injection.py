"""Name-based argument injection (the pattern that keeps the Policy API extensible).

Harness-provided values are bound to a callable's parameters by name; unknown
parameter names receive None unless a default exists. Adding new harness values
is therefore never a breaking change for existing policies.
"""
from __future__ import annotations

import inspect


def smart_call(func, available: dict, aliases: dict[str, tuple[str, ...]] | None = None):
    sig = inspect.signature(func)
    kwargs = {}
    for name, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if name in available:
            kwargs[name] = available[name]
            continue
        for alias in (aliases or {}).get(name, ()):
            if alias in available:
                kwargs[name] = available[alias]
                break
        else:
            if param.default is inspect.Parameter.empty:
                kwargs[name] = None
    return func(**kwargs)
