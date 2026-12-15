"""Runtime-profile registry (RoboEval monorepo ADR-0005). Pins/images freeze via the image-CI
plan.

``packages`` maps a distribution name to a PEP 440 specifier string: a range while the profile
is unfrozen, an exact ``==`` pin once frozen.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib import resources

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


@dataclass(frozen=True)
class Profile:
    name: str
    display_name: str
    python: str
    image: str | None
    frozen: bool
    packages: dict[str, str]


def _load_all() -> dict[str, Profile]:
    out: dict[str, Profile] = {}
    data_dir = resources.files("roboeval_policy_sdk.profiles").joinpath("data")
    for entry in data_dir.iterdir():
        if not entry.name.endswith(".toml"):
            continue
        doc = tomllib.loads(entry.read_text(encoding="utf-8"))
        meta = doc["profile"]
        out[meta["name"]] = Profile(
            name=meta["name"], display_name=meta["display_name"],
            python=meta["python"], image=meta.get("image"),
            frozen=meta.get("frozen", False), packages=dict(doc.get("packages", {})))
    return out


_PROFILES = _load_all()


def list_profiles() -> tuple[str, ...]:
    return tuple(sorted(_PROFILES))


def get_profile(name: str) -> Profile:
    return _PROFILES[name]
