"""The Policy API registry: the one table from a `policy_api` name to its contract.

Every place that must act on a Policy API (the contract runner, the CLI) looks it up here
rather than comparing names.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from roboeval_policy_sdk.abi import openarm_code_v1, openarm_v1
from roboeval_policy_sdk.errors import ParticipantVisibleError
from roboeval_policy_sdk.observation import CodeObservation, Observation

if TYPE_CHECKING:
    from roboeval_policy_sdk.fixtures.format import Fixture

__all__ = ["SUPPORTED_POLICY_APIS", "PolicyApi", "get_policy_api"]


@dataclass(frozen=True)
class PolicyApi:
    name: str
    observation_class: type
    validate_observation: Callable[..., None]
    validate_action: Callable[..., np.ndarray]
    camera_keys: tuple[str, ...]
    # (n_episodes, n_steps, seed=0) -> Fixture; None when this SDK has no synthetic fixture
    # for the API.
    synthetic_fixture: Callable[..., Fixture] | None


def _synthetic_openarm_v1(n_episodes: int = 2, n_steps: int = 5, seed: int = 0) -> Fixture:
    # Imported here so this module never imports the fixtures package at load time.
    from roboeval_policy_sdk.fixtures.synthetic import make_synthetic_fixture

    return make_synthetic_fixture(n_episodes=n_episodes, n_steps=n_steps, seed=seed)


def _synthetic_openarm_code_v1(n_episodes: int = 2, n_steps: int = 5, seed: int = 0) -> Fixture:
    from roboeval_policy_sdk.fixtures.synthetic import make_synthetic_fixture

    return make_synthetic_fixture(
        n_episodes=n_episodes, n_steps=n_steps, seed=seed, policy_api=openarm_code_v1.POLICY_API)


_POLICY_APIS: dict[str, PolicyApi] = {
    openarm_v1.POLICY_API: PolicyApi(
        name=openarm_v1.POLICY_API,
        observation_class=Observation,
        validate_observation=openarm_v1.validate_observation,
        validate_action=openarm_v1.validate_action,
        camera_keys=openarm_v1.CAMERA_KEYS,
        synthetic_fixture=_synthetic_openarm_v1,
    ),
    openarm_code_v1.POLICY_API: PolicyApi(
        name=openarm_code_v1.POLICY_API,
        observation_class=CodeObservation,
        validate_observation=openarm_code_v1.validate_observation,
        validate_action=openarm_code_v1.validate_action,
        camera_keys=openarm_code_v1.CAMERA_KEYS,
        synthetic_fixture=_synthetic_openarm_code_v1,
    ),
}

SUPPORTED_POLICY_APIS: tuple[str, ...] = ("openarm-v1", "openarm-code-v1")


def get_policy_api(name: object) -> PolicyApi:
    """The Policy API called `name`; ParticipantVisibleError (a tool error) if unsupported."""
    if not isinstance(name, str) or name not in _POLICY_APIS:
        raise ParticipantVisibleError(
            f"unknown Policy API {name!r}; this SDK supports {', '.join(SUPPORTED_POLICY_APIS)}")
    return _POLICY_APIS[name]
