"""ABI-valid synthetic fixtures so `roboeval-sdk test` works before recorded fixtures ship."""
from __future__ import annotations

import numpy as np

from roboeval_policy_sdk.abi.openarm_v1 import CAMERA_KEYS, IMAGE_SHAPE, POLICY_API, STATE_DIM
from roboeval_policy_sdk.fixtures.format import EpisodeFixture, Fixture
from roboeval_policy_sdk.observation import Observation

_LANGUAGE = "Pack one required item into the carton and leave it stable."


def make_synthetic_fixture(n_episodes: int = 2, n_steps: int = 5, seed: int = 0) -> Fixture:
    rng = np.random.default_rng(seed)
    episodes = []
    for e in range(n_episodes):
        steps = [
            Observation(
                images={k: rng.integers(0, 256, IMAGE_SHAPE, dtype=np.uint8)
                        for k in CAMERA_KEYS},
                state=rng.uniform(-0.5, 0.5, STATE_DIM).astype(np.float32),
                language=_LANGUAGE,
            )
            for _ in range(n_steps)
        ]
        episodes.append(EpisodeFixture(seed=seed * 1000 + e, language=_LANGUAGE, steps=steps))
    return Fixture(name=f"synthetic-{seed}", policy_api=POLICY_API, episodes=episodes)
