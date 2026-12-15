"""Builders for openarm-code-v1 test data (a helper module, not collected by pytest)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from roboeval_policy_sdk.abi import openarm_code_v1
from roboeval_policy_sdk.abi.openarm_code_v1 import CAMERA_KEYS, DEPTH_INVALID, DEPTH_SHAPE
from roboeval_policy_sdk.fixtures.format import EpisodeFixture, Fixture
from roboeval_policy_sdk.observation import CodeObservation

LANGUAGE = "Pick up the red box and place it on the blue plate."


def intrinsics() -> np.ndarray:
    return np.array([[457.0, 0.0, 320.0], [0.0, 457.0, 180.0], [0.0, 0.0, 1.0]])


def camera_to_base() -> np.ndarray:
    """A camera looking along base +x with OpenCV axes (a proper rotation)."""
    t = np.eye(4)
    t[:3, :3] = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
    t[:3, 3] = [0.3, 0.0, 0.5]
    return t


def _depth() -> np.ndarray:
    depth = np.full(DEPTH_SHAPE, 1.5, np.float32)
    depth[:10, :] = DEPTH_INVALID
    return depth


def make_code_observation(language: str = LANGUAGE) -> CodeObservation:
    return CodeObservation(
        images={c: np.zeros((360, 640, 3), np.uint8) for c in CAMERA_KEYS},
        state=np.zeros(16, np.float32),
        language=language,
        depth={c: _depth() for c in CAMERA_KEYS},
        intrinsics={c: intrinsics() for c in CAMERA_KEYS},
        camera_to_base={c: camera_to_base() for c in CAMERA_KEYS},
    )


def make_code_fixture(n_episodes: int = 2, n_steps: int = 3) -> Fixture:
    episodes = [
        EpisodeFixture(seed=1000 + e, language=LANGUAGE,
                       steps=[make_code_observation() for _ in range(n_steps)])
        for e in range(n_episodes)
    ]
    return Fixture(name="code-v1-test", policy_api=openarm_code_v1.POLICY_API, episodes=episodes)


def write_code_v1_npz(path: str | Path, n_steps: int = 1) -> None:
    """Write one code-v1 episode in the on-disk layout (images, depth, K, T, state, meta)."""
    steps = [make_code_observation() for _ in range(n_steps)]
    meta = {"name": "code-v1-test", "policy_api": openarm_code_v1.POLICY_API,
            "episodes": [{"seed": 0, "language": LANGUAGE, "n_steps": n_steps}]}
    arrays = {"meta": np.array(json.dumps(meta)),
              "ep0_state": np.stack([o.state for o in steps])}
    for c in CAMERA_KEYS:
        arrays[f"ep0_{c}"] = np.stack([o.images[c] for o in steps])
        arrays[f"ep0_{c}_depth"] = np.stack([o.depth[c] for o in steps])
        arrays[f"ep0_{c}_K"] = np.stack([o.intrinsics[c] for o in steps])
        arrays[f"ep0_{c}_T"] = np.stack([o.camera_to_base[c] for o in steps])
    np.savez_compressed(path, **arrays)
