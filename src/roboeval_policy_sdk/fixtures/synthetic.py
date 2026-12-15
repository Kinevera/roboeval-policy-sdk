"""ABI-valid synthetic fixtures so `roboeval-sdk test` works before recorded fixtures ship.

Two variants, chosen by `policy_api`: `openarm-v1` (the default; random images and state) and
`openarm-code-v1` (the same plus a depth plane, intrinsics and camera-to-base transform per
camera). The code-v1 content is illustrative: it is valid under the contract but is not a
recording of any scene, so nobody should read geometry from it.
"""
from __future__ import annotations

import numpy as np

from roboeval_policy_sdk.abi import openarm_code_v1
from roboeval_policy_sdk.abi.openarm_v1 import CAMERA_KEYS, IMAGE_SHAPE, POLICY_API, STATE_DIM
from roboeval_policy_sdk.fixtures.format import EpisodeFixture, Fixture
from roboeval_policy_sdk.observation import CodeObservation, Observation

_LANGUAGE = "Pack one required item into the carton and leave it stable."
_CODE_LANGUAGE = "Pick up the red box and place it on the blue plate."
_BAND_ROWS = 16


def make_synthetic_fixture(n_episodes: int = 2, n_steps: int = 5, seed: int = 0,
                           policy_api: str = POLICY_API) -> Fixture:
    if policy_api == POLICY_API:
        return _make_v1(n_episodes, n_steps, seed)
    if policy_api == openarm_code_v1.POLICY_API:
        return _make_code_v1(n_episodes, n_steps, seed)
    raise ValueError(f"no synthetic fixture for Policy API {policy_api!r}")


def _make_v1(n_episodes: int, n_steps: int, seed: int) -> Fixture:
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


def _depth_plane(j: int) -> np.ndarray:
    """A tilted plane in front of camera `j`, with a band of invalid (no-return) rows."""
    shape = openarm_code_v1.DEPTH_SHAPE
    rows = (0.8 + 0.2 * j + 0.002 * np.arange(shape[0])).astype(np.float32)
    depth = np.array(np.broadcast_to(rows[:, None], shape), dtype=np.float32)
    depth[:_BAND_ROWS, :] = openarm_code_v1.DEPTH_INVALID
    return depth


def _intrinsics() -> np.ndarray:
    return np.array([[457.0, 0.0, 320.0], [0.0, 457.0, 180.0], [0.0, 0.0, 1.0]],
                    dtype=np.float64)


def _camera_to_base(j: int) -> np.ndarray:
    """OpenCV axes, looking along base +x (a proper rotation), offset per camera."""
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]
    t[:3, 3] = [0.2, 0.3 - 0.2 * j, 0.5]
    return t


def _make_code_v1(n_episodes: int, n_steps: int, seed: int) -> Fixture:
    rng = np.random.default_rng(seed)
    cams = openarm_code_v1.CAMERA_KEYS
    episodes = []
    for e in range(n_episodes):
        steps = []
        for _ in range(n_steps):
            images = {k: rng.integers(0, 256, IMAGE_SHAPE, dtype=np.uint8) for k in cams}
            state = rng.uniform(-0.5, 0.5, STATE_DIM).astype(np.float32)
            steps.append(CodeObservation(
                images=images,
                state=state,
                language=_CODE_LANGUAGE,
                depth={k: _depth_plane(j) for j, k in enumerate(cams)},
                intrinsics={k: _intrinsics() for k in cams},
                camera_to_base={k: _camera_to_base(j) for j, k in enumerate(cams)},
            ))
        episodes.append(
            EpisodeFixture(seed=seed * 1000 + e, language=_CODE_LANGUAGE, steps=steps))
    return Fixture(name=f"synthetic-code-v1-{seed}", policy_api=openarm_code_v1.POLICY_API,
                   episodes=episodes)
