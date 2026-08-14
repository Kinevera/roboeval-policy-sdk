"""On-disk fixture format: one compressed .npz per fixture, no pickle."""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from roboeval_policy_sdk.abi.openarm_v1 import CAMERA_KEYS
from roboeval_policy_sdk.errors import ParticipantVisibleError
from roboeval_policy_sdk.observation import Observation


@dataclass
class EpisodeFixture:
    seed: int | None
    language: str
    steps: list[Observation]


@dataclass
class Fixture:
    name: str
    policy_api: str
    episodes: list[EpisodeFixture]


def save_fixture(fixture: Fixture, path: str | Path) -> None:
    arrays: dict[str, np.ndarray] = {}
    meta = {"name": fixture.name, "policy_api": fixture.policy_api, "episodes": []}
    for i, ep in enumerate(fixture.episodes):
        meta["episodes"].append(
            {"seed": ep.seed, "language": ep.language, "n_steps": len(ep.steps)})
        for cam in CAMERA_KEYS:
            arrays[f"ep{i}_{cam}"] = np.stack([o.images[cam] for o in ep.steps])
        arrays[f"ep{i}_state"] = np.stack([o.state for o in ep.steps])
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **arrays)


def load_fixture(path: str | Path) -> Fixture:
    # Corruption is a tool-level fault the participant must be able to read: truncation
    # (BadZipFile), an empty file (EOFError), a missing array (KeyError) and unparsable
    # metadata (JSONDecodeError) all become one typed message instead of a numpy traceback.
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"][()]))
            episodes = []
            for i, ep_meta in enumerate(meta["episodes"]):
                # Read each stored stack exactly once: NpzFile does not cache, so indexing it
                # per step would re-decompress the whole (T, ...) stack every step. The slices
                # are copied so no returned frame is a view pinning a full stack in memory.
                stacks = {cam: data[f"ep{i}_{cam}"] for cam in CAMERA_KEYS}
                states = data[f"ep{i}_state"]
                steps = [
                    Observation(
                        images={cam: stacks[cam][t].copy() for cam in CAMERA_KEYS},
                        state=states[t].copy(),
                        language=ep_meta["language"],
                    )
                    for t in range(ep_meta["n_steps"])
                ]
                episodes.append(EpisodeFixture(ep_meta["seed"], ep_meta["language"], steps))
        return Fixture(meta["name"], meta["policy_api"], episodes)
    except (OSError, EOFError, ValueError, KeyError, zipfile.BadZipFile,
            json.JSONDecodeError) as exc:
        detail = str(exc)
        # numpy's fallback for a file that is not an .npz is to re-read it as a pickle, and it
        # says so. Fixtures are pickle-free by contract, so repeating that advice would point
        # the participant at the one thing this loader must never do.
        if "allow_pickle" in detail or "pickle" in detail:
            detail = "not a valid .npz fixture archive"
        raise ParticipantVisibleError(f"unreadable fixture: {detail}") from exc
