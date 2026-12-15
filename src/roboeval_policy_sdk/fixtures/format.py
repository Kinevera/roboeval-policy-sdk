"""On-disk fixture format: one compressed .npz per fixture, no pickle.

See docs/fixture-format.md.
"""
from __future__ import annotations

import importlib
import json
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from roboeval_policy_sdk.abi import openarm_code_v1
from roboeval_policy_sdk.abi.openarm_v1 import CAMERA_KEYS
from roboeval_policy_sdk.errors import ParticipantVisibleError
from roboeval_policy_sdk.observation import CodeObservation, Observation

# openarm-code-v1 per-camera members: (CodeObservation field, member-name suffix).
_CODE_MEMBERS = (("depth", "depth"), ("intrinsics", "K"), ("camera_to_base", "T"))


def _decompression_errors(import_module=importlib.import_module) -> tuple[type[Exception], ...]:
    """Error types of the optional decompressors zipfile may use, for the ones that exist.

    lzma can be missing from a build, and the Zstandard module exists only on Python 3.14 and
    later; neither error derives from an error type caught elsewhere. ``import_module`` is a
    parameter so a test can stand in for an interpreter that has or lacks them.
    """
    errors: list[type[Exception]] = []
    for module, name in (("lzma", "LZMAError"), ("compression.zstd", "ZstdError")):
        try:
            errors.append(getattr(import_module(module), name))
        except ImportError:
            continue
    return tuple(errors)


_DECOMPRESSION_ERRORS = _decompression_errors()


def _is_code_v1(policy_api: object) -> bool:
    # A direct comparison, not the registry: an unknown policy_api must keep loading as
    # Observation steps, as 0.1.0 did, and this module never imports abi.registry.
    return policy_api == openarm_code_v1.POLICY_API


@dataclass
class EpisodeFixture:
    seed: int | None
    language: str
    steps: list[Observation | CodeObservation]


@dataclass
class Fixture:
    name: str
    policy_api: str
    episodes: list[EpisodeFixture]


def save_fixture(fixture: Fixture, path: str | Path) -> None:
    code = _is_code_v1(fixture.policy_api)
    if code:
        for ep in fixture.episodes:
            for obs in ep.steps:
                if type(obs) is not CodeObservation:
                    raise TypeError(
                        "an openarm-code-v1 fixture must hold CodeObservation steps, "
                        f"got {type(obs).__name__}")
    arrays: dict[str, np.ndarray] = {}
    meta = {"name": fixture.name, "policy_api": fixture.policy_api, "episodes": []}
    for i, ep in enumerate(fixture.episodes):
        meta["episodes"].append(
            {"seed": ep.seed, "language": ep.language, "n_steps": len(ep.steps)})
        for cam in CAMERA_KEYS:
            arrays[f"ep{i}_{cam}"] = np.stack([o.images[cam] for o in ep.steps])
        arrays[f"ep{i}_state"] = np.stack([o.state for o in ep.steps])
        if code:
            for cam in CAMERA_KEYS:
                for field, suffix in _CODE_MEMBERS:
                    arrays[f"ep{i}_{cam}_{suffix}"] = np.stack(
                        [getattr(o, field)[cam] for o in ep.steps])
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **arrays)


def _read_stack(data, key: str, n_steps: int) -> np.ndarray:
    """One stored member, read once; its leading axis must be the episode's step count."""
    arr = data[key]
    held = arr.shape[0] if arr.ndim else 0
    if held != n_steps:
        raise ValueError(f"{key} holds {held} steps, meta says {n_steps}")
    return arr


def load_fixture(path: str | Path) -> Fixture:
    # Corruption is a tool-level fault the participant must be able to read: truncation
    # (BadZipFile), an empty file (EOFError), a missing array (KeyError) and unparsable
    # metadata (JSONDecodeError) all become one typed message instead of a numpy traceback.
    # So do the faults of reading one member: a corrupt deflate stream (zlib.error), a
    # compression method zipfile does not support (NotImplementedError) and an encrypted member
    # (RuntimeError, zipfile's only signal for it), and a corrupt LZMA or Zstandard member
    # (their own error types, see _decompression_errors). bzip2 errors are OSError.
    try:
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"][()]))
            episodes = []
            for i, ep_meta in enumerate(meta["episodes"]):
                # Read each stored stack exactly once: NpzFile does not cache, so indexing it
                # per step would re-decompress the whole (T, ...) stack every step. The slices
                # are copied so no returned frame is a view pinning a full stack in memory.
                n_steps = ep_meta["n_steps"]
                if type(n_steps) is not int or n_steps < 0:
                    raise ValueError(f"episode {i} n_steps must be an integer >= 0, "
                                     f"got {n_steps!r}")
                stacks = {cam: _read_stack(data, f"ep{i}_{cam}", n_steps) for cam in CAMERA_KEYS}
                states = _read_stack(data, f"ep{i}_state", n_steps)
                code_stacks = {
                    field: {cam: _read_stack(data, f"ep{i}_{cam}_{suffix}", n_steps)
                            for cam in CAMERA_KEYS}
                    for field, suffix in _CODE_MEMBERS
                } if _is_code_v1(meta["policy_api"]) else None
                steps: list[Observation | CodeObservation] = []
                for t in range(n_steps):
                    images = {cam: stacks[cam][t].copy() for cam in CAMERA_KEYS}
                    if code_stacks is None:
                        steps.append(Observation(
                            images=images, state=states[t].copy(), language=ep_meta["language"]))
                    else:
                        steps.append(CodeObservation(
                            images=images, state=states[t].copy(), language=ep_meta["language"],
                            **{field: {cam: code_stacks[field][cam][t].copy()
                                       for cam in CAMERA_KEYS}
                               for field, _ in _CODE_MEMBERS}))
                episodes.append(EpisodeFixture(ep_meta["seed"], ep_meta["language"], steps))
        return Fixture(meta["name"], meta["policy_api"], episodes)
    except (OSError, EOFError, ValueError, KeyError, TypeError, IndexError,
            zipfile.BadZipFile, json.JSONDecodeError, zlib.error, NotImplementedError,
            RuntimeError, *_DECOMPRESSION_ERRORS) as exc:
        detail = str(exc)
        # numpy's fallback for a file that is not an .npz is to re-read it as a pickle, and it
        # says so. Fixtures are pickle-free by contract, so repeating that advice would point
        # the participant at the one thing this loader must never do.
        if "allow_pickle" in detail or "pickle" in detail:
            detail = "not a valid .npz fixture archive"
        raise ParticipantVisibleError(f"unreadable fixture: {detail}") from exc
