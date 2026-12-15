"""The canonical observation containers for the openarm-v1 and openarm-code-v1 Policy APIs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Observation:
    """One canonical observation: camera images, proprioceptive state, task instruction."""

    images: dict[str, np.ndarray]
    state: np.ndarray
    language: str


@dataclass
class CodeObservation:
    """One observation: the openarm-v1 fields plus depth and camera calibration.

    The first three fields have the same names and order as ``Observation``.
    Every dict is keyed by camera name.
    """

    images: dict[str, np.ndarray]
    state: np.ndarray
    language: str
    depth: dict[str, np.ndarray]
    intrinsics: dict[str, np.ndarray]
    camera_to_base: dict[str, np.ndarray]
