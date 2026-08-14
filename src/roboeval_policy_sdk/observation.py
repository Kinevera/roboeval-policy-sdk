"""The canonical observation container for the openarm-v1 Policy API."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Observation:
    """One canonical observation: camera images, proprioceptive state, task instruction."""

    images: dict[str, np.ndarray]
    state: np.ndarray
    language: str
