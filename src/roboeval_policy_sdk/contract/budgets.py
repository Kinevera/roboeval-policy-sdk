"""Policy compute budgets (RoboEval monorepo ADR-0004). PROVISIONAL until the baseline
benchmark."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Budgets:
    load_seconds: float = 600.0
    first_predict_seconds: float = 30.0
    predict_seconds: float = 1.0
    episode_compute_seconds: float = 120.0


# Placeholder values, generous by design; replaced by frozen numbers measured
# against the official baseline on competition hardware before competition open.
PROVISIONAL_BUDGETS = Budgets()
