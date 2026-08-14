"""Contract-test result types."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from roboeval_policy_sdk.errors import Verdict


@dataclass
class EpisodeResult:
    index: int
    seed: int | None
    steps_completed: int
    verdict: Verdict | None
    error: str | None
    compute_seconds: float


@dataclass
class ContractReport:
    load_seconds: float
    load_verdict: Verdict | None
    # Why load failed, when it did: a traceback for a raising factory, a message for a
    # load timeout or a policy that does not satisfy the entrypoint contract.
    load_error: str | None = None
    episodes: list[EpisodeResult] = field(default_factory=list)
    latencies_ms: list[float] = field(default_factory=list)
    peak_rss_mb: float = 0.0

    @property
    def passed(self) -> bool:
        return self.load_verdict is None and all(e.verdict is None for e in self.episodes)

    def latency_percentiles(self) -> dict[str, float]:
        if not self.latencies_ms:
            return {"p50": 0.0, "p95": 0.0, "max": 0.0}
        arr = np.asarray(self.latencies_ms)
        return {"p50": float(np.percentile(arr, 50)),
                "p95": float(np.percentile(arr, 95)),
                "max": float(arr.max())}
