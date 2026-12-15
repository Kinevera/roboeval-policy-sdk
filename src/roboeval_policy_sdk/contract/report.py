"""Contract-test result types."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from roboeval_policy_sdk.errors import Verdict

#: Status of a policy's optional self-verdict on one episode. A claim, never a contract Verdict.
PolicyVerdictStatus = Literal["ok", "absent", "malformed", "error"]
#: Status of a policy's optional episode report on one episode.
PolicyReportStatus = Literal["ok", "absent", "error", "not_json", "too_large"]
POLICY_VERDICT_STATUSES: tuple[str, ...] = ("ok", "absent", "malformed", "error")
POLICY_REPORT_STATUSES: tuple[str, ...] = ("ok", "absent", "error", "not_json", "too_large")


@dataclass
class EpisodeResult:
    index: int
    seed: int | None
    steps_completed: int
    verdict: Verdict | None
    error: str | None
    compute_seconds: float
    # The policy's optional self-verdict and episode report: claims it makes about itself,
    # recorded for the participant and never used for PASS/FAIL (`ContractReport.passed`).
    policy_verdict: dict[str, str] | None = None     # {"outcome", "reason"}, reason sanitized
    policy_verdict_step: int | None = None           # 0-based predict index; the runner's, never the policy's
    policy_verdict_status: PolicyVerdictStatus = "absent"
    policy_report_status: PolicyReportStatus = "absent"
    policy_report_bytes: int | None = None           # measured size for "ok" and "too_large", else None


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
    # close() is teardown, so an Exception from it is ignored; a SystemExit from it is not.
    close_verdict: Verdict | None = None
    close_error: str | None = None

    @property
    def passed(self) -> bool:
        return (self.load_verdict is None and self.close_verdict is None
                and all(e.verdict is None for e in self.episodes))

    def latency_percentiles(self) -> dict[str, float]:
        if not self.latencies_ms:
            return {"p50": 0.0, "p95": 0.0, "max": 0.0}
        arr = np.asarray(self.latencies_ms)
        return {"p50": float(np.percentile(arr, 50)),
                "p95": float(np.percentile(arr, 95)),
                "max": float(arr.max())}
