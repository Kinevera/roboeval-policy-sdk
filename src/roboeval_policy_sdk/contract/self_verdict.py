"""A policy's optional self-verdict and episode report: checks and recording.

Both are claims the policy makes about itself. The contract runner records them on each
EpisodeResult, and nothing here ever produces a contract Verdict or changes PASS/FAIL. Every
function in this module catches the policy's exceptions and turns them into a status. The one
thing it re-raises is a `SystemExit` from `VerdictProbe` (recorded as "error" first): that is
the runner's to attribute, and the public helpers here never hide an exit request.
"""
from __future__ import annotations

import itertools
import json
import unicodedata

from roboeval_policy_sdk.contract.report import (
    EpisodeResult,
    PolicyReportStatus,
    PolicyVerdictStatus,
)

#: Inclusive bound on an episode report: at most this many bytes of
#: json.dumps(report, allow_nan=False) encoded as UTF-8.
REPORT_LIMIT_BYTES = 1_048_576
#: A verdict's reason keeps at most this many characters, after control characters are removed.
REASON_LIMIT_CHARS = 512
VERDICT_OUTCOMES = ("done", "failed")
# Control characters (Cc), lone surrogates (Cs: cannot be encoded as UTF-8) and the line and
# paragraph separators (Zl, Zp: line breaks to str.splitlines).
_STRIPPED_CATEGORIES = frozenset({"Cc", "Cs", "Zl", "Zp"})


def sanitize_reason(reason: str) -> str:
    """Remove control characters, then keep the first 512 characters."""
    # str.__str__ makes an exact str copy without running a subclass's own methods.
    kept = (c for c in str.__str__(reason)
            if unicodedata.category(c) not in _STRIPPED_CATEGORIES)
    return "".join(itertools.islice(kept, REASON_LIMIT_CHARS))


def normalize_verdict(value: object) -> tuple[PolicyVerdictStatus, dict[str, str] | None]:
    """("ok", a new {"outcome", "reason"} dict) for a well-formed verdict, else ("malformed", None)."""
    try:
        if not isinstance(value, dict) or len(value) != 2 or set(value) != {"outcome", "reason"}:
            return "malformed", None
        outcome, reason = value["outcome"], value["reason"]
        if not isinstance(outcome, str) or not isinstance(reason, str):
            return "malformed", None
        outcome = str.__str__(outcome)
        if outcome not in VERDICT_OUTCOMES:
            return "malformed", None
        return "ok", {"outcome": outcome, "reason": sanitize_reason(reason)}
    except Exception:  # noqa: BLE001 - a mapping whose own methods raise is still just malformed
        return "malformed", None


def measure_report(report: object) -> tuple[PolicyReportStatus, int | None]:
    """Status and size in bytes of a non-None report; the size only when it serialises."""
    if not isinstance(report, dict):
        return "not_json", None
    try:
        size = len(json.dumps(report, allow_nan=False).encode("utf-8"))
    except Exception:  # noqa: BLE001 - TypeError, ValueError (NaN, cycles), RecursionError, ...
        return "not_json", None
    return ("too_large" if size > REPORT_LIMIT_BYTES else "ok"), size


def call_episode_report(policy: object) -> tuple[PolicyReportStatus, int | None]:
    """Call the policy's optional episode_report() once and classify the result. Never raises an Exception."""
    try:
        fn = getattr(policy, "episode_report", None)  # a raising property is the policy's error
    except Exception:  # noqa: BLE001
        return "error", None
    if not callable(fn):
        return "absent", None
    try:
        report = fn()
    except Exception:  # noqa: BLE001 - a raising report is recorded, never a contract verdict
        return "error", None
    if report is None:
        return "absent", None
    return measure_report(report)


class VerdictProbe:
    """One episode's self-verdict: polled after each predict, final at the first non-None value.

    Found by attribute, never by base class (ADR-0002), so plain and chunked policies, and
    subclasses of the optional Policy base, are treated the same.
    """

    def __init__(self, policy: object) -> None:
        self._policy = policy
        self._settled = False
        self.status: PolicyVerdictStatus = "absent"
        self.verdict: dict[str, str] | None = None
        self.step: int | None = None

    def poll(self, step: int) -> None:
        """Call verdict() once after predict `step`, unless already settled.

        Never raises an Exception. A SystemExit (from the call, the lookup, or participant code
        run while checking the value) is recorded as status "error" and re-raised for the runner.
        """
        try:
            self._poll(step)
        except SystemExit:
            self._settle("error")
            raise

    def _poll(self, step: int) -> None:
        if self._settled:
            return
        try:
            fn = getattr(self._policy, "verdict", None)
        except Exception:  # noqa: BLE001
            self._settle("error")
            return
        if not callable(fn):
            self._settle("absent")
            return
        try:
            value = fn()
        except Exception:  # noqa: BLE001 - recorded, never a contract verdict
            self._settle("error")
            return
        if value is None:
            return
        status, verdict = normalize_verdict(value)
        self._settle(status, verdict, step if verdict is not None else None)

    def _settle(self, status: PolicyVerdictStatus, verdict: dict[str, str] | None = None,
                step: int | None = None) -> None:
        self._settled = True
        self.status, self.verdict, self.step = status, verdict, step

    def finish(self, result: EpisodeResult) -> EpisodeResult:
        """Record the self-verdict on `result`, then request the episode report (untimed).

        A SystemExit from the report is recorded as status "error" and re-raised for the runner.
        """
        result.policy_verdict = self.verdict
        result.policy_verdict_step = self.step
        result.policy_verdict_status = self.status
        try:
            result.policy_report_status, result.policy_report_bytes = call_episode_report(self._policy)
        except SystemExit:
            result.policy_report_status, result.policy_report_bytes = "error", None
            raise
        return result
