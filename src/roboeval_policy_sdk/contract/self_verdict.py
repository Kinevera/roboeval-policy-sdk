"""A policy's optional self-verdict and episode report: checks and recording.

Both are claims the policy makes about itself. The contract runner records them on each
EpisodeResult, and nothing here ever produces a contract Verdict or changes PASS/FAIL. Every
function in this module catches the policy's exceptions and turns them into a status.
"""
from __future__ import annotations

import itertools
import json
import unicodedata

from roboeval_policy_sdk.contract.report import PolicyReportStatus, PolicyVerdictStatus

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
