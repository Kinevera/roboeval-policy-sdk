"""Unit tests for the self-verdict and episode-report checks (issue #2)."""
import json

import numpy as np
import pytest

from roboeval_policy_sdk import ChunkedPolicy, Policy, Verdict
from roboeval_policy_sdk.contract.report import (
    POLICY_REPORT_STATUSES,
    POLICY_VERDICT_STATUSES,
    EpisodeResult,
)
from roboeval_policy_sdk.contract.self_verdict import (
    REASON_LIMIT_CHARS,
    REPORT_LIMIT_BYTES,
    measure_report,
    normalize_verdict,
    sanitize_reason,
)


def test_episode_result_has_the_five_fields_with_absent_defaults():
    r = EpisodeResult(index=0, seed=1, steps_completed=0, verdict=None, error=None,
                      compute_seconds=0.0)
    assert (r.policy_verdict, r.policy_verdict_step, r.policy_verdict_status,
            r.policy_report_status, r.policy_report_bytes) == (None, None, "absent", "absent", None)


def test_status_vocabularies_are_exactly_the_issues():
    assert POLICY_VERDICT_STATUSES == ("ok", "absent", "malformed", "error")
    assert POLICY_REPORT_STATUSES == ("ok", "absent", "error", "not_json", "too_large")


def test_verdict_enum_still_has_exactly_eleven_members_and_no_status_is_a_verdict():
    assert len(Verdict) == 11
    values = {v.value for v in Verdict}
    assert values.isdisjoint(POLICY_VERDICT_STATUSES)
    assert values.isdisjoint(POLICY_REPORT_STATUSES)


def test_constants():
    assert REPORT_LIMIT_BYTES == 1_048_576
    assert REASON_LIMIT_CHARS == 512


# --- reason: strip control characters, then cut to 512 characters -----------------------------

def test_sanitize_reason_strips_control_characters():
    assert sanitize_reason("a\x00b\tc\nd\x7fe\x85f") == "abcdef"


def test_sanitize_reason_strips_lone_surrogates_and_line_separators():
    # Cs, Zl and Zp are stripped along with Cc.
    assert sanitize_reason("a\ud800b" + chr(0x2028) + "c" + chr(0x2029) + "d") == "abcd"


def test_sanitize_reason_keeps_printable_unicode():
    keep = "plac" + chr(0xE9) + " \U0001F600 " + chr(0x202E)  # chr(): no bidi char in source
    assert sanitize_reason(keep) == keep


def test_sanitize_reason_cuts_to_512_characters():
    # The cut counts characters, not bytes.
    assert sanitize_reason("x" * 600) == "x" * 512
    assert sanitize_reason("\U0001F600" * 600) == "\U0001F600" * 512  # characters, not bytes


def test_sanitize_reason_strips_before_it_cuts():
    # 511 x, ten newlines, then "yy": stripping first keeps 511 x and one y.
    assert sanitize_reason("x" * 511 + "\n" * 10 + "yy") == "x" * 511 + "y"


def test_sanitize_reason_returns_an_exact_str_and_never_calls_subclass_overrides():
    class Sneaky(str):
        def __str__(self):
            raise AssertionError("participant __str__ ran")

        def __iter__(self):
            raise AssertionError("participant __iter__ ran")

        def __format__(self, spec):
            raise AssertionError("participant __format__ ran")

    out = sanitize_reason(Sneaky("ok"))
    assert type(out) is str and out == "ok"


# --- verdict shape ----------------------------------------------------------------------------

@pytest.mark.parametrize("outcome", ["done", "failed"])
def test_normalize_verdict_accepts_the_two_outcomes(outcome):
    status, v = normalize_verdict({"outcome": outcome, "reason": "r\n"})
    assert status == "ok" and v == {"outcome": outcome, "reason": "r"}
    assert type(v["outcome"]) is str and type(v["reason"]) is str


def test_normalize_verdict_returns_a_new_dict():
    raw = {"outcome": "done", "reason": "r"}
    _, v = normalize_verdict(raw)
    raw["reason"] = "changed"
    assert v == {"outcome": "done", "reason": "r"}


class _ExplodingDict(dict):
    def __getitem__(self, key):
        raise RuntimeError("participant dict")


@pytest.mark.parametrize("value", [
    {"outcome": "success", "reason": "r"},          # wrong outcome
    {"outcome": "DONE", "reason": "r"},             # outcome is case-sensitive
    {"outcome": b"done", "reason": "r"},            # bytes, not str
    {"reason": "r"},                                # missing outcome
    {"outcome": "done"},                            # missing reason
    {"outcome": "done", "reason": 5},               # non-string reason
    {"outcome": "done", "reason": None},            # non-string reason
    {"outcome": "done", "reason": "r", "step": 3},  # extra key: the step is the runner's (A1)
    {},
    "done",
    ["done", "r"],
    ("done", "r"),
    7,
    _ExplodingDict(outcome="done", reason="r"),     # a raising mapping is malformed, never a crash
])
def test_normalize_verdict_refuses(value):
    assert normalize_verdict(value) == ("malformed", None)


# --- report measure: json.dumps(report, allow_nan=False) as UTF-8, inclusive 1 MiB -------------

def _report_of_size(n: int) -> dict:
    """A report whose measured JSON is exactly n bytes: '{"pad": "' + x*k + '"}' is k + 11."""
    r = {"pad": "x" * (n - 11)}
    assert len(json.dumps(r, allow_nan=False).encode("utf-8")) == n
    return r


def test_measure_report_boundary_is_inclusive():
    assert measure_report(_report_of_size(REPORT_LIMIT_BYTES)) == ("ok", REPORT_LIMIT_BYTES)


def test_measure_report_boundary_one_over_is_too_large():
    assert measure_report(_report_of_size(REPORT_LIMIT_BYTES + 1)) == (
        "too_large", REPORT_LIMIT_BYTES + 1)


def test_measure_report_counts_non_ascii_as_json_escapes():
    # The measure is json.dumps' default ensure_ascii=True: U+00E9 is 6 bytes, an astral char 12.
    assert measure_report({"pad": chr(0xE9)}) == ("ok", 17)
    assert measure_report({"pad": "\U0001F600"}) == ("ok", 23)


def test_measure_report_accepts_numpy_float64_a_float_subclass():
    assert measure_report({"x": np.float64(1.5)}) == ("ok", 10)


def test_measure_report_empty_dict():
    assert measure_report({}) == ("ok", 2)


_cycle: list = []
_cycle.append(_cycle)


@pytest.mark.parametrize("report", [
    {"x": float("nan")},
    {"x": float("inf")},
    {"x": np.float32(1.0)},
    {"x": object()},
    {"x": _cycle},
    {(1, 2): "tuple key"},
    ["a", "list"],        # a report must be a JSON object
    "a string",
    3,
])
def test_measure_report_refuses_non_json(report):
    assert measure_report(report) == ("not_json", None)


def test_measure_report_maps_an_encoder_recursion_error_to_not_json(monkeypatch):
    # How deep a report the JSON encoder accepts depends on the interpreter, so the mapping is
    # pinned by making the encoder refuse one call instead of building a deep literal.
    def refuse(*args, **kwargs):
        raise RecursionError("maximum recursion depth exceeded")

    monkeypatch.setattr(json, "dumps", refuse)
    assert measure_report({"x": 1}) == ("not_json", None)
    monkeypatch.undo()
    assert measure_report({"x": 1}) == ("ok", 8)


@pytest.mark.parametrize("cls", [Policy, ChunkedPolicy])
def test_policy_base_verdict_and_report_are_none(cls):
    p = cls()
    assert p.verdict() is None
    assert p.episode_report() is None
    p.reset(seed=1)
    assert p.verdict() is None and p.episode_report() is None


def test_normalize_verdict_stores_exact_str_copies():
    """A str subclass with overridden methods never reaches the record."""
    class V(str):
        def __eq__(self, other):
            return True

        __hash__ = str.__hash__

    status, v = normalize_verdict({"outcome": V("weird"), "reason": "r"})
    assert (status, v) == ("malformed", None)
    status, v = normalize_verdict({"outcome": V("done"), "reason": V("why")})
    assert status == "ok"
    assert type(v["outcome"]) is str and type(v["reason"]) is str
    assert v == {"outcome": "done", "reason": "why"}
