"""The contract runner records the optional self-verdict and episode report (issue #2)."""
import dataclasses
import time

import numpy as np
import pytest

from roboeval_policy_sdk import ChunkedPolicy, ContractViolation, Policy, Verdict
from roboeval_policy_sdk.contract.budgets import Budgets
from roboeval_policy_sdk.contract.runner import run_contract_test
from roboeval_policy_sdk.contract.self_verdict import REPORT_LIMIT_BYTES
from roboeval_policy_sdk.fixtures.synthetic import make_synthetic_fixture
from tests._codev1 import make_code_fixture

N_STEPS = 3
FX = make_synthetic_fixture(n_episodes=2, n_steps=N_STEPS, seed=0)
DONE = {"outcome": "done", "reason": "placed"}


class Plain:
    """Duck-typed (not a Policy subclass, per ADR-0002); counts predicts per episode."""

    def reset(self, seed=None):
        self.n = 0

    def predict(self, observation):
        self.n += 1
        return np.zeros(16, dtype=np.float32)


def _strip(report):
    """Episode results without the wall-clock field, for exact comparisons."""
    return [{k: v for k, v in dataclasses.asdict(e).items() if k != "compute_seconds"}
            for e in report.episodes]


def test_absent_methods_give_absent_statuses():
    assert not issubclass(Plain, Policy)
    report = run_contract_test(Plain, FX)
    assert report.passed
    for e in report.episodes:
        assert (e.policy_verdict, e.policy_verdict_step, e.policy_verdict_status,
                e.policy_report_status, e.policy_report_bytes) == (None, None, "absent", "absent", None)


def test_non_callable_attributes_are_absent():
    class P(Plain):
        verdict = "done"
        episode_report = 42

    e = run_contract_test(P, FX).episodes[0]
    assert (e.policy_verdict_status, e.policy_report_status) == ("absent", "absent")


def test_base_class_no_ops_are_indistinguishable_from_absent():
    class Sub(Policy):
        def reset(self, seed=None):
            self.n = 0

        def predict(self, observation):
            return np.zeros(16, dtype=np.float32)

    class Chunk(ChunkedPolicy):
        def predict_chunk(self, observation):
            return np.zeros((2, 16), dtype=np.float32)

    plain = _strip(run_contract_test(Plain, FX))
    assert plain == _strip(run_contract_test(Sub, FX)) == _strip(run_contract_test(Chunk, FX))


@pytest.mark.parametrize("k", range(N_STEPS))
def test_verdict_at_step_k_records_step_k(k):
    class P(Plain):
        def verdict(self):
            return dict(DONE) if self.n > k else None   # n counts predicts; index k is the (k+1)th

    report = run_contract_test(P, FX)
    assert report.passed
    for e in report.episodes:
        assert (e.policy_verdict_status, e.policy_verdict_step, e.policy_verdict) == ("ok", k, DONE)


def test_verdict_after_the_last_predict_is_kept():
    """verdict() also runs after the last predict (same call)."""
    class P(Plain):
        def verdict(self):
            return {"outcome": "failed", "reason": "late"} if self.n == N_STEPS else None

    e = run_contract_test(P, FX).episodes[0]
    assert (e.policy_verdict_status, e.policy_verdict_step) == ("ok", N_STEPS - 1)
    assert e.policy_verdict == {"outcome": "failed", "reason": "late"}


def test_first_verdict_wins():
    calls = []

    class P(Plain):
        def verdict(self):
            calls.append(self.n)
            if self.n == 2:
                return dict(DONE)
            if self.n == 3:
                return {"outcome": "failed", "reason": "changed my mind"}
            return None

    e = run_contract_test(P, FX).episodes[0]
    assert (e.policy_verdict_step, e.policy_verdict) == (1, DONE)
    # No further polling once the first non-None value arrived.
    assert calls == [1, 2, 1, 2]   # two episodes, polled after predicts 1 and 2 only


@pytest.mark.parametrize("bad", [
    {"outcome": "success", "reason": "r"}, {"reason": "r"}, {"outcome": "done"},
    {"outcome": "done", "reason": 5}, {"outcome": "done", "reason": "r", "step": 0}, "done",
])
def test_malformed_verdict_is_a_status(bad):
    class P(Plain):
        def verdict(self):
            return bad

    report = run_contract_test(P, FX)
    assert report.passed
    e = report.episodes[0]
    assert (e.verdict, e.policy_verdict_status, e.policy_verdict, e.policy_verdict_step) == (
        None, "malformed", None, None)


def test_malformed_first_value_is_final():
    """The first non-None value decides, as on the evaluator."""
    class P(Plain):
        def verdict(self):
            return "done" if self.n == 1 else dict(DONE)

    e = run_contract_test(P, FX).episodes[0]
    assert (e.policy_verdict_status, e.policy_verdict) == ("malformed", None)


@pytest.mark.parametrize("exc", [RuntimeError("verdict exploded"),
                                 ContractViolation(Verdict.WRONG_SHAPE, "not mine to raise")])
def test_raising_verdict_is_status_error_not_a_contract_verdict(exc):
    calls = []

    class P(Plain):
        def verdict(self):
            calls.append(self.n)
            raise exc

    report = run_contract_test(P, FX)
    assert report.passed
    for e in report.episodes:
        assert e.verdict is None and e.steps_completed == N_STEPS
        assert (e.policy_verdict_status, e.policy_verdict) == ("error", None)
    assert calls == [1, 1]   # polling stops after a raise


def test_raising_property_lookup_is_status_error():
    class P(Plain):
        @property
        def verdict(self):
            raise RuntimeError("property")

        @property
        def episode_report(self):
            raise RuntimeError("property")

    report = run_contract_test(P, FX)
    assert report.passed
    e = report.episodes[0]
    assert (e.policy_verdict_status, e.policy_report_status) == ("error", "error")


def test_raising_episode_report_is_status_error():
    class P(Plain):
        def episode_report(self):
            raise RuntimeError("report exploded")

    report = run_contract_test(P, FX)
    assert report.passed
    assert [(e.policy_report_status, e.policy_report_bytes) for e in report.episodes] == [
        ("error", None), ("error", None)]


def test_report_ok_records_bytes():
    class P(Plain):
        def episode_report(self):
            return {"steps": self.n}

    e = run_contract_test(P, FX).episodes[0]
    assert (e.policy_report_status, e.policy_report_bytes) == ("ok", len('{"steps": 3}'))


def test_report_returning_none_is_absent():
    class P(Plain):
        def episode_report(self):
            return None

    assert run_contract_test(P, FX).episodes[0].policy_report_status == "absent"


def test_report_one_byte_over_the_bound_is_too_large():
    class P(Plain):
        def __init__(self, size):
            self.size = size

        def episode_report(self):
            return {"pad": "x" * (self.size - 11)}

    ok = run_contract_test(lambda: P(REPORT_LIMIT_BYTES), FX)
    big = run_contract_test(lambda: P(REPORT_LIMIT_BYTES + 1), FX)
    assert (ok.episodes[0].policy_report_status, ok.episodes[0].policy_report_bytes) == (
        "ok", REPORT_LIMIT_BYTES)
    assert (big.episodes[0].policy_report_status, big.episodes[0].policy_report_bytes) == (
        "too_large", REPORT_LIMIT_BYTES + 1)
    assert ok.passed and big.passed


@pytest.mark.parametrize("bad", [{"x": float("nan")}, {"x": np.float32(1)}, {"x": object()},
                                 ["not", "an", "object"]])
def test_non_json_report_is_not_json(bad):
    class P(Plain):
        def episode_report(self):
            return bad

    report = run_contract_test(P, FX)
    assert report.passed
    assert (report.episodes[0].policy_report_status, report.episodes[0].policy_report_bytes) == (
        "not_json", None)


def _ends_on_bad_action(self, observation):
    return np.zeros(7, dtype=np.float32)


def _ends_on_raise(self, observation):
    raise RuntimeError("predict exploded")


def _ends_on_contract_violation(self, observation):
    raise ContractViolation(Verdict.NON_FINITE, "nan")


@pytest.mark.parametrize("predict, expected", [
    (_ends_on_bad_action, Verdict.WRONG_SHAPE),
    (_ends_on_raise, Verdict.POLICY_ERROR),
    (_ends_on_contract_violation, Verdict.NON_FINITE),
])
def test_report_is_requested_after_an_episode_verdict(predict, expected):
    """episode_report() is called after a contract violation, exactly once per episode."""
    calls = []

    class P(Plain):
        def episode_report(self):
            calls.append(True)
            return {"ended": True}

    P.predict = predict
    report = run_contract_test(P, FX)
    assert report.episodes[0].verdict is expected
    assert report.episodes[0].policy_report_status == "ok"
    assert len(calls) == len(FX.episodes)   # exactly once per episode


@pytest.mark.parametrize("exc, expected", [
    (RuntimeError("reset exploded"), Verdict.POLICY_ERROR),
    (ContractViolation(Verdict.WRONG_SHAPE, "reset violated"), Verdict.WRONG_SHAPE),
])
def test_report_is_requested_after_a_failed_reset(exc, expected):
    """A failed reset is an episode verdict too, whether it raises or violates the contract."""
    calls = []

    class P(Plain):
        def reset(self, seed=None):
            raise exc

        def episode_report(self):
            calls.append(True)
            return {}

    report = run_contract_test(P, FX)
    assert [e.verdict for e in report.episodes] == [expected] * 2
    assert [e.policy_report_status for e in report.episodes] == ["ok", "ok"]
    assert [e.policy_verdict_status for e in report.episodes] == ["absent", "absent"]
    assert len(calls) == 2


def test_report_is_not_requested_after_a_fixture_fault():
    """A harness fault propagates; the evaluator does not call the report after its own fault."""
    calls = []

    class P(Plain):
        def episode_report(self):
            calls.append(True)
            return {}

    bad = make_synthetic_fixture(n_episodes=1, n_steps=2, seed=0)
    bad.episodes[0].steps[0].images["front"] = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ContractViolation):
        run_contract_test(P, bad)
    assert calls == []


def test_verdict_in_the_step_that_ends_the_episode_is_kept():
    """predict returned and verdict() ran; its claim is recorded."""
    class P(Plain):
        def predict(self, observation):
            self.n += 1
            return np.zeros(7 if self.n == 2 else 16, dtype=np.float32)

        def verdict(self):
            return dict(DONE) if self.n == 2 else None

    e = run_contract_test(P, FX).episodes[0]
    assert e.verdict is Verdict.WRONG_SHAPE
    assert (e.policy_verdict_status, e.policy_verdict_step) == ("ok", 1)


TIGHT = Budgets(first_predict_seconds=0.1, predict_seconds=0.1)


def test_slow_verdict_counts_toward_the_predict_deadline():
    class Slow(Plain):
        def verdict(self):
            time.sleep(0.3)

    assert run_contract_test(Plain, FX, budgets=TIGHT).passed   # control: predict alone is fast
    e = run_contract_test(Slow, FX, budgets=TIGHT).episodes[0]
    assert e.verdict is Verdict.DEADLINE
    assert "step 0" in e.error


def test_verdict_is_not_timed_after_it_settled():
    """Once settled, verdict() is not called, so it costs nothing."""
    class SlowAfterDecision(Plain):
        def verdict(self):
            if self.n > 1:
                time.sleep(0.3)
            return dict(DONE)

    assert run_contract_test(SlowAfterDecision, FX, budgets=TIGHT).passed


def test_verdict_time_is_in_latency_and_compute():
    class P(Plain):
        def verdict(self):
            time.sleep(0.02)

    report = run_contract_test(P, FX)
    assert report.passed and len(report.latencies_ms) == 2 * N_STEPS
    assert min(report.latencies_ms) >= 20.0
    assert all(e.compute_seconds >= 0.02 * N_STEPS for e in report.episodes)


def test_slow_report_is_not_timed():
    class P(Plain):
        def episode_report(self):
            time.sleep(0.3)
            return {}

    report = run_contract_test(P, FX, budgets=Budgets(episode_compute_seconds=0.2))
    assert report.passed
    assert all(e.compute_seconds < 0.2 for e in report.episodes)


# --- PASS/FAIL identical with and without the methods -----------------------------------------

def _verdict_ok(self):
    return dict(DONE) if self.n >= 2 else None


def _verdict_malformed(self):
    return {"outcome": "won"}


def _verdict_raises(self):
    raise RuntimeError("x")


def _report_ok(self):
    return {"n": self.n}


def _report_raises(self):
    raise RuntimeError("x")


def _report_too_large(self):
    return {"pad": "x" * REPORT_LIMIT_BYTES}


def _report_not_json(self):
    return {"x": float("nan")}


METHOD_SETS = {
    "none": {},
    "ok": {"verdict": _verdict_ok, "episode_report": _report_ok},
    "malformed+too_large": {"verdict": _verdict_malformed, "episode_report": _report_too_large},
    "raising": {"verdict": _verdict_raises, "episode_report": _report_raises},
    "not_json": {"verdict": _verdict_ok, "episode_report": _report_not_json},
}


def _good_predict(self, observation):
    self.n += 1
    return np.zeros(16, dtype=np.float32)


def _bad_second_step(self, observation):
    self.n += 1
    return np.zeros(16 if self.n < 2 else 7, dtype=np.float32)


def _raising_predict(self, observation):
    self.n += 1
    raise RuntimeError("boom")


@pytest.mark.parametrize("predict", [_good_predict, _bad_second_step, _raising_predict])
@pytest.mark.parametrize("methods", list(METHOD_SETS))
def test_pass_fail_identical_with_and_without_methods(predict, methods):
    base = type("Base", (Plain,), {"predict": predict})
    with_methods = type("With", (base,), dict(METHOD_SETS[methods]))
    a, b = run_contract_test(base, FX), run_contract_test(with_methods, FX)
    assert a.passed == b.passed
    assert [(e.verdict, e.steps_completed) for e in a.episodes] == [
        (e.verdict, e.steps_completed) for e in b.episodes]


# --- parity: a plain and a chunked policy give identical results ------------------------------

def test_plain_and_chunked_policies_give_identical_results():
    def verdict(self):
        return {"outcome": "failed", "reason": "r\x00"} if self.n >= 2 else None

    def episode_report(self):
        return {"n": self.n}

    class PlainV(Plain):
        pass

    class ChunkV(ChunkedPolicy):
        def reset(self, seed=None):
            super().reset(seed)
            self.n = 0

        def predict(self, observation):
            self.n += 1
            return super().predict(observation)

        def predict_chunk(self, observation):
            return np.zeros((2, 16), dtype=np.float32)

    for cls in (PlainV, ChunkV):
        cls.verdict, cls.episode_report = verdict, episode_report
    a, b = run_contract_test(PlainV, FX), run_contract_test(ChunkV, FX)
    assert _strip(a) == _strip(b)
    assert a.episodes[0].policy_verdict == {"outcome": "failed", "reason": "r"}


# --- both Policy APIs: the timing rule, step k and parity -------------------------------------

API_FIXTURES = {
    "openarm-v1": FX,
    "openarm-code-v1": make_code_fixture(n_episodes=2, n_steps=N_STEPS),
}


@pytest.fixture(params=sorted(API_FIXTURES))
def api_fx(request):
    return API_FIXTURES[request.param]


def test_slow_verdict_counts_toward_the_deadline_on_both_policy_apis(api_fx):
    class Slow(Plain):
        def verdict(self):
            time.sleep(0.3)

    assert run_contract_test(Plain, api_fx, budgets=TIGHT).passed   # control
    e = run_contract_test(Slow, api_fx, budgets=TIGHT).episodes[0]
    assert e.verdict is Verdict.DEADLINE
    assert "step 0" in e.error


def test_verdict_at_step_k_on_both_policy_apis(api_fx):
    class P(Plain):
        def verdict(self):
            return dict(DONE) if self.n > 1 else None

    report = run_contract_test(P, api_fx)
    assert report.passed
    for e in report.episodes:
        assert (e.policy_verdict_status, e.policy_verdict_step, e.policy_verdict) == ("ok", 1, DONE)


def test_plain_and_chunked_parity_on_both_policy_apis(api_fx):
    def verdict(self):
        return {"outcome": "failed", "reason": "r\x00"} if self.n >= 2 else None

    def episode_report(self):
        return {"n": self.n}

    class PlainV(Plain):
        pass

    class ChunkV(ChunkedPolicy):
        def reset(self, seed=None):
            super().reset(seed)
            self.n = 0

        def predict(self, observation):
            self.n += 1
            return super().predict(observation)

        def predict_chunk(self, observation):
            return np.zeros((2, 16), dtype=np.float32)

    for cls in (PlainV, ChunkV):
        cls.verdict, cls.episode_report = verdict, episode_report
    a, b = run_contract_test(PlainV, api_fx), run_contract_test(ChunkV, api_fx)
    assert a.passed and _strip(a) == _strip(b)
    assert a.episodes[0].policy_verdict == {"outcome": "failed", "reason": "r"}
    assert a.episodes[0].policy_report_status == "ok"
