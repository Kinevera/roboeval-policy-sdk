import numpy as np
import pytest

from roboeval_policy_sdk import ContractViolation, Verdict
from roboeval_policy_sdk.contract import runner as runner_module
from roboeval_policy_sdk.contract.budgets import Budgets
from roboeval_policy_sdk.contract.runner import run_contract_test
from roboeval_policy_sdk.fixtures.synthetic import make_synthetic_fixture

FX = make_synthetic_fixture(n_episodes=2, n_steps=3, seed=0)


class GoodPolicy:
    def __init__(self):
        self.seeds = []

    def reset(self, seed=None):
        self.seeds.append(seed)

    def predict(self, observation):
        return np.zeros(16, dtype=np.float32)


def test_good_policy_passes_and_seeds_flow():
    p = GoodPolicy()
    report = run_contract_test(lambda: p, FX)
    assert report.passed and report.load_verdict is None
    assert len(report.episodes) == 2
    assert all(e.verdict is None and e.steps_completed == 3 for e in report.episodes)
    assert p.seeds == [ep.seed for ep in FX.episodes]
    assert len(report.latencies_ms) == 6
    assert report.latency_percentiles()["max"] >= report.latency_percentiles()["p50"]


def test_bad_action_ends_episode_with_verdict_but_later_episodes_run():
    class BadFirstEpisode(GoodPolicy):
        def predict(self, observation):
            if len(self.seeds) == 1:
                return np.zeros(7, dtype=np.float32)
            return np.zeros(16, dtype=np.float32)

    report = run_contract_test(lambda: BadFirstEpisode(), FX)
    assert not report.passed
    assert report.episodes[0].verdict is Verdict.WRONG_SHAPE
    assert report.episodes[1].verdict is None


def test_policy_exception_is_policy_error_with_trace():
    class Boom(GoodPolicy):
        def predict(self, observation):
            raise RuntimeError("model exploded")

    report = run_contract_test(lambda: Boom(), FX)
    assert report.episodes[0].verdict is Verdict.POLICY_ERROR
    assert "model exploded" in report.episodes[0].error


def test_deadline_miss_is_deadline_verdict():
    import time

    class Slow(GoodPolicy):
        def predict(self, observation):
            time.sleep(0.05)
            return np.zeros(16, dtype=np.float32)

    tight = Budgets(predict_seconds=0.001, first_predict_seconds=0.001)
    report = run_contract_test(lambda: Slow(), FX, budgets=tight)
    assert report.episodes[0].verdict is Verdict.DEADLINE


def test_close_called_when_present():
    closed = []

    class Closable(GoodPolicy):
        def close(self):
            closed.append(True)

    run_contract_test(lambda: Closable(), FX)
    assert closed == [True]


def test_factory_exception_is_load_policy_error():
    def boom():
        raise RuntimeError("factory exploded")

    report = run_contract_test(boom, FX)
    assert report.load_verdict is Verdict.POLICY_ERROR
    assert "factory exploded" in report.load_error
    assert report.episodes == []
    assert not report.passed


def test_factory_contract_violation_is_its_typed_load_verdict():
    """instantiate_policy's BAD_ENTRYPOINT must not be flattened into a policy_error crash."""
    def factory():
        raise ContractViolation(
            Verdict.BAD_ENTRYPOINT, "entrypoint returned None instead of a policy")

    report = run_contract_test(factory, FX)
    assert report.load_verdict is Verdict.BAD_ENTRYPOINT
    assert "entrypoint returned None instead of a policy" in report.load_error
    assert report.episodes == []
    assert not report.passed


def test_policy_without_reset_is_bad_entrypoint():
    class NoReset:
        def predict(self, observation):
            return np.zeros(16, dtype=np.float32)

    report = run_contract_test(lambda: NoReset(), FX)
    assert report.load_verdict is Verdict.BAD_ENTRYPOINT
    assert "reset" in report.load_error
    assert report.episodes == []


def test_policy_without_predict_is_bad_entrypoint():
    """Both halves of the shape check reach a direct run_contract_test caller, not just reset()."""
    class NoPredict:
        def reset(self, seed=None):
            pass

    report = run_contract_test(lambda: NoPredict(), FX)
    assert report.load_verdict is Verdict.BAD_ENTRYPOINT
    assert "predict" in report.load_error
    assert report.episodes == []


def test_reset_exception_is_episode_policy_error():
    class BadReset(GoodPolicy):
        def reset(self, seed=None):
            super().reset(seed)
            raise RuntimeError("reset exploded")

    report = run_contract_test(lambda: BadReset(), FX)
    assert len(report.episodes) == 2
    assert report.episodes[0].verdict is Verdict.POLICY_ERROR
    assert "reset exploded" in report.episodes[0].error
    assert report.episodes[0].steps_completed == 0


def test_load_timeout_runs_no_episodes_but_still_tears_down():
    closed = []

    class Closable(GoodPolicy):
        def close(self):
            closed.append(True)

    report = run_contract_test(lambda: Closable(), FX, budgets=Budgets(load_seconds=0.0))
    assert report.load_verdict is Verdict.LOAD_TIMEOUT
    assert report.episodes == []
    assert closed == [True]
    if runner_module.resource is not None:
        assert report.peak_rss_mb > 0.0


def test_malformed_fixture_propagates_out_and_never_reaches_the_policy():
    closed = []

    class Counting(GoodPolicy):
        def __init__(self):
            super().__init__()
            self.calls = 0

        def predict(self, observation):
            self.calls += 1
            return np.zeros(16, dtype=np.float32)

        def close(self):
            closed.append(True)

    bad = make_synthetic_fixture(n_episodes=1, n_steps=2, seed=0)
    bad.episodes[0].steps[0].images["front"] = np.zeros((2, 2, 3), dtype=np.uint8)
    p = Counting()
    with pytest.raises(ContractViolation) as exc:
        run_contract_test(lambda: p, bad)
    # A fixture defect is the harness's fault: it is never an episode verdict, the
    # policy is never asked to predict on it, and teardown still runs.
    assert exc.value.verdict is Verdict.WRONG_SHAPE
    assert p.calls == 0
    assert closed == [True]


def test_non_array_fixture_image_also_propagates_out():
    """Still a harness fault, but a typed one: a fixture defect never reads as a crash."""
    bad = make_synthetic_fixture(n_episodes=1, n_steps=1, seed=0)
    bad.episodes[0].steps[0].images["front"] = [[0, 0, 0]]
    with pytest.raises(ContractViolation) as exc:
        run_contract_test(lambda: GoodPolicy(), bad)
    assert exc.value.verdict is Verdict.BAD_OBSERVATION


def test_ragged_action_is_an_episode_verdict_not_a_propagating_error():
    """np.asarray on a ragged list raises; that must not be misattributed to the harness."""
    class Ragged(GoodPolicy):
        def predict(self, observation):
            return [[0.0, 0.0], [0.0]]

    report = run_contract_test(lambda: Ragged(), FX)
    assert report.episodes[0].verdict is Verdict.WRONG_SHAPE
    assert report.episodes[0].steps_completed == 0
    assert not report.passed


def test_contract_violation_from_predict_is_a_typed_verdict_not_policy_error():
    from roboeval_policy_sdk import ChunkedPolicy

    class BadChunk(ChunkedPolicy):
        def predict_chunk(self, observation):
            return np.zeros((4, 7), dtype=np.float32)

    report = run_contract_test(BadChunk, FX)
    assert report.episodes[0].verdict is Verdict.WRONG_SHAPE
    assert "predict_chunk" in report.episodes[0].error


def test_peak_rss_is_zero_without_the_resource_module(monkeypatch):
    monkeypatch.setattr(runner_module, "resource", None)
    report = run_contract_test(lambda: GoodPolicy(), FX)
    assert report.passed
    assert report.peak_rss_mb == 0.0


@pytest.mark.skipif(runner_module.resource is None, reason="platform has no resource module")
def test_peak_rss_reads_ru_maxrss_as_bytes_on_macos(monkeypatch):
    linux_mb = run_contract_test(lambda: GoodPolicy(), FX).peak_rss_mb
    monkeypatch.setattr(runner_module.sys, "platform", "darwin")
    darwin_mb = run_contract_test(lambda: GoodPolicy(), FX).peak_rss_mb
    assert linux_mb > 0.0
    assert darwin_mb == pytest.approx(linux_mb / 1024.0, rel=0.05)


def test_episode_compute_budget_exceeded():
    import time

    class Slowish(GoodPolicy):
        def predict(self, observation):
            time.sleep(0.02)
            return np.zeros(16, dtype=np.float32)

    budgets = Budgets(episode_compute_seconds=0.05)
    report = run_contract_test(lambda: Slowish(), FX, budgets=budgets)
    first = report.episodes[0]
    assert first.verdict is Verdict.BUDGET_EXCEEDED
    assert first.compute_seconds > 0.05
    assert 0 < first.steps_completed < 3
    assert report.episodes[1].verdict is Verdict.BUDGET_EXCEEDED
