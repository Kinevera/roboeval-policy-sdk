import numpy as np

from roboeval_policy_sdk import Verdict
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
