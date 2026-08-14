import numpy as np
import pytest

from roboeval_policy_sdk import ChunkedPolicy, ContractViolation, Verdict, seed_everything


class TwoStepChunker(ChunkedPolicy):
    def __init__(self):
        self.calls = 0

    def predict_chunk(self, observation):
        self.calls += 1
        return np.full((2, 16), float(self.calls), dtype=np.float32)


def test_dispenses_one_action_per_predict_and_replans_when_empty():
    p = TwoStepChunker()
    p.reset()
    a1, a2, a3 = p.predict(None), p.predict(None), p.predict(None)
    assert p.calls == 2
    assert a1[0] == a2[0] == 1.0 and a3[0] == 2.0
    assert a1.shape == (16,) and a1.dtype == np.float32


def test_reset_clears_queue():
    p = TwoStepChunker()
    p.reset()
    p.predict(None)
    p.reset()
    assert p.predict(None)[0] == 2.0  # fresh chunk, not the stale queued action


def test_bad_chunk_shape_raises_wrong_shape():
    class Bad(ChunkedPolicy):
        def predict_chunk(self, observation):
            return np.zeros((2, 7), dtype=np.float32)
    p = Bad()
    p.reset()
    with pytest.raises(ContractViolation) as e:
        p.predict(None)
    assert e.value.verdict is Verdict.WRONG_SHAPE


def test_seed_everything_makes_numpy_reproducible():
    seed_everything(123)
    a = np.random.rand(3)
    seed_everything(123)
    assert np.allclose(a, np.random.rand(3))
