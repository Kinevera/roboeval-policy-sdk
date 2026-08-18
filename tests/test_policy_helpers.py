import numpy as np
import pytest

from roboeval_policy_sdk import ChunkedPolicy, ContractViolation, Policy, Verdict, seed_everything
from roboeval_policy_sdk.contract.runner import run_contract_test
from roboeval_policy_sdk.fixtures.synthetic import make_synthetic_fixture

FX = make_synthetic_fixture(n_episodes=1, n_steps=2, seed=0)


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


def test_empty_chunk_raises_wrong_shape():
    class Empty(ChunkedPolicy):
        def predict_chunk(self, observation):
            return np.zeros((0, 16), dtype=np.float32)
    p = Empty()
    p.reset()
    with pytest.raises(ContractViolation) as e:
        p.predict(None)
    assert e.value.verdict is Verdict.WRONG_SHAPE


def test_int_dtype_chunk_raises_wrong_dtype():
    class IntChunker(ChunkedPolicy):
        def predict_chunk(self, observation):
            return np.zeros((2, 16), dtype=np.int64)
    p = IntChunker()
    p.reset()
    with pytest.raises(ContractViolation) as e:
        p.predict(None)
    assert e.value.verdict is Verdict.WRONG_DTYPE


def test_queued_actions_are_copies_of_a_reused_chunk_buffer():
    class BufferReuser(ChunkedPolicy):
        def __init__(self):
            self.buf = np.ones((2, 16), dtype=np.float32)

        def predict_chunk(self, observation):
            return self.buf

    p = BufferReuser()
    p.reset()
    first = p.predict(None)
    p.buf[:] = 9.0  # the model overwriting its own buffer must not rewrite queued actions
    assert first[0] == 1.0
    assert p.predict(None)[0] == 1.0


def test_predict_without_reset_uses_lazy_queue():
    p = TwoStepChunker()
    assert p.predict(None)[0] == 1.0
    assert p.calls == 1


def test_policy_base_is_exported_and_optional():
    """Duck typing stays the contract: nothing checks isinstance of the base."""
    class DuckTyped:
        def reset(self, seed=None):
            pass

        def predict(self, observation):
            return np.zeros(16, dtype=np.float32)

    assert not issubclass(DuckTyped, Policy)
    assert run_contract_test(DuckTyped, FX).passed


def test_policy_base_defaults():
    p = Policy()
    assert p.reset() is None
    assert p.reset(seed=3) is None
    assert p.close() is None
    assert p.close() is None  # close() must stay idempotent
    with pytest.raises(NotImplementedError):
        p.predict(FX.episodes[0].steps[0])


def test_policy_subclass_passes_contract_test():
    class P(Policy):
        def predict(self, observation):
            return np.zeros(16, dtype=np.float32)

    assert run_contract_test(P, FX).passed


def test_chunked_policy_is_a_policy():
    assert issubclass(ChunkedPolicy, Policy)
    p = TwoStepChunker()
    p.reset(seed=1)  # the harness passes a seed; the queue reset must accept it
    assert p.predict(None)[0] == 1.0


def test_seed_everything_makes_numpy_reproducible():
    seed_everything(123)
    a = np.random.rand(3)
    seed_everything(123)
    assert np.allclose(a, np.random.rand(3))
