"""Optional helpers for implementing the Policy contract."""
from __future__ import annotations

import random
from collections import deque

import numpy as np

from roboeval_policy_sdk.abi.openarm_v1 import ACTION_DIM
from roboeval_policy_sdk.errors import ContractViolation, Verdict


class ChunkedPolicy:
    """Base class for chunk-emitting models (e.g. GR00T-style action heads).

    Subclasses implement predict_chunk() returning (T, 16) float; the base
    class dispenses one action per predict() call and refills when the queue
    empties. Subclasses overriding reset() should call super().reset().
    """

    def reset(self) -> None:
        self._action_queue: deque = deque()

    def predict(self, observation) -> np.ndarray:
        queue = getattr(self, "_action_queue", None)
        if queue is None:
            queue = self._action_queue = deque()
        if not queue:
            chunk = np.asarray(self.predict_chunk(observation))
            if chunk.ndim != 2 or chunk.shape[0] == 0 or chunk.shape[1] != ACTION_DIM:
                raise ContractViolation(
                    Verdict.WRONG_SHAPE,
                    f"predict_chunk must return (T, {ACTION_DIM}) with T >= 1, "
                    f"got {chunk.shape}")
            if not np.issubdtype(chunk.dtype, np.floating):
                raise ContractViolation(
                    Verdict.WRONG_DTYPE,
                    f"predict_chunk must return a floating-point array, got dtype {chunk.dtype}")
            # np.array (not asarray) copies: a subclass that reuses its output buffer must not
            # be able to mutate actions already queued.
            queue.extend(np.array(chunk, dtype=np.float32))
        return queue.popleft()

    def predict_chunk(self, observation) -> np.ndarray:
        raise NotImplementedError("ChunkedPolicy subclasses must implement predict_chunk()")


def seed_everything(seed: int) -> None:
    """Best-effort seeding of random, numpy, and torch (when installed)."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass
