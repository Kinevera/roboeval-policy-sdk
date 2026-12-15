"""Optional helpers for implementing the Policy contract."""
from __future__ import annotations

import random
from collections import deque

import numpy as np

from roboeval_policy_sdk.abi.openarm_v1 import ACTION_DIM
from roboeval_policy_sdk.errors import ContractViolation, Verdict
from roboeval_policy_sdk.observation import Observation


# A plain class, not an ABC: `abstractmethod` would make the base read as mandatory, and duck
# typing — not `isinstance` — is the contract; a metaclass is one more thing to collide with a
# participant's own model base.
class Policy:
    """Optional base class for the openarm-v1 Policy API.

    Subclassing is not required — any object with callable reset() and predict() satisfies
    the contract, and the harness binds constructor arguments by name — but the base gives
    IDE and type-checker support, no-op reset()/close(), and a predict() that fails loudly
    until overridden.
    """

    def reset(self, seed: int | None = None) -> None:
        """Start a new episode. Called once per episode before the first predict()."""

    def predict(self, observation: Observation) -> np.ndarray:
        """Return one float32[16] absolute joint target for one canonical observation."""
        raise NotImplementedError("Policy subclasses must implement predict()")

    def close(self) -> None:
        """Release resources. Optional; must be idempotent."""

    def verdict(self) -> dict | None:
        """Optional self-verdict: None until the policy has decided, then a new
        {"outcome": "done" | "failed", "reason": str} dict, with no step (the harness stamps its own).

        Called after predict() until it first returns something other than None, and timed together
        with predict(), so keep it cheap; it should never raise. A claim, never used for scoring.
        """
        return None

    def episode_report(self) -> dict | None:
        """Optional JSON-serialisable summary of the episode (allow_nan=False), at most 1 MiB as
        json.dumps(report, allow_nan=False) in UTF-8. Called once at the end of each episode, also
        after an episode verdict. A claim, never used for scoring.
        """
        return None


class ChunkedPolicy(Policy):
    """Base class for chunk-emitting models (e.g. GR00T-style action heads).

    Subclasses implement predict_chunk() returning (T, 16) float; the base
    class dispenses one action per predict() call and refills when the queue
    empties. Subclasses overriding reset() should call super().reset(seed).
    """

    def reset(self, seed: int | None = None) -> None:
        super().reset(seed)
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
