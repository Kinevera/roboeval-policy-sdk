"""Quickstarter policy: random small motions around a fixed pose.

Replace predict() with your model. The contract: predict() receives one
canonical observation and returns one float32[16] absolute joint target.
Subclassing sdk.Policy is optional — a plain class works just as well.
"""
import numpy as np

import roboeval_policy_sdk as sdk


class Policy(sdk.Policy):
    def __init__(self, resources_dir: str, device: str):
        self.rng = np.random.default_rng(0)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            sdk.seed_everything(seed)

    def predict(self, observation: sdk.Observation) -> np.ndarray:
        noise = self.rng.uniform(-0.02, 0.02, 16)
        return (observation.state + noise).astype(np.float32)
