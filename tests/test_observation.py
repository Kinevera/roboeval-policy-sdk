import numpy as np

from roboeval_policy_sdk import Observation


def test_observation_holds_canonical_fields():
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    obs = Observation(images={"front": img}, state=np.zeros(16, np.float32), language="pack")
    assert obs.images["front"].shape == (360, 640, 3)
    assert obs.state.dtype == np.float32
    assert obs.language == "pack"
