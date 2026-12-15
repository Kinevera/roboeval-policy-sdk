import numpy as np

from roboeval_policy_sdk import Observation


def test_observation_holds_canonical_fields():
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    obs = Observation(images={"front": img}, state=np.zeros(16, np.float32), language="pack")
    assert obs.images["front"].shape == (360, 640, 3)
    assert obs.state.dtype == np.float32
    assert obs.language == "pack"


def test_code_observation_fields_in_order():
    import dataclasses

    from roboeval_policy_sdk.observation import CodeObservation

    assert [f.name for f in dataclasses.fields(CodeObservation)] == [
        "images", "state", "language", "depth", "intrinsics", "camera_to_base"]


def test_code_observation_is_not_an_observation():
    import dataclasses

    from roboeval_policy_sdk.observation import CodeObservation

    assert not issubclass(CodeObservation, Observation)
    assert not issubclass(Observation, CodeObservation)
    assert dataclasses.is_dataclass(CodeObservation)
    obs = CodeObservation(images={}, state=np.zeros(16, np.float32), language="a",
                          depth={}, intrinsics={}, camera_to_base={})
    obs.language = "x"
    assert obs.language == "x"


def test_code_observation_is_exported_from_the_package_root():
    import roboeval_policy_sdk
    from roboeval_policy_sdk import observation

    assert roboeval_policy_sdk.CodeObservation is observation.CodeObservation
    assert "CodeObservation" in roboeval_policy_sdk.__all__
