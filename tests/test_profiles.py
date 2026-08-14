import pytest

from roboeval_policy_sdk.profiles.registry import get_profile, list_profiles


def test_three_initial_profiles():
    assert set(list_profiles()) == {"groot-n17", "pytorch-general", "lerobot"}


def test_profiles_not_frozen_yet_and_have_no_image():
    for name in list_profiles():
        p = get_profile(name)
        assert p.frozen is False and p.image is None and p.python == "3.11"


def test_unknown_profile_raises():
    with pytest.raises(KeyError):
        get_profile("nope")


def test_validator_now_accepts_known_profile(tmp_path):
    from roboeval_policy_sdk.submission.validator import validate_bundle
    from tests.test_validator import make_bundle
    issues = validate_bundle(make_bundle(tmp_path))
    assert issues == []  # unknown_profile gone: pytorch-general is registered
