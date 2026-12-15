import pytest

from roboeval_policy_sdk import ParticipantVisibleError
from roboeval_policy_sdk.submission.schema import SubmissionManifest, load_manifest

VALID = """\
schema_version: 1
policy_api: openarm-v1
entrypoint: policy:Policy
runtime_profile: pytorch-general
resources:
  - path: resources/model.safetensors
    sha256: {h}
    bytes: 4
metadata:
  model_family: test
""".format(h="a" * 64)


def test_valid_manifest_parses(tmp_path):
    p = tmp_path / "submission.yaml"
    p.write_text(VALID)
    m = load_manifest(p)
    assert isinstance(m, SubmissionManifest)
    assert m.entrypoint == "policy:Policy" and m.resources[0].bytes == 4


@pytest.mark.parametrize("mutation,fragment", [
    ("schema_version: 1", "schema_version: 2"),          # unknown version
    ("policy_api: openarm-v1", "policy_api: other-v9"),  # wrong api
    ("entrypoint: policy:Policy", "entrypoint: policy"), # malformed entrypoint
    ("sha256: " + "a" * 64, "sha256: zzz"),              # bad digest
])
def test_invalid_manifests_raise_readably(tmp_path, mutation, fragment):
    p = tmp_path / "submission.yaml"
    p.write_text(VALID.replace(mutation, fragment))
    with pytest.raises(ParticipantVisibleError):
        load_manifest(p)


def test_unknown_top_level_key_rejected(tmp_path):
    p = tmp_path / "submission.yaml"
    p.write_text(VALID + "surprise: true\n")
    with pytest.raises(ParticipantVisibleError):
        load_manifest(p)


def test_non_utf8_manifest_raises_readably(tmp_path):
    """A manifest that is not UTF-8 is a participant mistake, not a raw decode crash."""
    p = tmp_path / "submission.yaml"
    p.write_text(VALID, encoding="utf-16")
    with pytest.raises(ParticipantVisibleError):
        load_manifest(p)


def test_stray_non_utf8_byte_raises_readably(tmp_path):
    p = tmp_path / "submission.yaml"
    p.write_bytes(VALID.encode() + b"# caf\xe9\n")
    with pytest.raises(ParticipantVisibleError):
        load_manifest(p)


def test_code_v1_manifest_parses(tmp_path):
    p = tmp_path / "submission.yaml"
    p.write_text(VALID.replace("openarm-v1", "openarm-code-v1"))
    assert load_manifest(p).policy_api == "openarm-code-v1"
