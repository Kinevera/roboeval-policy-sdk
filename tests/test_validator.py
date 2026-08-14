from pathlib import Path

from roboeval_policy_sdk.submission.digests import sha256_file
from roboeval_policy_sdk.submission.validator import validate_bundle

POLICY_SRC = (
    "import numpy as np\n\n"
    "class Policy:\n"
    "    def __init__(self, resources_dir, device):\n        pass\n"
    "    def reset(self, seed=None):\n        pass\n"
    "    def predict(self, observation):\n"
    "        return np.zeros(16, dtype=np.float32)\n"
)


def make_bundle(tmp_path: Path) -> Path:
    bundle = tmp_path / "submission"
    (bundle / "resources").mkdir(parents=True)
    (bundle / "policy.py").write_text(POLICY_SRC)
    weights = bundle / "resources" / "model.safetensors"
    weights.write_bytes(b"weights")
    (bundle / "submission.yaml").write_text(
        "schema_version: 1\n"
        "policy_api: openarm-v1\n"
        "entrypoint: policy:Policy\n"
        "runtime_profile: pytorch-general\n"
        "resources:\n"
        f"  - path: resources/model.safetensors\n"
        f"    sha256: {sha256_file(weights)}\n"
        f"    bytes: {weights.stat().st_size}\n"
    )
    return bundle


def test_valid_bundle_has_no_blocking_issues(tmp_path):
    issues = validate_bundle(make_bundle(tmp_path))
    assert [i for i in issues if i.code != "unknown_profile"] == []


def test_digest_mismatch_reported(tmp_path):
    bundle = make_bundle(tmp_path)
    (bundle / "resources" / "model.safetensors").write_bytes(b"tampered")
    codes = {i.code for i in validate_bundle(bundle)}
    assert "digest_mismatch" in codes


def test_missing_resource_reported(tmp_path):
    bundle = make_bundle(tmp_path)
    (bundle / "resources" / "model.safetensors").unlink()
    codes = {i.code for i in validate_bundle(bundle)}
    assert "missing_resource" in codes


def test_traversal_path_reported(tmp_path):
    bundle = make_bundle(tmp_path)
    manifest = (bundle / "submission.yaml").read_text()
    (bundle / "submission.yaml").write_text(
        manifest.replace("resources/model.safetensors", "../escape.bin", 1))
    codes = {i.code for i in validate_bundle(bundle)}
    assert "unsafe_path" in codes


def test_absolute_path_reported(tmp_path):
    bundle = make_bundle(tmp_path)
    manifest = (bundle / "submission.yaml").read_text()
    (bundle / "submission.yaml").write_text(
        manifest.replace("resources/model.safetensors", "/etc/passwd", 1))
    codes = {i.code for i in validate_bundle(bundle)}
    assert "unsafe_path" in codes


def test_symlink_escaping_to_sibling_directory_reported(tmp_path):
    # The declared path is relative and traversal-free, so only the resolve-escape check can
    # catch it: the symlink lands in a sibling whose name merely *starts with* the bundle's.
    bundle = make_bundle(tmp_path)
    outside = tmp_path / "submission_evil"
    outside.mkdir()
    secret = outside / "secret.bin"
    secret.write_bytes(b"secret")
    link = bundle / "resources" / "model.safetensors"
    link.unlink()
    link.symlink_to(secret)
    codes = {i.code for i in validate_bundle(bundle)}
    assert "unsafe_path" in codes


def test_broken_entrypoint_reported(tmp_path):
    bundle = make_bundle(tmp_path)
    (bundle / "policy.py").write_text("raise RuntimeError('boom')\n")
    codes = {i.code for i in validate_bundle(bundle)}
    assert "bad_entrypoint" in codes
