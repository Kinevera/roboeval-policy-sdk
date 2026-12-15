from pathlib import Path

from roboeval_policy_sdk.submission import validator as validator_module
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


def repoint_manifest(bundle: Path, new_path: str) -> None:
    """Re-declare the bundle's single resource at ``new_path``."""
    manifest = (bundle / "submission.yaml").read_text()
    (bundle / "submission.yaml").write_text(
        manifest.replace("resources/model.safetensors", new_path, 1))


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
    repoint_manifest(bundle, "../escape.bin")
    codes = {i.code for i in validate_bundle(bundle)}
    assert "unsafe_path" in codes


def test_absolute_path_reported(tmp_path):
    bundle = make_bundle(tmp_path)
    repoint_manifest(bundle, "/etc/passwd")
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


def test_code_tree_symlink_escaping_bundle_reported(tmp_path):
    # Nothing in the manifest points at this file, so only the code walk can catch it.
    bundle = make_bundle(tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_text("not the participant's to ship\n")
    (bundle / "helper.py").symlink_to(secret)
    codes = {i.code for i in validate_bundle(bundle)}
    assert "unsafe_path" in codes


def test_misplaced_resource_reported(tmp_path):
    bundle = make_bundle(tmp_path)
    (bundle / "weights").mkdir()
    (bundle / "resources" / "model.safetensors").rename(bundle / "weights" / "model.bin")
    repoint_manifest(bundle, "weights/model.bin")
    codes = {i.code for i in validate_bundle(bundle)}
    assert "misplaced_resource" in codes


def test_undeclared_file_under_resources_reported(tmp_path):
    bundle = make_bundle(tmp_path)
    (bundle / "resources" / "stray.bin").write_bytes(b"undeclared")
    codes = {i.code for i in validate_bundle(bundle)}
    assert "undeclared_resource" in codes


def test_nested_resources_dir_is_code_not_a_resource(tmp_path):
    # Only a *top-level* resources/ holds declared resources; package data in a nested
    # directory that happens to be named resources/ is ordinary code.
    bundle = make_bundle(tmp_path)
    (bundle / "mypkg" / "resources").mkdir(parents=True)
    (bundle / "mypkg" / "resources" / "config.json").write_text("{}\n")
    issues = validate_bundle(bundle)
    assert [i for i in issues if i.code != "unknown_profile"] == []


def test_git_and_venv_trees_are_not_code(tmp_path, monkeypatch):
    # Developing a bundle in place leaves a .git/ and often a .venv/ beside policy.py. Neither
    # ships, so neither may raise an issue or eat the participant's code budget.
    bundle = make_bundle(tmp_path)
    (bundle / ".git" / "objects").mkdir(parents=True)
    (bundle / ".git" / "objects" / "pack.bin").write_bytes(b"\x00" * 4096)
    (bundle / ".venv" / "lib").mkdir(parents=True)
    (bundle / ".venv" / "lib" / "vendored.so").write_bytes(b"\x00" * 4096)
    # A cap that either tree alone would blow, but the real code (~500 bytes) will not.
    monkeypatch.setattr(validator_module, "MAX_CODE_BYTES", 2048)

    issues = validate_bundle(bundle)
    assert [i for i in issues if i.code != "unknown_profile"] == []


def test_broken_entrypoint_reported(tmp_path):
    bundle = make_bundle(tmp_path)
    (bundle / "policy.py").write_text("raise RuntimeError('boom')\n")
    codes = {i.code for i in validate_bundle(bundle)}
    assert "bad_entrypoint" in codes


def test_code_v1_bundle_validates(tmp_path):
    bundle = make_bundle(tmp_path)
    manifest = (bundle / "submission.yaml").read_text()
    (bundle / "submission.yaml").write_text(
        manifest.replace("policy_api: openarm-v1", "policy_api: openarm-code-v1"))
    assert validate_bundle(bundle) == []
