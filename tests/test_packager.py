import zipfile

from roboeval_policy_sdk.submission.packager import package_bundle
from tests.test_validator import make_bundle


def test_package_emits_deterministic_code_zip_and_sums(tmp_path):
    bundle = make_bundle(tmp_path)
    out1 = package_bundle(bundle, tmp_path / "dist1")
    out2 = package_bundle(bundle, tmp_path / "dist2")
    assert out1.code_sha256 == out2.code_sha256  # deterministic bytes
    names = zipfile.ZipFile(out1.code_zip).namelist()
    assert "policy.py" in names and "submission.yaml" in names
    assert not any(n.startswith("resources/") for n in names)  # weights excluded
    sums = out1.sha256sums.read_text()
    assert "resources/model.safetensors" in sums and "code.zip" in sums
