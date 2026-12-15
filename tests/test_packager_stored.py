"""code.zip is STORED (uncompressed) with fixed metadata, so its bytes are the same on every
host and Python version. The golden digest pins the exact bytes of a fixed bundle."""
import hashlib
import sys
import zipfile

from roboeval_policy_sdk.submission.packager import package_bundle

# SHA-256 of code.zip for the fixed bundle below; it must never move without a deliberate,
# announced change to the packaging method.
GOLDEN_CODE_SHA256 = "d78c177394e77a682e7f5683a3610335c4e4b8c8435a62d68b1dd99a901bbea8"

_FILES = {
    "policy.py": b"class Policy:\n    pass\n",
    "pkg/__init__.py": b"",
    "pkg/sub/util.py": b"X = 1\n",
    "pkg/data/config.json": b'{"a": 1}\n',
    "__pycache__/x.pyc": b"\x00cached",
}
_MANIFEST = (
    "schema_version: 1\n"
    "policy_api: openarm-v1\n"
    "entrypoint: policy:Policy\n"
    "runtime_profile: pytorch-general\n"
)


def _bundle(tmp_path):
    bundle = tmp_path / "submission"
    for name, data in _FILES.items():
        path = bundle / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (bundle / "submission.yaml").write_text(_MANIFEST)
    return bundle


def test_golden_digest_of_a_fixed_bundle(tmp_path):
    result = package_bundle(_bundle(tmp_path), tmp_path / "dist")
    assert result.code_sha256 == GOLDEN_CODE_SHA256
    names = zipfile.ZipFile(result.code_zip).namelist()
    assert not any("__pycache__" in n for n in names)
    assert "pkg/sub/util.py" in names and "submission.yaml" in names


def test_every_member_is_stored(tmp_path):
    result = package_bundle(_bundle(tmp_path), tmp_path / "dist")
    with zipfile.ZipFile(result.code_zip) as zf:
        infos = zf.infolist()
    assert infos
    assert all(i.compress_type == zipfile.ZIP_STORED for i in infos)


def test_every_member_records_creating_system_3(tmp_path):
    result = package_bundle(_bundle(tmp_path), tmp_path / "dist")
    with zipfile.ZipFile(result.code_zip) as zf:
        infos = zf.infolist()
    assert all(i.create_system == 3 for i in infos)


def test_windows_host_gives_the_same_bytes_as_linux(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path)
    monkeypatch.setattr(sys, "platform", "win32")
    result = package_bundle(bundle, tmp_path / "dist")
    monkeypatch.undo()
    data = result.code_zip.read_bytes()
    assert hashlib.sha256(data).hexdigest() == GOLDEN_CODE_SHA256
    assert result.code_sha256 == GOLDEN_CODE_SHA256


def test_same_bundle_twice_gives_byte_identical_code_zip(tmp_path):
    bundle = _bundle(tmp_path)
    one = package_bundle(bundle, tmp_path / "dist1")
    two = package_bundle(bundle, tmp_path / "dist2")
    assert one.code_zip.read_bytes() == two.code_zip.read_bytes()
