import zipfile

import pytest

from roboeval_policy_sdk.errors import ParticipantVisibleError
from roboeval_policy_sdk.submission.packager import package_bundle
from roboeval_policy_sdk.submission.validator import validate_bundle
from tests.test_validator import make_bundle

_EPOCH = (1980, 1, 1, 0, 0, 0)


def test_package_emits_deterministic_code_zip_and_sums(tmp_path):
    bundle = make_bundle(tmp_path)
    out1 = package_bundle(bundle, tmp_path / "dist1")
    out2 = package_bundle(bundle, tmp_path / "dist2")
    assert out1.code_sha256 == out2.code_sha256  # deterministic bytes
    with zipfile.ZipFile(out1.code_zip) as zf:
        infos = zf.infolist()
    names = [i.filename for i in infos]
    assert "policy.py" in names and "submission.yaml" in names
    assert not any(n.startswith("resources/") for n in names)  # weights excluded
    # The properties that *make* the bytes deterministic, asserted directly: a packager that
    # kept real mtimes, real modes, or filesystem order still matches itself run-to-run.
    assert names == sorted(names)
    assert all(i.date_time == _EPOCH for i in infos)
    assert all(i.external_attr == 0o644 << 16 for i in infos)
    sums = out1.sha256sums.read_text()
    assert "resources/model.safetensors" in sums and "code.zip" in sums


def test_nested_package_data_dir_ships_in_code_zip(tmp_path):
    bundle = make_bundle(tmp_path)
    (bundle / "mypkg" / "resources").mkdir(parents=True)
    (bundle / "mypkg" / "resources" / "config.json").write_text("{}\n")
    names = zipfile.ZipFile(package_bundle(bundle, tmp_path / "dist").code_zip).namelist()
    assert "mypkg/resources/config.json" in names


def test_bytecode_caches_excluded_from_code_zip(tmp_path):
    bundle = make_bundle(tmp_path)
    (bundle / "__pycache__").mkdir()
    (bundle / "__pycache__" / "policy.cpython-312.pyc").write_bytes(b"\x00cached")
    (bundle / "stray.pyc").write_bytes(b"\x00cached")
    names = zipfile.ZipFile(package_bundle(bundle, tmp_path / "dist").code_zip).namelist()
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)


def test_vcs_and_virtualenv_directories_excluded_from_code_zip(tmp_path):
    """A bundle developed in place carries .git/ and .venv/; neither is the participant's code."""
    bundle = make_bundle(tmp_path)
    (bundle / ".git" / "objects").mkdir(parents=True)
    (bundle / ".git" / "objects" / "pack.bin").write_bytes(b"\x00" * 64)
    (bundle / ".git" / "config").write_text("[core]\n")
    (bundle / ".venv" / "lib").mkdir(parents=True)
    (bundle / ".venv" / "lib" / "vendored.py").write_text("x = 1\n")
    (bundle / ".venv" / "pyvenv.cfg").write_text("home = /usr\n")

    names = zipfile.ZipFile(package_bundle(bundle, tmp_path / "dist").code_zip).namelist()
    assert "policy.py" in names
    assert not any(n.startswith((".git/", ".venv/")) for n in names)


def test_digest_unchanged_when_packaging_after_validation(tmp_path):
    # The real CLI order: validate (which imports the entrypoint, writing __pycache__ into the
    # bundle) and then package. Cached bytecode embeds source mtimes, so a packager that zipped
    # it would give byte-identical checkouts different code_sha256 values.
    bundle = make_bundle(tmp_path)
    before = package_bundle(bundle, tmp_path / "dist_before")
    validate_bundle(bundle)
    assert list(bundle.rglob("*.pyc")), "entrypoint import did not cache bytecode in the bundle"
    after = package_bundle(bundle, tmp_path / "dist_after")
    assert before.code_sha256 == after.code_sha256


def test_nested_out_dir_excluded_from_code_zip(tmp_path):
    bundle = make_bundle(tmp_path)
    first = package_bundle(bundle, bundle / "dist")
    second = package_bundle(bundle, bundle / "dist")
    assert first.code_sha256 == second.code_sha256
    names = zipfile.ZipFile(second.code_zip).namelist()
    assert not any(n.startswith("dist/") for n in names)


def test_packager_refuses_code_symlink_escaping_bundle(tmp_path):
    bundle = make_bundle(tmp_path)
    secret = tmp_path / "secret.txt"
    secret.write_text("not the participant's to ship\n")
    (bundle / "helper.py").symlink_to(secret)
    with pytest.raises(ParticipantVisibleError):
        package_bundle(bundle, tmp_path / "dist")


def test_packager_refuses_declared_resource_escaping_bundle(tmp_path):
    bundle = make_bundle(tmp_path)
    secret = tmp_path / "secret.bin"
    secret.write_bytes(b"secret")
    link = bundle / "resources" / "model.safetensors"
    link.unlink()
    link.symlink_to(secret)
    with pytest.raises(ParticipantVisibleError):
        package_bundle(bundle, tmp_path / "dist")
