"""code.zip and its digest do not depend on file times, modes, the checkout's path or the
Policy API, and the CLI prints exactly the digest of the bytes it wrote.

These pin behaviour that already holds (the stored-zip fix); each test fails under the mutant
named in its docstring.
"""
import hashlib
import os
import re
import sys
import zipfile
from pathlib import Path

import pytest
from click.testing import CliRunner

from roboeval_policy_sdk.cli.main import cli
from roboeval_policy_sdk.submission.packager import package_bundle
from tests.test_validator import make_bundle


def _names(code_zip: Path) -> list[str]:
    with zipfile.ZipFile(code_zip) as zf:
        return zf.namelist()


def test_code_zip_bytes_ignore_mtimes_and_modes(tmp_path):
    """Mutant: `zf.write(f, name)` in place of the fixed ZipInfo (real times and modes)."""
    bundle = make_bundle(tmp_path)
    first = package_bundle(bundle, tmp_path / "dist1").code_zip.read_bytes()
    for i, f in enumerate(sorted(p for p in bundle.rglob("*") if p.is_file())):
        os.utime(f, (1_000_000_000 + 7 * i, 1_100_000_000 + 13 * i))
    if sys.platform != "win32":
        (bundle / "policy.py").chmod(0o755)
    second = package_bundle(bundle, tmp_path / "dist2").code_zip.read_bytes()
    assert first == second


def test_code_zip_bytes_survive_a_whole_bundle_copy(tmp_path):
    """The bundle zipped whole, extracted elsewhere (fresh times, another path), packages to the
    same code.zip, and SHA256SUMS starts with its digest."""
    bundle = make_bundle(tmp_path)
    whole = tmp_path / "whole.zip"
    with zipfile.ZipFile(whole, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(p for p in bundle.rglob("*") if p.is_file()):
            zf.write(f, f.relative_to(bundle).as_posix())
    other = tmp_path / "elsewhere" / "deeper" / "copy"
    with zipfile.ZipFile(whole) as zf:
        zf.extractall(other)
    for f in other.rglob("*"):
        os.utime(f, (1_200_000_000, 1_200_000_000))  # extraction keeps no times: make them differ
    one = package_bundle(bundle, tmp_path / "dist1")
    two = package_bundle(other, tmp_path / "dist2")
    assert one.code_zip.read_bytes() == two.code_zip.read_bytes()
    for result in (one, two):
        first_line = result.sha256sums.read_text(encoding="utf-8").splitlines()[0]
        assert first_line == f"{one.code_sha256}  code.zip"


def test_code_digest_is_the_sha256_of_the_bytes(tmp_path):
    result = package_bundle(make_bundle(tmp_path), tmp_path / "dist")
    assert re.fullmatch(r"[0-9a-f]{64}", result.code_sha256)
    assert result.code_sha256 == hashlib.sha256(result.code_zip.read_bytes()).hexdigest()


def test_package_cli_prints_the_code_zip_digest_once(tmp_path):
    """Mutant: print the digest in upper case."""
    out = tmp_path / "not" / "yet" / "there"
    r = CliRunner().invoke(cli, ["package", str(make_bundle(tmp_path)), "--out", str(out)])
    assert r.exit_code == 0, r.output
    digest_lines = [line for line in r.stdout.splitlines() if line.startswith("code.zip sha256:")]
    assert len(digest_lines) == 1
    digest = digest_lines[0].split(": ", 1)[1]
    assert digest == hashlib.sha256((out / "code.zip").read_bytes()).hexdigest()
    assert (out / "SHA256SUMS").is_file()


def test_cli_and_library_give_the_same_code_zip(tmp_path):
    bundle = make_bundle(tmp_path)
    lib = package_bundle(bundle, tmp_path / "lib").code_zip.read_bytes()
    for name in ("cli1", "cli2"):
        r = CliRunner().invoke(cli, ["package", str(bundle), "--out", str(tmp_path / name)])
        assert r.exit_code == 0, r.output
        assert (tmp_path / name / "code.zip").read_bytes() == lib


@pytest.mark.parametrize("api", ["openarm-v1", "openarm-code-v1"])
def test_a_bundle_adds_nothing_to_code_zip_for_either_policy_api(tmp_path, api):
    """No depth, intrinsics or other file is added for openarm-code-v1: the members are the
    bundle's files, minus resources/, caches and tool directories."""
    bundle = make_bundle(tmp_path)
    manifest = bundle / "submission.yaml"
    manifest.write_text(manifest.read_text().replace("policy_api: openarm-v1", f"policy_api: {api}"))
    (bundle / "pkg").mkdir()
    (bundle / "pkg" / "mod.py").write_text("X = 1\n")
    (bundle / "__pycache__").mkdir()
    (bundle / "__pycache__" / "policy.cpython-312.pyc").write_bytes(b"\x00")
    (bundle / ".git").mkdir()
    (bundle / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
    result = package_bundle(bundle, tmp_path / "dist")
    assert sorted(_names(result.code_zip)) == ["pkg/mod.py", "policy.py", "submission.yaml"]
