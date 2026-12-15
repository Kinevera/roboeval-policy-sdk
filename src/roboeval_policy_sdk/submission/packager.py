"""Build the immutable code artifact + SHA256SUMS (spec §4).

Run :func:`~roboeval_policy_sdk.submission.validator.validate_bundle` first — packaging does
not validate. The only defects packaging refuses on its own are the ones that would make it
read outside the bundle; everything else it takes on trust from the manifest.
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

from roboeval_policy_sdk.errors import ParticipantVisibleError
from roboeval_policy_sdk.submission.digests import sha256_file
from roboeval_policy_sdk.submission.layout import escapes_bundle, iter_code_entries
from roboeval_policy_sdk.submission.schema import load_manifest

_EPOCH = (1980, 1, 1, 0, 0, 0)  # fixed zip timestamps => deterministic bytes


@dataclass
class PackageResult:
    code_zip: Path
    sha256sums: Path
    code_sha256: str


def package_bundle(bundle_dir: str | Path, out_dir: str | Path) -> PackageResult:
    bundle_dir, out_dir = Path(bundle_dir).resolve(), Path(out_dir).resolve()
    manifest = load_manifest(bundle_dir / "submission.yaml")

    code_files = []
    for f in iter_code_entries(bundle_dir):
        if f.is_relative_to(out_dir):
            continue  # this run's or an earlier run's artifacts, when out_dir is in the bundle
        if f.is_symlink() and escapes_bundle(f, bundle_dir):
            raise ParticipantVisibleError(
                "refusing to package a symlink that leaves the bundle: "
                f"{f.relative_to(bundle_dir).as_posix()}")
        if f.is_file():
            code_files.append(f)

    # SHA256SUMS lists what the manifest declares, not what a resources/ glob happens to find,
    # so the sums file and the manifest can never disagree. validate_bundle is what proves the
    # declared set and the on-disk set are the same set.
    resources = []
    for res in manifest.resources:
        target = bundle_dir / res.path
        if escapes_bundle(target, bundle_dir):
            raise ParticipantVisibleError(
                f"refusing to hash a resource that leaves the bundle: {res.path}")
        resources.append((Path(res.path).as_posix(), target))

    out_dir.mkdir(parents=True, exist_ok=True)
    code_zip = out_dir / "code.zip"
    # Members are STORED (not compressed), so the bytes do not depend on the zlib build, and
    # the creating-system byte is fixed so a Windows host produces the same bytes as Linux.
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_STORED) as zf:
        for f in code_files:
            info = zipfile.ZipInfo(f.relative_to(bundle_dir).as_posix(), date_time=_EPOCH)
            info.compress_type = zipfile.ZIP_STORED
            info.create_system = 3  # ZipInfo defaults to 0 on Windows, 3 elsewhere
            info.external_attr = 0o644 << 16
            zf.writestr(info, f.read_bytes())

    code_sha256 = sha256_file(code_zip)
    sums = out_dir / "SHA256SUMS"
    sums.write_text(
        "".join([f"{code_sha256}  code.zip\n"]
                + [f"{sha256_file(target)}  {name}\n" for name, target in resources]),
        encoding="utf-8")
    return PackageResult(code_zip=code_zip, sha256sums=sums, code_sha256=code_sha256)
