"""Build the immutable code artifact + SHA256SUMS (spec §4)."""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

from roboeval_policy_sdk.submission.digests import sha256_file

_EPOCH = (1980, 1, 1, 0, 0, 0)  # fixed zip timestamps => deterministic bytes


@dataclass
class PackageResult:
    code_zip: Path
    sha256sums: Path
    code_sha256: str


def package_bundle(bundle_dir: str | Path, out_dir: str | Path) -> PackageResult:
    bundle_dir, out_dir = Path(bundle_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    code_zip = out_dir / "code.zip"

    code_files = sorted(
        f for f in bundle_dir.rglob("*")
        if f.is_file() and "resources" not in f.relative_to(bundle_dir).parts)
    with zipfile.ZipFile(code_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in code_files:
            info = zipfile.ZipInfo(f.relative_to(bundle_dir).as_posix(), date_time=_EPOCH)
            info.external_attr = 0o644 << 16
            zf.writestr(info, f.read_bytes())

    resource_files = sorted((bundle_dir / "resources").rglob("*")) \
        if (bundle_dir / "resources").is_dir() else []
    sums = out_dir / "SHA256SUMS"
    listed = [code_zip] + [f for f in resource_files if f.is_file()]
    lines = [f"{sha256_file(code_zip)}  code.zip\n"] + [
        f"{sha256_file(f)}  {f.relative_to(bundle_dir).as_posix()}\n"
        for f in listed[1:]]
    sums.write_text("".join(lines))
    return PackageResult(code_zip=code_zip, sha256sums=sums, code_sha256=sha256_file(code_zip))
