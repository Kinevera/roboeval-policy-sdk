"""SHA-256 helpers for immutable artifact identity."""
from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def write_sha256sums(root: Path, files: list[Path], out: Path) -> None:
    lines = [f"{sha256_file(f)}  {f.relative_to(root).as_posix()}\n" for f in sorted(files)]
    out.write_text("".join(lines), encoding="utf-8")
