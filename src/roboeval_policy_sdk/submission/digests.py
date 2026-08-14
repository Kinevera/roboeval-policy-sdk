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
    """Write ``<sha256>  <root-relative posix path>`` lines, sorted by the emitted string.

    Sorting the strings rather than the ``Path`` objects is what makes the file portable:
    Path ordering compares path components ('a' sorts before 'a-b', where the joined strings
    sort the other way) and its implementation has moved between 3.11 and 3.12, so a
    Path-sorted file is not byte-identical across interpreters.

    The packager does not use this helper: its SHA256SUMS lists ``code.zip`` first and then
    the resources in manifest order, by design, so the sums file and the manifest can never
    disagree about the declared set.
    """
    ordered = sorted(files, key=lambda f: f.relative_to(root).as_posix())
    lines = [f"{sha256_file(f)}  {f.relative_to(root).as_posix()}\n" for f in ordered]
    out.write_text("".join(lines), encoding="utf-8")
