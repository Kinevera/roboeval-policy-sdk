"""Where things live in a submission bundle (spec §4).

The validator and the packager must answer "is this file code or a resource?" identically —
the validator's size caps and layout checks are only meaningful if they describe the archive
the packager actually builds — so the rules live here once:

- Declared resources live under the **top-level** ``resources/`` directory. A nested
  ``mypkg/resources/`` is package data, i.e. ordinary code that ships in ``code.zip``.
- Bytecode caches (``__pycache__/``, ``*.pyc``) are neither. They embed the machine's source
  mtimes, so shipping them would make ``code.zip`` bytes depend on whether the bundle happened
  to be imported (e.g. by ``validate_bundle``) before packaging.
- Working-tree machinery (``.git/``, ``.venv/``) is neither. A bundle developed in place
  carries both; they are not the participant's code, they can dwarf it in size, and shipping
  them would make ``code.zip`` depend on local history and on an environment that the
  evaluator rebuilds from the runtime profile anyway.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

RESOURCES_DIR = "resources"
EXCLUDED_DIRS = frozenset({"__pycache__", ".git", ".venv"})


def is_resource_path(rel: Path) -> bool:
    """True if ``rel`` (a bundle-relative path) sits under the top-level ``resources/``."""
    return rel.parts[:1] == (RESOURCES_DIR,)


def escapes_bundle(path: Path, bundle_dir: Path) -> bool:
    """True if ``path`` resolves outside ``bundle_dir`` (which must already be resolved).

    Path containment, not string prefix: a symlink into a sibling directory whose name merely
    *starts with* the bundle's would pass a ``str.startswith`` check.
    """
    return not path.resolve().is_relative_to(bundle_dir)


def iter_code_entries(bundle_dir: Path) -> Iterator[Path]:
    """Yield the bundle's code entries — files and symlinks — ordered by archive name.

    Symlinks are yielded rather than skipped: only the caller knows whether one that leaves the
    bundle is an issue to report (validator) or a hard refusal (packager), so every caller must
    still test each entry with :func:`escapes_bundle`.
    """
    entries = [f for f in bundle_dir.rglob("*") if f.is_symlink() or f.is_file()]
    for f in sorted(entries, key=lambda p: p.relative_to(bundle_dir).as_posix()):
        rel = f.relative_to(bundle_dir)
        if (is_resource_path(rel) or rel.suffix == ".pyc"
                or not EXCLUDED_DIRS.isdisjoint(rel.parts)):
            continue
        yield f
