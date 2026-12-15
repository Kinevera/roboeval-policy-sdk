"""Local bundle validation mirroring server-side checks (spec §4)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from roboeval_policy_sdk.errors import ContractViolation, ParticipantVisibleError
from roboeval_policy_sdk.submission.digests import sha256_file
from roboeval_policy_sdk.submission.layout import (
    RESOURCES_DIR,
    escapes_bundle,
    is_resource_path,
    iter_code_entries,
)
from roboeval_policy_sdk.submission.loader import load_entrypoint
from roboeval_policy_sdk.submission.schema import load_manifest

MAX_CODE_BYTES = 5 * 10**9
MAX_RESOURCE_BYTES = 20 * 10**9


@dataclass
class Issue:
    code: str
    message: str


def validate_bundle(bundle_dir: str | Path, check_entrypoint_import: bool = True) -> list[Issue]:
    bundle_dir = Path(bundle_dir).resolve()
    issues: list[Issue] = []
    try:
        manifest = load_manifest(bundle_dir / "submission.yaml")
    except ParticipantVisibleError as exc:
        return [Issue("manifest", str(exc))]

    try:
        from roboeval_policy_sdk.profiles.registry import get_profile, list_profiles
        get_profile(manifest.runtime_profile)
    except (ImportError, KeyError):
        issues.append(Issue(
            "unknown_profile",
            f"runtime profile {manifest.runtime_profile!r} is not a known profile "
            f"(known: {', '.join(list_profiles())})"))

    resource_total = 0
    declared = {Path(res.path).as_posix() for res in manifest.resources}
    for res in manifest.resources:
        raw = Path(res.path)
        if raw.is_absolute() or ".." in raw.parts:
            issues.append(Issue("unsafe_path", f"unsafe resource path: {res.path}"))
            continue
        target = (bundle_dir / raw).resolve()
        if escapes_bundle(target, bundle_dir):
            issues.append(Issue("unsafe_path", f"resource escapes bundle: {res.path}"))
            continue
        if not is_resource_path(raw):
            issues.append(Issue(
                "misplaced_resource",
                f"declared resource must live under {RESOURCES_DIR}/: {res.path}"))
            continue
        if not target.is_file():
            issues.append(Issue("missing_resource", f"declared resource missing: {res.path}"))
            continue
        size = target.stat().st_size
        resource_total += size
        if size != res.bytes:
            issues.append(Issue(
                "size_mismatch", f"{res.path}: declared {res.bytes} bytes, found {size}"))
        if sha256_file(target) != res.sha256:
            issues.append(Issue("digest_mismatch", f"{res.path}: SHA-256 does not match"))
    if resource_total > MAX_RESOURCE_BYTES:
        issues.append(Issue("resources_too_large", f"resources total {resource_total} bytes"))

    # Declared set == on-disk set: an undeclared file under resources/ carries no digest to
    # check, so it would reach the evaluator unverified.
    resources_root = bundle_dir / RESOURCES_DIR
    if resources_root.is_dir():
        for f in sorted(resources_root.rglob("*")):
            if not (f.is_symlink() or f.is_file()):
                continue
            rel = f.relative_to(bundle_dir).as_posix()
            if rel not in declared:
                issues.append(Issue(
                    "undeclared_resource",
                    f"file under {RESOURCES_DIR}/ is not declared in submission.yaml: {rel}"))

    code_total = 0
    for f in iter_code_entries(bundle_dir):
        if f.is_symlink() and escapes_bundle(f, bundle_dir):
            issues.append(Issue(
                "unsafe_path",
                f"code file escapes bundle: {f.relative_to(bundle_dir).as_posix()}"))
            continue
        if f.is_file():
            code_total += f.stat().st_size
    if code_total > MAX_CODE_BYTES:
        issues.append(Issue("code_too_large", f"code total {code_total} bytes"))

    if check_entrypoint_import:
        try:
            load_entrypoint(bundle_dir, manifest.entrypoint)
        except ContractViolation as exc:
            issues.append(Issue("bad_entrypoint", str(exc)))
    return issues
