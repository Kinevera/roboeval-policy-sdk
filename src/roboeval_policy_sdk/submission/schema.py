"""The submission.yaml contract (spec §4)."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from roboeval_policy_sdk.errors import ParticipantVisibleError

#: The one definition of a well-formed ``module:name`` entrypoint. The manifest schema and the
#: runtime loader must agree on it, so the loader imports this constant instead of restating it.
ENTRYPOINT_PATTERN = r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$"


class ResourceFile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    path: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bytes: int = Field(ge=0)


class SubmissionManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1]
    policy_api: Literal["openarm-v1", "openarm-code-v1"]
    entrypoint: str = Field(pattern=ENTRYPOINT_PATTERN)
    runtime_profile: str
    resources: list[ResourceFile] = []
    metadata: dict = {}


def load_manifest(path: str | Path) -> SubmissionManifest:
    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise ParticipantVisibleError(f"cannot read submission.yaml: {exc}") from exc
    try:
        return SubmissionManifest.model_validate(raw)
    except ValidationError as exc:
        problems = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors())
        raise ParticipantVisibleError(f"invalid submission.yaml: {problems}") from exc
