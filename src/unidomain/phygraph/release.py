"""Hash verification for immutable PhyGraph experiment releases."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Literal, Union

from pydantic import Field, field_validator, model_validator

from unidomain.phygraph.schemas import IDENTIFIER_PATTERN, StrictModel


class ReleaseArtifact(StrictModel):
    path: str
    sha256: str
    kind: Literal[
        "contract",
        "prompt",
        "input_manifest",
        "run_manifest",
        "candidate",
        "evaluation",
        "summary",
        "report",
    ]

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        path = Path(value)
        if not value or path.is_absolute() or ".." in path.parts:
            raise ValueError("Release artifact path must be safe and relative")
        return path.as_posix()

    @field_validator("sha256")
    @classmethod
    def validate_hash(cls, value: str) -> str:
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("Release artifact sha256 must be lowercase hexadecimal")
        return value


class Week2ReleaseManifest(StrictModel):
    schema_version: Literal["week2-release-v1"] = "week2-release-v1"
    release_id: str
    release_scope: Literal["mixed_evaluation", "inference_only"] = (
        "mixed_evaluation"
    )
    frozen_contract: Literal["raw_vlm_candidates_0.2_sparse_proposals"]
    git_head_at_freeze: str
    source_recovery_note: str
    artifacts: List[ReleaseArtifact] = Field(min_length=1)

    @field_validator("release_id")
    @classmethod
    def validate_release_id(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError("release_id must be a PDDL-compatible identifier")
        return value

    @field_validator("git_head_at_freeze")
    @classmethod
    def validate_git_head(cls, value: str) -> str:
        if len(value) != 40 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("git_head_at_freeze must be a full lowercase commit hash")
        return value

    @field_validator("source_recovery_note")
    @classmethod
    def validate_note(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("source_recovery_note must be non-empty")
        return value

    @model_validator(mode="after")
    def validate_unique_paths(self) -> "Week2ReleaseManifest":
        paths = [artifact.path for artifact in self.artifacts]
        if len(paths) != len(set(paths)):
            raise ValueError("Release artifact paths must be unique")
        if self.release_scope == "inference_only":
            allowed_kinds = {"candidate", "run_manifest"}
            unexpected = sorted(
                {
                    artifact.kind
                    for artifact in self.artifacts
                    if artifact.kind not in allowed_kinds
                }
            )
            if unexpected:
                raise ValueError(
                    "An inference-only release may contain only candidates and "
                    f"run manifests, got {unexpected}"
                )
            candidate_count = sum(
                artifact.kind == "candidate" for artifact in self.artifacts
            )
            run_manifest_count = sum(
                artifact.kind == "run_manifest" for artifact in self.artifacts
            )
            if candidate_count == 0 or candidate_count != run_manifest_count:
                raise ValueError(
                    "An inference-only release needs a one-to-one non-empty set "
                    "of candidates and run manifests"
                )
        return self


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_week2_release(path: Union[str, Path]) -> Week2ReleaseManifest:
    manifest_path = Path(path).expanduser().resolve()
    return Week2ReleaseManifest.model_validate_json(
        manifest_path.read_text(encoding="utf-8")
    )


def verify_week2_release(
    manifest: Week2ReleaseManifest,
    root: Union[str, Path],
) -> List[Path]:
    """Verify every frozen artifact without mutating the release."""

    repository_root = Path(root).expanduser().resolve()
    verified = []
    for artifact in manifest.artifacts:
        path = (repository_root / artifact.path).resolve()
        if not path.is_relative_to(repository_root):
            raise ValueError(f"Release artifact escapes repository: {artifact.path}")
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = _sha256_file(path)
        if actual != artifact.sha256:
            raise ValueError(
                f"Release artifact hash mismatch for {artifact.path}: "
                f"expected {artifact.sha256}, got {actual}"
            )
        verified.append(path)
    return verified


__all__ = [
    "ReleaseArtifact",
    "Week2ReleaseManifest",
    "load_week2_release",
    "verify_week2_release",
]
