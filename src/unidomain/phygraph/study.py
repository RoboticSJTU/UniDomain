"""Study-level freeze contract for Week-3 experiments."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Literal, Union

from pydantic import Field, field_validator, model_validator

from unidomain.phygraph.schemas import IDENTIFIER_PATTERN, StrictModel

StudyArtifactKind = Literal[
    "source",
    "test",
    "role_catalog",
    "resolver_config",
    "task_context",
    "week2_release",
    "week2_input_manifest",
    "domain",
    "observation_spec",
    "evaluation_oracle",
    "inference_study",
    "environment",
    "environment_lock",
]


class StudyArtifact(StrictModel):
    kind: StudyArtifactKind
    path: str
    sha256: str

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        path = Path(value)
        if not value or path.is_absolute() or ".." in path.parts:
            raise ValueError("Study artifact path must be safe and relative")
        return path.as_posix()

    @field_validator("sha256")
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValueError("Study artifact sha256 must be lowercase hexadecimal")
        return value


class StudyRunMatrixEntry(StrictModel):
    scene_id: str
    sample_indices: List[int]

    @field_validator("scene_id")
    @classmethod
    def validate_scene_id(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError("Study scene_id must be a compatible identifier")
        return value

    @field_validator("sample_indices")
    @classmethod
    def validate_samples(cls, values: List[int]) -> List[int]:
        if not values or len(values) != len(set(values)) or any(
            value < 0 for value in values
        ):
            raise ValueError("sample_indices must be unique non-negative integers")
        return values


class StudyEvaluationScene(StrictModel):
    scene_id: str
    source_task: str
    oracle_scene_id: str
    fused_oracle_path: str
    fused_oracle_sha256: str

    @field_validator("scene_id", "oracle_scene_id")
    @classmethod
    def validate_scene_id(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError("Evaluation scene_id must be a compatible identifier")
        return value

    @field_validator("source_task")
    @classmethod
    def validate_source_task(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Evaluation source_task must be non-empty")
        return value

    @field_validator("fused_oracle_path")
    @classmethod
    def validate_oracle_path(cls, value: str) -> str:
        path = Path(value)
        if not value or path.is_absolute() or ".." in path.parts:
            raise ValueError("Evaluation Oracle path must be safe and relative")
        return path.as_posix()

    @field_validator("fused_oracle_sha256")
    @classmethod
    def validate_oracle_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValueError("Evaluation Oracle sha256 must be lowercase hexadecimal")
        return value


class Week3StudyManifest(StrictModel):
    schema_version: Literal["week3-study-v1"] = "week3-study-v1"
    study_phase: Literal["mixed_preliminary", "inference", "evaluation"] = (
        "mixed_preliminary"
    )
    study_id: str
    frozen_at: str
    git_head_at_freeze: str
    inventory_track: Literal["closed_inventory"] = "closed_inventory"
    oracle_isolation: Literal["post_hoc_only"] = "post_hoc_only"
    week2_release_id: str
    strategies: List[
        Literal["local_top1", "typed_local_anchor", "global_consistency"]
    ]
    run_matrix: List[StudyRunMatrixEntry]
    evaluation_scenes: List[StudyEvaluationScene] = Field(default_factory=list)
    artifacts: List[StudyArtifact] = Field(min_length=1)

    @field_validator("study_id", "week2_release_id")
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError("Study identifiers must be PDDL-compatible")
        return value

    @field_validator("frozen_at")
    @classmethod
    def validate_frozen_at(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("frozen_at must be non-empty")
        return value

    @field_validator("git_head_at_freeze")
    @classmethod
    def validate_git_head(cls, value: str) -> str:
        if len(value) != 40 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValueError("git_head_at_freeze must be a full commit hash")
        return value

    @field_validator("strategies")
    @classmethod
    def validate_strategies(cls, values: List[str]) -> List[str]:
        required = {
            "local_top1",
            "typed_local_anchor",
            "global_consistency",
        }
        if set(values) != required or len(values) != len(required):
            raise ValueError("Study must freeze all three comparison strategies")
        return values

    @model_validator(mode="after")
    def validate_unique_entries(self) -> "Week3StudyManifest":
        paths = [artifact.path for artifact in self.artifacts]
        if len(paths) != len(set(paths)):
            raise ValueError("Study artifact paths must be unique")
        scenes = [entry.scene_id for entry in self.run_matrix]
        if len(scenes) != len(set(scenes)):
            raise ValueError("Study run-matrix scenes must be unique")
        counts = {
            kind: sum(artifact.kind == kind for artifact in self.artifacts)
            for kind in (
                "role_catalog",
                "resolver_config",
                "task_context",
                "week2_release",
                "week2_input_manifest",
                "domain",
                "observation_spec",
                "evaluation_oracle",
                "inference_study",
                "environment",
            )
        }
        if self.study_phase == "inference":
            singleton_kinds = (
                "role_catalog",
                "resolver_config",
                "week2_release",
                "domain",
                "observation_spec",
                "environment",
            )
            forbidden_kinds = (
                "week2_input_manifest",
                "evaluation_oracle",
                "inference_study",
            )
            if counts["task_context"] != len(self.run_matrix):
                raise ValueError(
                    "Inference study needs one task context per run-matrix scene"
                )
        elif self.study_phase == "evaluation":
            singleton_kinds = (
                "inference_study",
                "week2_input_manifest",
                "domain",
                "observation_spec",
                "environment",
            )
            forbidden_kinds = (
                "role_catalog",
                "resolver_config",
                "task_context",
                "week2_release",
            )
            if counts["evaluation_oracle"] != len(self.run_matrix):
                raise ValueError(
                    "Evaluation study needs one Oracle per run-matrix scene"
                )
            evaluation_ids = [item.scene_id for item in self.evaluation_scenes]
            if len(evaluation_ids) != len(set(evaluation_ids)) or set(
                evaluation_ids
            ) != set(scenes):
                raise ValueError(
                    "Evaluation study needs one explicit Oracle mapping per scene"
                )
            artifact_oracles = {
                (artifact.path, artifact.sha256)
                for artifact in self.artifacts
                if artifact.kind == "evaluation_oracle"
            }
            mapped_oracles = {
                (item.fused_oracle_path, item.fused_oracle_sha256)
                for item in self.evaluation_scenes
            }
            if mapped_oracles != artifact_oracles:
                raise ValueError(
                    "Evaluation-scene mappings must exactly match Oracle artifacts"
                )
        else:
            singleton_kinds = (
                "role_catalog",
                "resolver_config",
                "week2_release",
                "week2_input_manifest",
                "domain",
                "observation_spec",
                "environment",
            )
            forbidden_kinds = ()
            if counts["task_context"] != len(self.run_matrix):
                raise ValueError(
                    "Preliminary study needs one task context per run-matrix scene"
                )
        if self.study_phase != "evaluation" and self.evaluation_scenes:
            raise ValueError(
                "Only an evaluation study may contain evaluation_scenes"
            )
        for singleton_kind in singleton_kinds:
            if counts[singleton_kind] != 1:
                raise ValueError(
                    f"Study needs exactly one {singleton_kind} artifact"
                )
        present_forbidden = [
            kind for kind in forbidden_kinds if counts[kind] != 0
        ]
        if present_forbidden:
            raise ValueError(
                f"{self.study_phase} study forbids artifacts {present_forbidden}"
            )
        return self


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_week3_study(path: Union[str, Path]) -> Week3StudyManifest:
    resolved = Path(path).expanduser().resolve()
    return Week3StudyManifest.model_validate_json(
        resolved.read_text(encoding="utf-8")
    )


def verify_week3_study(
    study: Week3StudyManifest,
    root: Union[str, Path],
) -> List[Path]:
    repository_root = Path(root).expanduser().resolve()
    verified = []
    for artifact in study.artifacts:
        path = (repository_root / artifact.path).resolve()
        if not path.is_relative_to(repository_root):
            raise ValueError(f"Study artifact escapes repository: {artifact.path}")
        if not path.is_file():
            raise FileNotFoundError(path)
        actual = _sha256_file(path)
        if actual != artifact.sha256:
            raise ValueError(
                f"Study artifact hash mismatch for {artifact.path}: "
                f"expected {artifact.sha256}, got {actual}"
            )
        verified.append(path)
    return verified


def require_study_artifact(
    study: Week3StudyManifest,
    root: Union[str, Path],
    path: Union[str, Path],
    kind: StudyArtifactKind,
) -> StudyArtifact:
    repository_root = Path(root).expanduser().resolve()
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_relative_to(repository_root):
        raise ValueError("Study input must be inside repository root")
    relative = resolved.relative_to(repository_root).as_posix()
    matches = [
        artifact
        for artifact in study.artifacts
        if artifact.path == relative and artifact.kind == kind
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Input {relative!r} is not the frozen study {kind} artifact"
        )
    return matches[0]


def require_study_phase(
    study: Week3StudyManifest,
    phase: Literal["inference", "evaluation"],
) -> None:
    if study.study_phase != phase:
        raise ValueError(
            f"Expected a Week-3 {phase} study, got {study.study_phase!r}"
        )


__all__ = [
    "StudyArtifact",
    "StudyEvaluationScene",
    "StudyRunMatrixEntry",
    "Week3StudyManifest",
    "load_week3_study",
    "require_study_artifact",
    "require_study_phase",
    "verify_week3_study",
]
