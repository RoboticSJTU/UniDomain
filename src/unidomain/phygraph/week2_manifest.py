"""Validated, hash-locked inputs for the Week-2 VLM baseline."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path, PurePosixPath
from typing import Dict, List, Literal, Tuple

from pydantic import Field, field_validator, model_validator

from unidomain.phygraph.schemas import (
    IDENTIFIER_PATTERN,
    OracleScene,
    RelationKind,
    StrictModel,
)
from unidomain.schemas.typings import Paths

SHA256_PATTERN = r"^[0-9a-f]{64}$"


class Week2Protocol(StrictModel):
    """Leakage controls shared by every scene in a Week-2 run."""

    observation_scope: Literal["image_only"] = "image_only"
    instruction_supplied: Literal[False] = False
    goal_supplied: Literal[False] = False
    oracle_roles_supplied: Literal[False] = False
    oracle_relations_supplied: Literal[False] = False
    primary_track: Literal["closed_inventory"] = "closed_inventory"
    diagnostic_track: Literal["open_inventory"] = "open_inventory"
    notes: List[str] = Field(default_factory=list)


class Week2ScoredRelation(StrictModel):
    """One explicitly selected Oracle relation triple for image-only scoring."""

    kind: RelationKind
    subject: str
    target: str

    @field_validator("subject", "target")
    @classmethod
    def validate_entity_id(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid scored-relation entity id: {value!r}")
        return value

    def key(self) -> Tuple[RelationKind, str, str]:
        """Return the exact key used by the closed-inventory evaluator."""

        return self.kind, self.subject, self.target


class Week2SceneSpec(StrictModel):
    """One image and its evaluation-only Oracle fixture."""

    scene_id: str
    source_task: str
    image: str
    image_sha256: str = Field(pattern=SHA256_PATTERN)
    oracle: str
    oracle_sha256: str = Field(pattern=SHA256_PATTERN)
    gold_scope: Literal[
        "image_only",
        "visible_relations_from_oracle_fused",
    ]
    excluded_inventory_ids: List[str] = Field(default_factory=list)
    scored_relations: List[Week2ScoredRelation]

    @field_validator("scene_id")
    @classmethod
    def validate_scene_id(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid scene id: {value!r}")
        return value

    @field_validator("source_task")
    @classmethod
    def validate_source_task(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("source_task must be non-empty")
        return value

    @field_validator("image", "oracle")
    @classmethod
    def validate_repository_relative_path(cls, value: str) -> str:
        path = PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise ValueError(f"Path must be repository-relative: {value!r}")
        return value

    @field_validator("excluded_inventory_ids")
    @classmethod
    def validate_excluded_ids(cls, values: List[str]) -> List[str]:
        if len(values) != len(set(values)):
            raise ValueError("excluded_inventory_ids must be unique")
        for value in values:
            if not IDENTIFIER_PATTERN.fullmatch(value):
                raise ValueError(f"Invalid excluded entity id: {value!r}")
        return values

    @model_validator(mode="after")
    def validate_scored_relations(self) -> "Week2SceneSpec":
        if not self.scored_relations:
            raise ValueError("Every Week-2 scene needs an explicit scored_relations list")
        keys = [relation.key() for relation in self.scored_relations]
        if len(keys) != len(set(keys)):
            raise ValueError("scored_relations must contain unique relation triples")
        excluded = set(self.excluded_inventory_ids)
        for relation in self.scored_relations:
            if relation.subject in excluded or relation.target in excluded:
                raise ValueError(
                    "scored_relations cannot reference excluded inventory entities"
                )
        return self


class Week2Manifest(StrictModel):
    """Top-level Week-2 experiment input manifest."""

    manifest_version: Literal["0.2"] = "0.2"
    path_base: Literal["repository_root"] = "repository_root"
    protocol: Week2Protocol
    scenes: List[Week2SceneSpec]

    @model_validator(mode="after")
    def validate_unique_scenes(self) -> "Week2Manifest":
        if not self.scenes:
            raise ValueError("Week-2 manifest needs at least one scene")
        scene_ids = [scene.scene_id for scene in self.scenes]
        if len(scene_ids) != len(set(scene_ids)):
            raise ValueError("Week-2 scene ids must be unique")
        image_paths = [scene.image for scene in self.scenes]
        if len(image_paths) != len(set(image_paths)):
            raise ValueError("Each Week-2 image must appear exactly once")
        return self


def load_week2_manifest(path: Paths) -> Week2Manifest:
    """Load and structurally validate a Week-2 manifest."""

    manifest_path = Path(path).expanduser().resolve()
    with manifest_path.open("r", encoding="utf-8") as file:
        return Week2Manifest.model_validate(json.load(file))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_week2_assets(
    manifest: Week2Manifest,
    repository_root: Paths,
) -> Dict[str, Dict[str, str]]:
    """Verify every image and Oracle fixture without reading experiment outputs."""

    root = Path(repository_root).expanduser().resolve()
    verified: Dict[str, Dict[str, str]] = {}
    for scene in manifest.scenes:
        scene_assets = {
            "image": (scene.image, scene.image_sha256),
            "oracle": (scene.oracle, scene.oracle_sha256),
        }
        verified_scene: Dict[str, str] = {}
        for label, (relative_path, expected_digest) in scene_assets.items():
            path = (root / relative_path).resolve()
            if not path.is_relative_to(root):
                raise ValueError(f"Week-2 {label} escapes repository root: {path}")
            if not path.is_file():
                raise FileNotFoundError(f"Missing Week-2 {label}: {path}")
            actual_digest = _sha256(path)
            if actual_digest != expected_digest:
                raise ValueError(
                    f"Week-2 {label} checksum mismatch for {scene.scene_id}: "
                    f"expected {expected_digest}, got {actual_digest}"
                )
            verified_scene[label] = str(path)
        _verify_scene_gold_scope(scene, Path(verified_scene["oracle"]))
        verified[scene.scene_id] = verified_scene
    return verified


def _verify_scene_gold_scope(scene: Week2SceneSpec, oracle_path: Path) -> None:
    """Bind a scored relation whitelist to its hash-locked Oracle fixture."""

    with oracle_path.open("r", encoding="utf-8") as file:
        oracle = OracleScene.model_validate(json.load(file))

    if oracle.source_task != scene.source_task:
        raise ValueError(
            f"Week-2 source_task mismatch for {scene.scene_id}: "
            f"manifest={scene.source_task!r}, oracle={oracle.source_task!r}"
        )
    if oracle.image != scene.image:
        raise ValueError(
            f"Week-2 image path mismatch for {scene.scene_id}: "
            f"manifest={scene.image!r}, oracle={oracle.image!r}"
        )
    expected_scope = (
        "image_only"
        if scene.gold_scope == "image_only"
        else "oracle_fused"
    )
    if oracle.observation_scope != expected_scope:
        raise ValueError(
            f"Week-2 gold_scope mismatch for {scene.scene_id}: "
            f"manifest={scene.gold_scope!r}, oracle={oracle.observation_scope!r}"
        )

    entity_ids = {entity.id for entity in oracle.entities}
    excluded = set(scene.excluded_inventory_ids)
    unknown_excluded = excluded - entity_ids
    if unknown_excluded:
        raise ValueError(
            f"Week-2 excluded inventory ids are absent from Oracle: "
            f"{sorted(unknown_excluded)}"
        )
    oracle_unobserved = {entity.id for entity in oracle.entities if not entity.observed}
    if excluded != oracle_unobserved:
        raise ValueError(
            f"Week-2 excluded inventory ids must equal the Oracle's unobserved "
            f"entities for {scene.scene_id}: expected {sorted(oracle_unobserved)}, "
            f"got {sorted(excluded)}"
        )

    relation_by_key = {
        (relation.kind, relation.subject, relation.target): relation
        for relation in oracle.relations
    }
    scored_keys = {relation.key() for relation in scene.scored_relations}
    missing = scored_keys - set(relation_by_key)
    if missing:
        missing_text = sorted(
            f"{kind.value}({subject}, {target})"
            for kind, subject, target in missing
        )
        raise ValueError(
            f"Week-2 scored_relations are absent from Oracle: {missing_text}"
        )
    instruction_relations = {
        key
        for key in scored_keys
        if relation_by_key[key].provenance == "instruction_explicit"
    }
    if instruction_relations:
        leaked = sorted(
            f"{kind.value}({subject}, {target})"
            for kind, subject, target in instruction_relations
        )
        raise ValueError(
            f"Image-only scored_relations contain instruction evidence: {leaked}"
        )

    visible_oracle_keys = {
        key
        for key in relation_by_key
        if key[1] not in excluded and key[2] not in excluded
    }
    if scored_keys != visible_oracle_keys:
        omitted = visible_oracle_keys - scored_keys
        extra = scored_keys - visible_oracle_keys
        raise ValueError(
            "Week-2 scored_relations must enumerate every and only relation whose "
            f"endpoints enter the closed inventory; omitted={sorted(str(key) for key in omitted)}, "
            f"extra={sorted(str(key) for key in extra)}"
        )
