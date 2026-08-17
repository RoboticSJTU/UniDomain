"""Strict contracts for raw, image-only VLM physical-graph candidates.

These models validate syntax, references, and audit metadata only.  They do
not enforce physical consistency: competing locations, contradictory copies,
self edges, cycles, and type-incompatible relations are intentionally retained
for Week-2 measurement and later Week-3 resolution.
"""

from __future__ import annotations

import math
import re
from typing import List, Literal, Optional

from pydantic import Field, field_validator, model_validator

from unidomain.phygraph.schemas import (
    IDENTIFIER_PATTERN,
    EntityRole,
    RelationKind,
    StrictModel,
    TruthValue,
)

SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
Confidence = float


def _non_empty(value: str, field_name: str) -> str:
    value = value.strip()
    if not value:
        raise ValueError(f"{field_name} must be non-empty")
    return value


def _identifier(value: str, field_name: str) -> str:
    if not IDENTIFIER_PATTERN.fullmatch(value):
        raise ValueError(f"Invalid {field_name}: {value!r}")
    return value


class TruthProbabilities(StrictModel):
    """Self-reported distribution over the three observation judgments."""

    true: Confidence = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    false: Confidence = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    unknown: Confidence = Field(ge=0.0, le=1.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def validate_distribution(self) -> "TruthProbabilities":
        total = self.true + self.false + self.unknown
        if not math.isclose(total, 1.0, abs_tol=1e-4):
            raise ValueError("Truth probabilities must sum to 1")
        return self

    def for_judgment(self, judgment: TruthValue) -> float:
        """Return the probability assigned to a selected judgment."""

        return float(getattr(self, judgment.value))


class _InlineJudgment(StrictModel):
    """Judgment fields returned directly by the VLM in one stage response."""

    judgment: TruthValue
    confidence: Confidence = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    probabilities: TruthProbabilities
    evidence: str
    uncertainty_reason: Optional[str] = None

    @field_validator("evidence")
    @classmethod
    def validate_evidence(cls, value: str) -> str:
        return _non_empty(value, "evidence")

    @field_validator("uncertainty_reason")
    @classmethod
    def normalize_reason(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return _non_empty(value, "uncertainty_reason")

    @model_validator(mode="after")
    def validate_judgment(self) -> "_InlineJudgment":
        expected = self.probabilities.for_judgment(self.judgment)
        if not math.isclose(self.confidence, expected, abs_tol=1e-6):
            raise ValueError(
                "confidence must equal the probability of the selected judgment"
            )
        if self.judgment == TruthValue.UNKNOWN and self.uncertainty_reason is None:
            raise ValueError("An unknown judgment requires uncertainty_reason")
        return self


class VLMInventoryEntity(StrictModel):
    """Minimal visible-entity hypothesis returned by inventory perception."""

    id: str
    category: str
    confidence: Confidence = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    evidence: str

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        return _identifier(value, "inventory entity id")

    @field_validator("category")
    @classmethod
    def validate_category(cls, value: str) -> str:
        return _identifier(value, "inventory category")

    @field_validator("evidence")
    @classmethod
    def validate_evidence(cls, value: str) -> str:
        return _non_empty(value, "inventory evidence")


class VLMInventoryOutput(StrictModel):
    """Strict first-stage output used by the image-only observer."""

    entities: List[VLMInventoryEntity]

    @model_validator(mode="after")
    def validate_unique_ids(self) -> "VLMInventoryOutput":
        ids = [entity.id for entity in self.entities]
        if len(ids) != len(set(ids)):
            raise ValueError("Inventory entity ids must be unique")
        return self


class VLMRelationPrediction(_InlineJudgment):
    """One uncorrected relation candidate returned by relation perception."""

    kind: RelationKind
    subject: str
    target: str
    query_group: str
    rank: int = Field(ge=1)

    @field_validator("subject", "target")
    @classmethod
    def validate_entity_id(cls, value: str) -> str:
        return _identifier(value, "relation entity reference")

    @field_validator("query_group")
    @classmethod
    def validate_query_group(cls, value: str) -> str:
        return _non_empty(value, "query_group")

    @model_validator(mode="after")
    def validate_location_group(self) -> "VLMRelationPrediction":
        expected = f"location:{self.subject}"
        if self.query_group != expected:
            raise ValueError(f"query_group must be {expected!r}")
        return self


class VLMPropertyPrediction(_InlineJudgment):
    """One uncorrected non-spatial property candidate."""

    predicate: str
    arguments: List[str]

    @field_validator("predicate")
    @classmethod
    def validate_predicate(cls, value: str) -> str:
        return _identifier(value, "property predicate")

    @field_validator("arguments")
    @classmethod
    def validate_arguments(cls, values: List[str]) -> List[str]:
        if not values:
            raise ValueError("Property arguments must be non-empty")
        for value in values:
            _identifier(value, "property entity reference")
        return values


class VLMRelationOutput(StrictModel):
    """Strict second-stage output used by the image-only observer."""

    relation_candidates: List[VLMRelationPrediction]
    property_candidates: List[VLMPropertyPrediction] = Field(default_factory=list)


class VLMInputMetadata(StrictModel):
    """Exact inputs made available to the raw VLM observation run."""

    image: str
    image_sha256: str
    observation_scope: Literal["image_only", "image_instruction_fused"]
    inventory_mode: Literal["closed_inventory", "open_inventory"]
    instruction_supplied: bool
    goal_supplied: bool
    prompt_version: str
    ontology_version: str

    @field_validator("image", "prompt_version", "ontology_version")
    @classmethod
    def validate_non_empty(cls, value: str, info) -> str:
        return _non_empty(value, info.field_name)

    @field_validator("image_sha256")
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        if not SHA256_PATTERN.fullmatch(value):
            raise ValueError("image_sha256 must be 64 lowercase hexadecimal characters")
        return value

    @model_validator(mode="after")
    def validate_scope(self) -> "VLMInputMetadata":
        if self.observation_scope == "image_only" and self.instruction_supplied:
            raise ValueError("image_only input cannot supply an instruction")
        if self.observation_scope == "image_only" and self.goal_supplied:
            raise ValueError("image_only input cannot supply a goal")
        return self


class VLMSample(StrictModel):
    """Auditable metadata for one independent model sample or failed attempt."""

    sample_id: str
    stage: Literal["inventory", "relations", "system_inventory"]
    model: str
    sample_index: int = Field(ge=0)
    temperature: float = Field(ge=0.0, allow_inf_nan=False)
    seed: Optional[int] = None
    prompt_sha256: str
    raw_response_sha256: Optional[str] = None
    status: Literal["valid", "invalid_json", "schema_error", "api_error"] = "valid"

    @field_validator("sample_id")
    @classmethod
    def validate_sample_id(cls, value: str) -> str:
        return _identifier(value, "sample id")

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        return _non_empty(value, "model")

    @field_validator("prompt_sha256")
    @classmethod
    def validate_prompt_hash(cls, value: str) -> str:
        if not SHA256_PATTERN.fullmatch(value):
            raise ValueError("prompt_sha256 must be a lowercase SHA-256 digest")
        return value

    @field_validator("raw_response_sha256")
    @classmethod
    def validate_response_hash(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not SHA256_PATTERN.fullmatch(value):
            raise ValueError("raw_response_sha256 must be a lowercase SHA-256 digest")
        return value

    @model_validator(mode="after")
    def validate_valid_response_hash(self) -> "VLMSample":
        if self.status == "valid" and self.raw_response_sha256 is None:
            raise ValueError("A valid sample requires raw_response_sha256")
        return self


class VLMEvidence(StrictModel):
    """A short, localized observation supporting one or more candidates."""

    evidence_id: str
    sample_id: str
    evidence_type: Literal[
        "full_image", "region", "occlusion", "instruction_span", "inventory"
    ]
    observation: str
    bbox_normalized: Optional[List[float]] = None

    @field_validator("evidence_id", "sample_id")
    @classmethod
    def validate_ids(cls, value: str, info) -> str:
        return _identifier(value, info.field_name)

    @field_validator("observation")
    @classmethod
    def validate_observation(cls, value: str) -> str:
        return _non_empty(value, "evidence observation")

    @field_validator("bbox_normalized")
    @classmethod
    def validate_bbox(cls, values: Optional[List[float]]) -> Optional[List[float]]:
        if values is None:
            return None
        if len(values) != 4:
            raise ValueError("bbox_normalized must contain four coordinates")
        if any(not math.isfinite(value) or value < 0.0 or value > 1.0 for value in values):
            raise ValueError("bbox_normalized coordinates must be finite and in [0, 1]")
        x_min, y_min, x_max, y_max = values
        if x_min >= x_max or y_min >= y_max:
            raise ValueError("bbox_normalized must have positive width and height")
        return values

    @model_validator(mode="after")
    def validate_region_bbox(self) -> "VLMEvidence":
        if self.evidence_type == "region" and self.bbox_normalized is None:
            raise ValueError("Region evidence requires bbox_normalized")
        return self


class _AuditedJudgment(StrictModel):
    """Common fields for a candidate persisted in a raw scene artifact."""

    candidate_id: str
    sample_id: str
    judgment: TruthValue
    confidence: Confidence = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    probabilities: TruthProbabilities
    evidence_ids: List[str]
    uncertainty_reason: Optional[str] = None

    @field_validator("candidate_id", "sample_id")
    @classmethod
    def validate_ids(cls, value: str, info) -> str:
        return _identifier(value, info.field_name)

    @field_validator("evidence_ids")
    @classmethod
    def validate_evidence_ids(cls, values: List[str]) -> List[str]:
        if len(values) != len(set(values)):
            raise ValueError("evidence_ids must be unique within a candidate")
        for value in values:
            _identifier(value, "evidence id")
        return values

    @field_validator("uncertainty_reason")
    @classmethod
    def normalize_reason(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        return _non_empty(value, "uncertainty_reason")

    @model_validator(mode="after")
    def validate_judgment(self) -> "_AuditedJudgment":
        expected = self.probabilities.for_judgment(self.judgment)
        if not math.isclose(self.confidence, expected, abs_tol=1e-6):
            raise ValueError(
                "confidence must equal the probability of the selected judgment"
            )
        if self.judgment == TruthValue.UNKNOWN and self.uncertainty_reason is None:
            raise ValueError("An unknown judgment requires uncertainty_reason")
        if self.judgment != TruthValue.UNKNOWN and not self.evidence_ids:
            raise ValueError("A true/false judgment requires evidence_ids")
        return self


class VLMExistenceJudgment(_AuditedJudgment):
    """Raw judgment that an entity is visibly present."""


class VLMCategoryJudgment(_AuditedJudgment):
    """Raw category hypothesis for an entity."""

    label: str

    @field_validator("label")
    @classmethod
    def validate_label(cls, value: str) -> str:
        return _identifier(value, "category label")


class VLMRoleJudgment(_AuditedJudgment):
    """Raw physical-role hypothesis; conflicting roles remain representable."""

    role: EntityRole


class VLMEntityCandidate(StrictModel):
    """One supplied or detected entity and its uncorrected judgments."""

    id: str
    origin: Literal["supplied_inventory", "vlm_detected"]
    existence: Optional[VLMExistenceJudgment] = None
    category_judgments: List[VLMCategoryJudgment] = Field(default_factory=list)
    role_judgments: List[VLMRoleJudgment] = Field(default_factory=list)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        return _identifier(value, "entity id")


class VLMRelationCandidate(_AuditedJudgment):
    """Persisted relation candidate with explicit raw ranking metadata."""

    kind: RelationKind
    subject: str
    target: str
    query_group: str
    rank: int = Field(ge=1)

    @field_validator("subject", "target")
    @classmethod
    def validate_references(cls, value: str) -> str:
        return _identifier(value, "relation entity reference")

    @field_validator("query_group")
    @classmethod
    def validate_query_group(cls, value: str) -> str:
        return _non_empty(value, "query_group")

    @model_validator(mode="after")
    def validate_location_group(self) -> "VLMRelationCandidate":
        expected = f"location:{self.subject}"
        if self.query_group != expected:
            raise ValueError(f"query_group must be {expected!r}")
        return self


class VLMPropertyCandidate(_AuditedJudgment):
    """Persisted non-spatial property candidate."""

    predicate: str
    arguments: List[str]

    @field_validator("predicate")
    @classmethod
    def validate_predicate(cls, value: str) -> str:
        return _identifier(value, "property predicate")

    @field_validator("arguments")
    @classmethod
    def validate_arguments(cls, values: List[str]) -> List[str]:
        if not values:
            raise ValueError("Property arguments must be non-empty")
        for value in values:
            _identifier(value, "property entity reference")
        return values


class RawVLMCandidateScene(StrictModel):
    """Auditable collection of raw candidates, before consistency inference."""

    schema_version: Literal["0.2"] = "0.2"
    stage: Literal["raw_vlm_candidates"] = "raw_vlm_candidates"
    scene_id: str
    source_task: Optional[str] = None
    input: VLMInputMetadata
    samples: List[VLMSample]
    evidence: List[VLMEvidence]
    entities: List[VLMEntityCandidate]
    relation_candidates: List[VLMRelationCandidate]
    property_candidates: List[VLMPropertyCandidate] = Field(default_factory=list)

    @field_validator("scene_id")
    @classmethod
    def validate_scene_id(cls, value: str) -> str:
        return _non_empty(value, "scene_id")

    @model_validator(mode="after")
    def validate_references(self) -> "RawVLMCandidateScene":
        sample_by_id = {sample.sample_id: sample for sample in self.samples}
        if len(sample_by_id) != len(self.samples):
            raise ValueError("Sample ids must be unique")
        evidence_by_id = {item.evidence_id: item for item in self.evidence}
        if len(evidence_by_id) != len(self.evidence):
            raise ValueError("Evidence ids must be unique")
        entity_ids = {entity.id for entity in self.entities}
        if len(entity_ids) != len(self.entities):
            raise ValueError("Entity ids must be unique")

        for item in self.evidence:
            if item.sample_id not in sample_by_id:
                raise ValueError(f"Evidence references unknown sample: {item.sample_id}")
            if (
                self.input.observation_scope == "image_only"
                and item.evidence_type == "instruction_span"
            ):
                raise ValueError("image_only scenes cannot contain instruction evidence")

        candidates: List[_AuditedJudgment] = []
        for entity in self.entities:
            if entity.existence is not None:
                candidates.append(entity.existence)
            candidates.extend(entity.category_judgments)
            candidates.extend(entity.role_judgments)
        candidates.extend(self.relation_candidates)
        candidates.extend(self.property_candidates)

        candidate_ids = [candidate.candidate_id for candidate in candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("Candidate ids must be globally unique")

        for candidate in candidates:
            sample = sample_by_id.get(candidate.sample_id)
            if sample is None:
                raise ValueError(
                    f"Candidate {candidate.candidate_id!r} references unknown sample"
                )
            if sample.status != "valid":
                raise ValueError(
                    f"Candidate {candidate.candidate_id!r} references a failed sample"
                )
            for evidence_id in candidate.evidence_ids:
                item = evidence_by_id.get(evidence_id)
                if item is None:
                    raise ValueError(
                        f"Candidate {candidate.candidate_id!r} references unknown evidence"
                    )
                if item.sample_id != candidate.sample_id:
                    raise ValueError(
                        f"Candidate {candidate.candidate_id!r} references evidence "
                        "from another sample"
                    )

        for relation in self.relation_candidates:
            missing = {relation.subject, relation.target} - entity_ids
            if missing:
                raise ValueError(
                    f"Relation {relation.candidate_id!r} references unknown entities: "
                    f"{sorted(missing)}"
                )
        for prop in self.property_candidates:
            missing = set(prop.arguments) - entity_ids
            if missing:
                raise ValueError(
                    f"Property {prop.candidate_id!r} references unknown entities: "
                    f"{sorted(missing)}"
                )

        ranks = [
            (candidate.sample_id, candidate.query_group, candidate.rank)
            for candidate in self.relation_candidates
        ]
        if len(ranks) != len(set(ranks)):
            raise ValueError("Relation ranks must be unique within each sample/query_group")
        return self


__all__ = [
    "RawVLMCandidateScene",
    "TruthProbabilities",
    "VLMEvidence",
    "VLMEntityCandidate",
    "VLMExistenceJudgment",
    "VLMCategoryJudgment",
    "VLMInputMetadata",
    "VLMInventoryEntity",
    "VLMInventoryOutput",
    "VLMPropertyCandidate",
    "VLMPropertyPrediction",
    "VLMRelationCandidate",
    "VLMRelationOutput",
    "VLMRelationPrediction",
    "VLMRoleJudgment",
    "VLMSample",
]
