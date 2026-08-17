"""Versioned contracts for Week-3 physical-belief resolution.

Unlike the frozen Week-1 ``OracleScene`` contract, a belief separates the
unique anchor entity from relation modes.  ``inside`` and ``direct_support``
may therefore coexist for one subject/anchor pair, while the downstream
planning projection remains a single, explicitly audited operational mode.
"""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Literal, Optional

from pydantic import Field, field_validator, model_validator

from unidomain.phygraph.schemas import (
    IDENTIFIER_PATTERN,
    EntityRole,
    OracleScene,
    RelationKind,
    StrictModel,
    TruthValue,
)


class ResolutionStatus(str, Enum):
    RESOLVED = "resolved"
    AMBIGUOUS = "ambiguous"
    UNOBSERVED = "unobserved"
    UNSUPPORTED = "unsupported"
    INCOMPATIBLE = "incompatible"


class ProjectionStatus(str, Enum):
    READY = "ready"
    ABSTAINED = "abstained"
    INFEASIBLE = "infeasible"


class RoleCatalogEntry(StrictModel):
    roles: List[EntityRole]
    roles_complete: bool = True

    @field_validator("roles")
    @classmethod
    def validate_roles(cls, values: List[EntityRole]) -> List[EntityRole]:
        if len(values) != len(set(values)):
            raise ValueError("Catalog roles must be unique")
        return values

    @model_validator(mode="after")
    def validate_complete_physical_class(self) -> "RoleCatalogEntry":
        physical_classes = {
            EntityRole.MOVABLE,
            EntityRole.FIXTURE,
            EntityRole.ROBOT,
        }.intersection(self.roles)
        if self.roles_complete and len(physical_classes) != 1:
            raise ValueError(
                "A complete catalog entry needs exactly one mobility class"
            )
        if (
            EntityRole.STABLE_SUPPORT_ROOT in self.roles
            and EntityRole.FIXTURE not in self.roles
        ):
            raise ValueError("A stable support root must be a fixture")
        return self


class CategoryRoleCatalog(StrictModel):
    schema_version: Literal["0.1"] = "0.1"
    catalog_id: str
    knowledge_source: Literal["project_development_ontology"]
    claim_scope: Literal["smoke_test_only"]
    construction_note: str
    categories: Dict[str, RoleCatalogEntry]
    unknown_category_roles: List[EntityRole] = Field(default_factory=list)
    unknown_category_roles_complete: bool = False

    @field_validator("construction_note")
    @classmethod
    def validate_construction_note(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("construction_note must be non-empty")
        return value

    @field_validator("catalog_id")
    @classmethod
    def validate_catalog_id(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError("catalog_id must be a PDDL-compatible identifier")
        return value

    @field_validator("categories")
    @classmethod
    def validate_categories(
        cls, values: Dict[str, RoleCatalogEntry]
    ) -> Dict[str, RoleCatalogEntry]:
        if not values:
            raise ValueError("Role catalog must define at least one category")
        for category in values:
            if not IDENTIFIER_PATTERN.fullmatch(category):
                raise ValueError(f"Invalid role-catalog category: {category!r}")
        return values


class TaskContextEntity(StrictModel):
    id: str
    category: str
    provenance: Literal["known_robot", "language_referent", "system_inventory"]
    observed: bool = False

    @field_validator("id", "category")
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid task-context identifier: {value!r}")
        return value


class Week3TaskContext(StrictModel):
    schema_version: Literal["0.1"] = "0.1"
    scene_id: str
    source_task: Optional[str] = None
    goal: str
    visible_inventory_complete: bool
    visible_inventory_provenance: str
    held_candidates_complete: bool
    held_candidates_provenance: str
    hand_state_provenance: str
    supplemental_entities: List[TaskContextEntity] = Field(default_factory=list)

    @field_validator("scene_id", "goal")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("scene_id and goal must be non-empty")
        return value

    @field_validator(
        "visible_inventory_provenance",
        "held_candidates_provenance",
        "hand_state_provenance",
    )
    @classmethod
    def validate_hand_provenance(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("hand_state_provenance must be non-empty")
        return value

    @model_validator(mode="after")
    def validate_unique_entities(self) -> "Week3TaskContext":
        ids = [entity.id for entity in self.supplemental_entities]
        if len(ids) != len(set(ids)):
            raise ValueError("Task-context supplemental ids must be unique")
        return self


class Week3ResolverConfig(StrictModel):
    schema_version: Literal["0.1"] = "0.1"
    config_id: str = "typed_global_consistency_v1"
    min_parent_probability: float = Field(default=0.5, ge=0.0, le=1.0)
    min_mode_probability: float = Field(default=0.5, ge=0.0, le=1.0)
    ambiguity_margin: float = Field(default=0.05, ge=0.0, le=1.0)
    max_assignments: int = Field(default=100000, ge=1)
    anchor_probability_aggregation: Literal["max"] = "max"
    hierarchical_anchor_policy: Literal["abstain"] = "abstain"
    require_known_target_capability: Literal[True] = True
    operational_mode_precedence: List[RelationKind] = Field(
        default_factory=lambda: [
            RelationKind.HELD,
            RelationKind.INSIDE,
            RelationKind.DIRECT_SUPPORT,
        ]
    )

    @field_validator("config_id")
    @classmethod
    def validate_config_id(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError("config_id must be a PDDL-compatible identifier")
        return value

    @field_validator("operational_mode_precedence")
    @classmethod
    def validate_precedence(
        cls, values: List[RelationKind]
    ) -> List[RelationKind]:
        if set(values) != set(RelationKind) or len(values) != len(set(values)):
            raise ValueError("Operational precedence must contain each relation kind once")
        return values


class Week3InputBinding(StrictModel):
    study_manifest_sha256: str
    candidate_path: str
    candidate_sha256: str
    run_manifest_sha256: str
    week2_release_manifest_sha256: str
    week2_input_manifest_sha256: Optional[str] = None
    role_catalog_sha256: str
    task_context_sha256: str
    resolver_config_sha256: str

    @field_validator(
        "candidate_sha256",
        "study_manifest_sha256",
        "run_manifest_sha256",
        "week2_release_manifest_sha256",
        "role_catalog_sha256",
        "task_context_sha256",
        "resolver_config_sha256",
    )
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("Input hashes must be lowercase SHA-256 digests")
        return value

    @field_validator("week2_input_manifest_sha256")
    @classmethod
    def validate_optional_sha256(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and (
            len(value) != 64
            or any(character not in "0123456789abcdef" for character in value)
        ):
            raise ValueError("Optional input hash must be a lowercase SHA-256 digest")
        return value


class ResolvedBeliefEntity(StrictModel):
    id: str
    categories: List[str]
    roles: List[EntityRole]
    roles_complete: bool
    observed: bool
    provenance: str
    role_provenance: str

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid resolved entity id: {value!r}")
        return value

    @field_validator("categories")
    @classmethod
    def validate_categories(cls, values: List[str]) -> List[str]:
        if not values or len(values) != len(set(values)):
            raise ValueError("Resolved entity categories must be non-empty and unique")
        return values

    @field_validator("roles")
    @classmethod
    def validate_roles(cls, values: List[EntityRole]) -> List[EntityRole]:
        if len(values) != len(set(values)):
            raise ValueError("Resolved entity roles must be unique")
        return values


class RelationModeEvidence(StrictModel):
    kind: RelationKind
    judgment: TruthValue
    true_probability: float = Field(ge=0.0, le=1.0)
    rank: int = Field(ge=1)
    candidate_ids: List[str]
    compatible: bool
    rejection_reason: Optional[str] = None

    @field_validator("candidate_ids")
    @classmethod
    def validate_candidate_ids(cls, values: List[str]) -> List[str]:
        if not values or len(values) != len(set(values)):
            raise ValueError("Mode evidence needs unique candidate ids")
        return values

    @model_validator(mode="after")
    def validate_compatibility(self) -> "RelationModeEvidence":
        if self.compatible and self.rejection_reason is not None:
            raise ValueError("Compatible mode cannot have a rejection reason")
        if not self.compatible and not self.rejection_reason:
            raise ValueError("Incompatible mode needs a rejection reason")
        return self


class AnchorCandidate(StrictModel):
    subject: str
    target: str
    modes: List[RelationModeEvidence]
    parent_probability: float = Field(ge=0.0, le=1.0)
    best_rank: int = Field(ge=1)
    type_compatible: bool
    selectable: bool
    rejection_reasons: List[str] = Field(default_factory=list)

    @field_validator("subject", "target")
    @classmethod
    def validate_refs(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid anchor reference: {value!r}")
        return value

    @model_validator(mode="after")
    def validate_modes(self) -> "AnchorCandidate":
        kinds = [mode.kind for mode in self.modes]
        if not kinds or len(kinds) != len(set(kinds)):
            raise ValueError("Anchor modes must be non-empty and kind-unique")
        if not self.selectable and not self.rejection_reasons:
            raise ValueError("A non-selectable anchor needs a rejection reason")
        if self.selectable and not self.type_compatible:
            raise ValueError("A selectable anchor must be type-compatible")
        return self


class AnchorAlternative(StrictModel):
    target: str
    modes: List[RelationKind]
    parent_probability: float = Field(ge=0.0, le=1.0)
    best_rank: int = Field(ge=1)

    @field_validator("target")
    @classmethod
    def validate_target(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid alternative target: {value!r}")
        return value


class AnchorResolution(StrictModel):
    subject: str
    status: ResolutionStatus
    selected_target: Optional[str] = None
    selected_modes: List[RelationKind] = Field(default_factory=list)
    operational_mode: Optional[RelationKind] = None
    anchor_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    operational_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    alternatives: List[AnchorAlternative] = Field(default_factory=list)
    reason: str

    @field_validator("subject")
    @classmethod
    def validate_subject(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid resolution subject: {value!r}")
        return value

    @field_validator("selected_target")
    @classmethod
    def validate_selected_target(cls, value: Optional[str]) -> Optional[str]:
        if value is not None and not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid selected target: {value!r}")
        return value

    @model_validator(mode="after")
    def validate_status_fields(self) -> "AnchorResolution":
        if len(self.selected_modes) != len(set(self.selected_modes)):
            raise ValueError("Selected relation modes must be unique")
        alternative_targets = [item.target for item in self.alternatives]
        if len(alternative_targets) != len(set(alternative_targets)):
            raise ValueError("Anchor alternatives must be target-unique")
        if self.status == ResolutionStatus.RESOLVED:
            if (
                self.selected_target is None
                or not self.selected_modes
                or self.operational_mode not in self.selected_modes
                or self.anchor_confidence is None
                or self.operational_confidence is None
            ):
                raise ValueError("Resolved anchor requires target, modes, operation, confidence")
        elif (
            self.selected_target is not None
            or self.selected_modes
            or self.operational_mode is not None
            or self.anchor_confidence is not None
            or self.operational_confidence is not None
        ):
            raise ValueError("Unresolved anchors cannot expose a selected parent")
        if not self.reason.strip():
            raise ValueError("Anchor resolution reason must be non-empty")
        return self


class ConstraintTraceEntry(StrictModel):
    rule: str
    outcome: Literal["accepted", "rejected", "abstained", "diagnostic"]
    subject: str
    target: Optional[str] = None
    detail: str
    candidate_ids: List[str] = Field(default_factory=list)


class SolverDiagnostics(StrictModel):
    strategy: Literal[
        "local_top1",
        "typed_local_anchor",
        "global_consistency",
    ]
    enumerated_assignments: int = Field(ge=0)
    feasible_assignments: int = Field(ge=0)
    best_score: Optional[float] = None
    near_optimal_assignment_count: int = Field(ge=0)
    truncated: bool = False


class PhysicalBeliefScene(StrictModel):
    schema_version: Literal["0.3"] = "0.3"
    stage: Literal["consistent_physical_belief"] = "consistent_physical_belief"
    scene_id: str
    source_task: Optional[str] = None
    role_catalog_id: str
    resolver_config_id: str
    input_binding: Week3InputBinding
    goal_conditioned: Literal[False] = False
    relation_output_semantics: Literal["sparse_candidates"] = "sparse_candidates"
    missing_candidate_semantics: Literal["not_proposed"] = "not_proposed"
    entities: List[ResolvedBeliefEntity]
    anchor_candidates: List[AnchorCandidate]
    resolutions: List[AnchorResolution]
    constraint_trace: List[ConstraintTraceEntry]
    diagnostics: SolverDiagnostics

    @model_validator(mode="after")
    def validate_references(self) -> "PhysicalBeliefScene":
        entity_ids = {entity.id for entity in self.entities}
        if len(entity_ids) != len(self.entities):
            raise ValueError("Physical belief entity ids must be unique")
        anchor_keys = [(item.subject, item.target) for item in self.anchor_candidates]
        if len(anchor_keys) != len(set(anchor_keys)):
            raise ValueError("Anchor candidates must be unique by subject/target")
        for item in self.anchor_candidates:
            if {item.subject, item.target} - entity_ids:
                raise ValueError("Anchor candidate references an unknown entity")
        subjects = [resolution.subject for resolution in self.resolutions]
        if len(subjects) != len(set(subjects)):
            raise ValueError("Anchor resolutions must be unique by subject")
        if set(subjects) - entity_ids:
            raise ValueError("Anchor resolution references an unknown entity")
        resolution_by_subject = {
            resolution.subject: resolution for resolution in self.resolutions
        }
        missing_movable = {
            entity.id
            for entity in self.entities
            if EntityRole.MOVABLE in entity.roles
            and entity.id not in resolution_by_subject
        }
        if missing_movable:
            raise ValueError(
                f"Movable entities lack anchor resolutions: {sorted(missing_movable)}"
            )
        anchor_by_key = {
            (anchor.subject, anchor.target): anchor
            for anchor in self.anchor_candidates
        }
        for resolution in self.resolutions:
            unknown_alternatives = {
                item.target for item in resolution.alternatives
            } - entity_ids
            if unknown_alternatives:
                raise ValueError(
                    "Anchor alternatives reference unknown entities: "
                    f"{sorted(unknown_alternatives)}"
                )
            if resolution.status != ResolutionStatus.RESOLVED:
                continue
            assert resolution.selected_target is not None
            anchor = anchor_by_key.get(
                (resolution.subject, resolution.selected_target)
            )
            if anchor is None:
                raise ValueError("Resolved parent has no matching anchor candidate")
            available_modes = {
                mode.kind
                for mode in anchor.modes
                if mode.compatible and mode.judgment == TruthValue.TRUE
            }
            if not set(resolution.selected_modes).issubset(available_modes):
                raise ValueError(
                    "Resolved modes lack compatible asserted-true evidence"
                )
        return self


class ProjectionCompletenessCertificate(StrictModel):
    inventory_complete: Literal[True] = True
    all_locatable_entities_resolved: Literal[True] = True
    held_candidates_complete: Literal[True] = True
    incoming_support_basis: Literal[
        "closed_inventory_unique_anchor_for_every_locatable_entity"
    ] = "closed_inventory_unique_anchor_for_every_locatable_entity"
    visible_inventory_provenance: str
    held_candidates_provenance: str
    hand_state_provenance: str


class PlanningProjection(StrictModel):
    schema_version: Literal["0.1"] = "0.1"
    status: ProjectionStatus
    blockers: List[str]
    scene: Optional[OracleScene] = None
    completeness_certificate: Optional[ProjectionCompletenessCertificate] = None

    @model_validator(mode="after")
    def validate_projection(self) -> "PlanningProjection":
        if self.status == ProjectionStatus.READY:
            if (
                self.scene is None
                or self.blockers
                or self.completeness_certificate is None
            ):
                raise ValueError(
                    "Ready projection requires a scene, certificate, and no blockers"
                )
        elif self.scene is not None or self.completeness_certificate is not None:
            raise ValueError(
                "Non-ready projection cannot expose a scene or completeness certificate"
            )
        return self


__all__ = [
    "AnchorCandidate",
    "AnchorResolution",
    "CategoryRoleCatalog",
    "ConstraintTraceEntry",
    "PhysicalBeliefScene",
    "PlanningProjection",
    "ProjectionCompletenessCertificate",
    "ProjectionStatus",
    "ResolutionStatus",
    "Week3InputBinding",
    "Week3ResolverConfig",
    "Week3TaskContext",
]
