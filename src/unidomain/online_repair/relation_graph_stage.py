"""Edge-blind visual review of direct physical-parent relations.

At its boundary this stage accepts a :class:`VisualRegionRequest`, then
projects it into a smaller :class:`RelationGraphRequest` containing only the
exact image receipt, gravity convention, object IDs, and type predicates.
Candidate-derived entity roles, region-stage control flags, PDDL, plans, and
candidate graph edges are not embedded in the inference view.  The reviewer
therefore describes a scene graph from pixels before any candidate relation
is compared with it.

The model output is a provenance-free draft.  The runtime binds ``producer``
to the configured agent after strict schema and request-context validation.
Downstream candidate comparison is deterministic and fail-closed: only a
matching, high-confidence, non-projection-only relation is independent strong
evidence.  Missing, ambiguous, weak, or conflicting observations are
``UNKNOWN`` rather than negative evidence.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Dict, List, Literal, Optional, Union

from pydantic import Field, field_validator, model_validator

from unidomain.online_repair.schemas import ArtifactReceipt, StrictModel
from unidomain.online_repair.structured_stage import (
    StructuredReviewAgent,
    StructuredReviewValidationError,
    _write_text_atomic_exclusive,
    run_structured_stage,
    structured_stage_attempt_count,
)
from unidomain.online_repair.visual_grounding import (
    GravityAxis,
    VisualImageReceipt,
    image_receipt,
)

if TYPE_CHECKING:
    from unidomain.online_repair.visual_stage import VisualRegionRequest


RelationKind = Literal[
    "direct_support",
    "inside",
    "rack_membership",
]
RelationEvidenceKind = Literal[
    "visible_contact",
    "front_occlusion",
    "enclosure",
    "rack_slot",
    "projection_only",
]
ParentAssignmentStatus = Literal[
    "RESOLVED",
    "AMBIGUOUS",
    "UNOBSERVED",
]
IndependentEvidenceStatus = Literal["PASS", "UNKNOWN"]
IndependentEvidenceReason = Literal[
    "strong_independent_evidence",
    "missing_child_observation",
    "relation_unobserved",
    "parent_ambiguous",
    "conflicting_parent_or_kind",
    "below_confidence_threshold",
    "projection_only",
    "evidence_kind_incompatible",
]


class RelationGraphEntitySpec(StrictModel):
    """Minimal entity description exposed to the relation reviewer."""

    object_id: str = Field(min_length=1)
    type_predicates: List[str] = Field(default_factory=list)

    @field_validator("type_predicates")
    @classmethod
    def validate_unique_types(cls, value: List[str]) -> List[str]:
        if len(value) != len(set(value)):
            raise ValueError("type_predicates must be unique")
        return value


class RelationGraphRequest(StrictModel):
    """Role-free, support-flag-free request for relation observation."""

    schema_version: Literal["unidomain-relation-graph-request-v1"]
    image: VisualImageReceipt
    gravity_axis: GravityAxis
    entities: List[RelationGraphEntitySpec]

    @model_validator(mode="after")
    def validate_entities(self) -> "RelationGraphRequest":
        object_ids = [entity.object_id for entity in self.entities]
        if not object_ids:
            raise ValueError("relation graph request cannot be empty")
        if len(object_ids) != len(set(object_ids)):
            raise ValueError("relation graph request entity IDs must be unique")
        return self


class PhysicalParentAssignment(StrictModel):
    """One entity's unique observed parent, or an explicit abstention."""

    child_id: str = Field(min_length=1)
    status: ParentAssignmentStatus
    parent_id: Optional[str] = None
    relation_kind: Optional[RelationKind] = None
    evidence_kind: Optional[RelationEvidenceKind] = None
    confidence: float = Field(ge=0.0, le=1.0)
    evidence_cues: List[str] = Field(default_factory=list)
    competing_parent_ids: List[str] = Field(default_factory=list)

    @field_validator("evidence_cues")
    @classmethod
    def validate_evidence_cues(cls, value: List[str]) -> List[str]:
        if any(not cue.strip() for cue in value):
            raise ValueError("evidence cues must be non-empty strings")
        return value

    @field_validator("competing_parent_ids")
    @classmethod
    def validate_competing_parents(cls, value: List[str]) -> List[str]:
        if len(value) != len(set(value)):
            raise ValueError("competing parent IDs must be unique")
        return value

    @model_validator(mode="after")
    def validate_assignment_shape(self) -> "PhysicalParentAssignment":
        relation_fields = (
            self.parent_id,
            self.relation_kind,
            self.evidence_kind,
        )
        if self.status == "RESOLVED":
            if any(value is None for value in relation_fields):
                raise ValueError(
                    "RESOLVED assignments require parent, relation, and "
                    "evidence kind"
                )
            if self.parent_id == self.child_id:
                raise ValueError("an entity cannot be its own physical parent")
            if self.competing_parent_ids:
                raise ValueError(
                    "RESOLVED assignments cannot retain competing parents"
                )
            if not self.evidence_cues:
                raise ValueError(
                    "RESOLVED assignments require at least one visible cue"
                )
            return self

        if any(value is not None for value in relation_fields):
            raise ValueError(
                f"{self.status} assignments cannot assert a parent relation"
            )
        if (
            self.status != "AMBIGUOUS"
            and self.competing_parent_ids
        ):
            raise ValueError(
                "only AMBIGUOUS assignments may list competing parents"
            )
        if self.child_id in self.competing_parent_ids:
            raise ValueError("an entity cannot be a competing parent of itself")
        return self


class RelationGraphObservationDraft(StrictModel):
    """Strict untrusted reviewer output without a producer field."""

    schema_version: Literal[
        "unidomain-relation-graph-observation-draft-v1"
    ]
    image: VisualImageReceipt
    gravity_axis: GravityAxis
    assignments: List[PhysicalParentAssignment]

    @model_validator(mode="after")
    def validate_unique_children(self) -> "RelationGraphObservationDraft":
        child_ids = [assignment.child_id for assignment in self.assignments]
        if len(child_ids) != len(set(child_ids)):
            raise ValueError("relation graph child IDs must be unique")
        return self


class RelationGraphObservation(StrictModel):
    """Runtime-bound independent relation graph for one exact image."""

    schema_version: Literal["unidomain-relation-graph-observation-v1"]
    image: VisualImageReceipt
    gravity_axis: GravityAxis
    producer: str = Field(min_length=1)
    assignments: List[PhysicalParentAssignment]

    @model_validator(mode="after")
    def validate_unique_children(self) -> "RelationGraphObservation":
        child_ids = [assignment.child_id for assignment in self.assignments]
        if len(child_ids) != len(set(child_ids)):
            raise ValueError("relation graph child IDs must be unique")
        return self


class CandidateRelationClaim(StrictModel):
    """Minimal candidate edge used only after independent observation."""

    claim_id: str = Field(min_length=1)
    child_id: str = Field(min_length=1)
    parent_id: str = Field(min_length=1)
    relation_kind: RelationKind

    @model_validator(mode="after")
    def validate_distinct_nodes(self) -> "CandidateRelationClaim":
        if self.child_id == self.parent_id:
            raise ValueError("candidate child and parent must differ")
        return self


class IndependentRelationEvidence(StrictModel):
    """Fail-closed deterministic comparison with one candidate relation."""

    schema_version: Literal["unidomain-independent-relation-evidence-v1"]
    claim_id: str
    status: IndependentEvidenceStatus
    reason: IndependentEvidenceReason
    observed_parent_id: Optional[str] = None
    observed_relation_kind: Optional[RelationKind] = None
    observed_evidence_kind: Optional[RelationEvidenceKind] = None
    observed_confidence: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    @model_validator(mode="after")
    def validate_verdict(self) -> "IndependentRelationEvidence":
        if self.status == "PASS":
            if self.reason != "strong_independent_evidence":
                raise ValueError("PASS requires strong independent evidence")
            if (
                self.observed_parent_id is None
                or self.observed_relation_kind is None
                or self.observed_evidence_kind is None
                or self.observed_confidence is None
            ):
                raise ValueError("PASS requires a complete observed relation")
            if self.observed_evidence_kind == "projection_only":
                raise ValueError("projection-only evidence cannot PASS")
            if not _relation_evidence_kind_is_compatible(
                relation_kind=self.observed_relation_kind,
                evidence_kind=self.observed_evidence_kind,
            ):
                raise ValueError(
                    "PASS evidence kind is incompatible with relation kind"
                )
        elif self.reason == "strong_independent_evidence":
            raise ValueError(
                "strong independent evidence must have PASS status"
            )
        return self


class RelationGraphCallAccounting(StrictModel):
    """Top-level call count and immutable receipts for one review run."""

    schema_version: Literal["unidomain-relation-graph-accounting-v1"]
    status: Literal["COMPLETE", "VALIDATION_EXHAUSTED"]
    model: str = Field(min_length=1)
    actual_vlm_calls: int = Field(ge=0)
    image: VisualImageReceipt
    artifacts: Dict[str, ArtifactReceipt]


@dataclass(frozen=True)
class RelationGraphStageResult:
    """Auditable result of one independent relation-graph review."""

    request: RelationGraphRequest
    observation: Optional[RelationGraphObservation]
    accounting: RelationGraphCallAccounting
    output_directory: Path
    actual_vlm_calls: int


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"


def _write_model(path: Path, value: StrictModel) -> None:
    _write_text_atomic_exclusive(
        path,
        _canonical_json(value.model_dump(mode="json")),
    )


def _artifact_receipt(*, root: Path, path: Path) -> ArtifactReceipt:
    return ArtifactReceipt(
        path=path.relative_to(root).as_posix(),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
    )


def build_relation_graph_request(
    request: VisualRegionRequest,
) -> RelationGraphRequest:
    """Strip candidate-derived roles and region-stage control flags."""

    return RelationGraphRequest(
        schema_version="unidomain-relation-graph-request-v1",
        image=request.image,
        gravity_axis=request.gravity_axis,
        entities=[
            RelationGraphEntitySpec(
                object_id=entity.object_id,
                type_predicates=list(entity.type_predicates),
            )
            for entity in request.entities
        ],
    )


def render_relation_graph_prompt(request: RelationGraphRequest) -> str:
    """Render a pixel-only prompt whose frozen input has no candidate edges."""

    schema = RelationGraphObservationDraft.model_json_schema()
    return (
        "Inspect the current physical scene in the supplied image. Return "
        "exactly one JSON object and no markdown.\n\n"
        "EDGE-BLIND INDEPENDENCE CONTRACT:\n"
        "- You receive only an exact image receipt, gravity direction, and "
        "entity roster. You do not receive any candidate scene-graph edge.\n"
        "- Do not reason from a task plan, desired goal, PDDL, action "
        "preconditions, or what a candidate repair would need to be true.\n"
        "- Report only the current scene graph independently visible in "
        "pixels. Never invent an occluded relation to make a task feasible.\n\n"
        "For every requested entity return exactly one assignment. Use "
        "RESOLVED only when one unique direct physical parent and relation "
        "kind is supported. direct_support means contact in the gravity "
        "direction; inside means visible enclosure; rack_membership means "
        "slot, rail, or front-occlusion evidence that the object physically "
        "occupies the rack. Plain 2-D bbox overlap or relative vertical "
        "position is projection_only, never strong contact/depth evidence. "
        "Use AMBIGUOUS when multiple parents or relation interpretations "
        "remain plausible, and list any known competitors. Use UNOBSERVED "
        "when the child itself cannot be "
        "uniquely observed or when no direct parent relation is observable "
        "within the requested roster. Do not force a parent for a table, "
        "rack, or other scene root.\n\n"
        "Allowed evidence_kind values are visible_contact, front_occlusion, "
        "enclosure, rack_slot, and projection_only. Confidence is confidence "
        "in the complete child-parent-kind assignment. Copy image, "
        "gravity_axis, and every entity object_id exactly. Do not add a "
        "producer field: provenance is bound by the runtime.\n\n"
        "FROZEN EDGE-FREE ENTITY REQUEST:\n"
        + request.model_dump_json(indent=2)
        + "\n\nOUTPUT JSON SCHEMA:\n"
        + json.dumps(schema, ensure_ascii=False, indent=2, sort_keys=True)
    )


def validate_relation_graph_context(
    *,
    request: RelationGraphRequest,
    observation: RelationGraphObservationDraft,
) -> List[str]:
    """Validate binding, roster, typed evidence semantics, and acyclicity."""

    feedback: List[str] = []
    if observation.image != request.image:
        feedback.append("image receipt must exactly match the frozen request")
    if observation.gravity_axis != request.gravity_axis:
        feedback.append("gravity_axis must exactly match the frozen request")

    expected = {entity.object_id for entity in request.entities}
    assignments = {
        assignment.child_id: assignment
        for assignment in observation.assignments
    }
    types_by_id = {
        entity.object_id: set(entity.type_predicates)
        for entity in request.entities
    }
    observed = set(assignments)
    missing = sorted(expected.difference(observed))
    extra = sorted(observed.difference(expected))
    if missing:
        feedback.append(f"missing requested entity assignments: {missing}")
    if extra:
        feedback.append(f"unexpected entity assignments: {extra}")

    for child_id in sorted(expected.intersection(observed)):
        assignment = assignments[child_id]
        if (
            assignment.parent_id is not None
            and assignment.parent_id not in expected
        ):
            feedback.append(
                f"{child_id} references unknown parent "
                f"{assignment.parent_id}"
            )
        unknown_competitors = sorted(
            set(assignment.competing_parent_ids).difference(expected)
        )
        if unknown_competitors:
            feedback.append(
                f"{child_id} references unknown competing parents: "
                f"{unknown_competitors}"
            )
        if assignment.status == "RESOLVED":
            assert assignment.relation_kind is not None
            assert assignment.evidence_kind is not None
            if (
                assignment.evidence_kind != "projection_only"
                and not _relation_evidence_kind_is_compatible(
                    relation_kind=assignment.relation_kind,
                    evidence_kind=assignment.evidence_kind,
                )
            ):
                feedback.append(
                    f"{child_id} uses evidence_kind "
                    f"{assignment.evidence_kind} incompatible with "
                    f"{assignment.relation_kind}"
                )
            if (
                assignment.relation_kind == "rack_membership"
                and assignment.parent_id in types_by_id
                and "rack" not in types_by_id[assignment.parent_id]
            ):
                feedback.append(
                    f"{child_id} assigns rack_membership to non-rack parent "
                    f"{assignment.parent_id}"
                )

    parent_by_child = {
        child_id: assignment.parent_id
        for child_id, assignment in assignments.items()
        if (
            child_id in expected
            and assignment.status == "RESOLVED"
            and assignment.parent_id in expected
        )
    }
    for start in sorted(parent_by_child):
        seen: Dict[str, int] = {}
        current = start
        while current in parent_by_child:
            if current in seen:
                feedback.append(
                    "resolved physical-parent graph contains a cycle "
                    f"reachable from {start}"
                )
                break
            seen[current] = len(seen)
            parent = parent_by_child[current]
            assert parent is not None
            current = parent
    return sorted(set(feedback))


def _relation_evidence_kind_is_compatible(
    *,
    relation_kind: RelationKind,
    evidence_kind: RelationEvidenceKind,
) -> bool:
    """Return whether a cue can physically support the asserted relation."""

    compatible = {
        "direct_support": {"visible_contact"},
        "inside": {"enclosure"},
        "rack_membership": {"rack_slot", "front_occlusion"},
    }
    return evidence_kind in compatible[relation_kind]


def evaluate_candidate_relation_evidence(
    *,
    claim: CandidateRelationClaim,
    observation: Optional[RelationGraphObservation],
    min_confidence: float = 0.80,
) -> IndependentRelationEvidence:
    """Return PASS only for a matching, strong, independent observed edge."""

    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be in [0, 1]")
    assignment = None
    if observation is not None:
        assignment = next(
            (
                item
                for item in observation.assignments
                if item.child_id == claim.child_id
            ),
            None,
        )
    if assignment is None:
        return IndependentRelationEvidence(
            schema_version="unidomain-independent-relation-evidence-v1",
            claim_id=claim.claim_id,
            status="UNKNOWN",
            reason="missing_child_observation",
        )

    observed = {
        "observed_parent_id": assignment.parent_id,
        "observed_relation_kind": assignment.relation_kind,
        "observed_evidence_kind": assignment.evidence_kind,
        "observed_confidence": assignment.confidence,
    }
    if assignment.status == "UNOBSERVED":
        return IndependentRelationEvidence(
            schema_version="unidomain-independent-relation-evidence-v1",
            claim_id=claim.claim_id,
            status="UNKNOWN",
            reason="relation_unobserved",
            **observed,
        )
    if assignment.status == "AMBIGUOUS":
        return IndependentRelationEvidence(
            schema_version="unidomain-independent-relation-evidence-v1",
            claim_id=claim.claim_id,
            status="UNKNOWN",
            reason="parent_ambiguous",
            **observed,
        )
    if (
        assignment.parent_id != claim.parent_id
        or assignment.relation_kind != claim.relation_kind
    ):
        return IndependentRelationEvidence(
            schema_version="unidomain-independent-relation-evidence-v1",
            claim_id=claim.claim_id,
            status="UNKNOWN",
            reason="conflicting_parent_or_kind",
            **observed,
        )
    if assignment.confidence < min_confidence:
        return IndependentRelationEvidence(
            schema_version="unidomain-independent-relation-evidence-v1",
            claim_id=claim.claim_id,
            status="UNKNOWN",
            reason="below_confidence_threshold",
            **observed,
        )
    if assignment.evidence_kind == "projection_only":
        return IndependentRelationEvidence(
            schema_version="unidomain-independent-relation-evidence-v1",
            claim_id=claim.claim_id,
            status="UNKNOWN",
            reason="projection_only",
            **observed,
        )
    assert assignment.relation_kind is not None
    assert assignment.evidence_kind is not None
    if not _relation_evidence_kind_is_compatible(
        relation_kind=assignment.relation_kind,
        evidence_kind=assignment.evidence_kind,
    ):
        return IndependentRelationEvidence(
            schema_version="unidomain-independent-relation-evidence-v1",
            claim_id=claim.claim_id,
            status="UNKNOWN",
            reason="evidence_kind_incompatible",
            **observed,
        )
    return IndependentRelationEvidence(
        schema_version="unidomain-independent-relation-evidence-v1",
        claim_id=claim.claim_id,
        status="PASS",
        reason="strong_independent_evidence",
        **observed,
    )


def _accounting_artifacts(
    *,
    output: Path,
    success: bool,
) -> Dict[str, ArtifactReceipt]:
    paths = {
        "request": output / "request.json",
        (
            "stage_manifest"
            if success
            else "failure_manifest"
        ): (
            output / "review_stage/stage_manifest.json"
            if success
            else output / "review_stage/failure_manifest.json"
        ),
    }
    if success:
        paths["observation"] = output / "observation.json"
    return {
        name: _artifact_receipt(root=output, path=path)
        for name, path in paths.items()
    }


def run_relation_graph_stage(
    *,
    request: VisualRegionRequest,
    image_path: Union[str, Path],
    agent: StructuredReviewAgent,
    output_directory: Union[str, Path],
    max_attempts: int = 3,
) -> RelationGraphStageResult:
    """Run one create-only, edge-blind relation-graph review stage."""

    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    if not agent.model.strip():
        raise ValueError("agent model must be a non-empty runtime identity")
    image = Path(image_path).expanduser().resolve()
    if not image.is_file():
        raise FileNotFoundError(image)
    relation_request = build_relation_graph_request(request)
    if image_receipt(image) != relation_request.image:
        raise ValueError(
            "image bytes/dimensions do not match VisualRegionRequest receipt"
        )

    output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    _write_model(output / "request.json", relation_request)
    stage_dir = output / "review_stage"
    observation: Optional[RelationGraphObservation] = None
    success = False
    try:
        stage = run_structured_stage(
            agent=agent,
            prompt=render_relation_graph_prompt(relation_request),
            inference_view=relation_request,
            image_path=image,
            validator=RelationGraphObservationDraft,
            stage_dir=stage_dir,
            max_attempts=max_attempts,
            semantic_validator=lambda candidate: (
                validate_relation_graph_context(
                    request=relation_request,
                    observation=candidate,
                )
            ),
        )
        draft = stage.validated
        observation = RelationGraphObservation(
            schema_version="unidomain-relation-graph-observation-v1",
            image=draft.image,
            gravity_axis=draft.gravity_axis,
            producer=agent.model,
            assignments=draft.assignments,
        )
        _write_model(output / "observation.json", observation)
        success = True
    except StructuredReviewValidationError:
        observation = None

    actual_calls = structured_stage_attempt_count(stage_dir)
    accounting = RelationGraphCallAccounting(
        schema_version="unidomain-relation-graph-accounting-v1",
        status="COMPLETE" if success else "VALIDATION_EXHAUSTED",
        model=agent.model,
        actual_vlm_calls=actual_calls,
        image=relation_request.image,
        artifacts=_accounting_artifacts(
            output=output,
            success=success,
        ),
    )
    _write_model(output / "call_accounting.json", accounting)
    return RelationGraphStageResult(
        request=relation_request,
        observation=observation,
        accounting=accounting,
        output_directory=output,
        actual_vlm_calls=actual_calls,
    )


__all__ = [
    "CandidateRelationClaim",
    "IndependentEvidenceReason",
    "IndependentEvidenceStatus",
    "IndependentRelationEvidence",
    "ParentAssignmentStatus",
    "PhysicalParentAssignment",
    "RelationEvidenceKind",
    "RelationGraphCallAccounting",
    "RelationGraphEntitySpec",
    "RelationGraphObservation",
    "RelationGraphObservationDraft",
    "RelationGraphRequest",
    "RelationGraphStageResult",
    "RelationKind",
    "build_relation_graph_request",
    "evaluate_candidate_relation_evidence",
    "render_relation_graph_prompt",
    "run_relation_graph_stage",
    "validate_relation_graph_context",
]
