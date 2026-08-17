"""Reconcile reviewed stacks with independently observed scene geometry.

The physical reviewer can reverse a visually ordered stack or mistake a broad
scene fixture for the stack's immediate root support.  For example, a tower
standing on a table may be described as standing on a nearby drawer, or the
visible workspace may be called the room floor.

This module resolves that *before* PDDL reconstruction.  It consumes no task
identifier, plan, candidate PDDL state, or expected answer.  The only spatial
input is an independently produced :class:`VisualGroundingObservation`.
Replacements are deliberately conservative:

* an ordered chain is changed only when complete, strong pixel boxes uniquely
  establish every consecutive contact;
* only bottoms of verified ordered chains (or structurally equivalent stack
  roots) are eligible for scene-surface replacement;
* a replacement needs a unique, pixel-localized supporting surface;
* the same scene surface must independently support multiple stack roots; and
* ambiguity produces an auditable abstention, never a guessed parent.

The result carries semantic hashes for every input and either a complete
reconciled ``PhysicalStateReview`` or no review at all.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Set, Tuple

from pydantic import Field, field_validator, model_validator

from physemrepair.color_regions import AdaptiveColorRegionResult
from physemrepair.models import (
    DirectLocationDecision,
    PhysicalReviewInput,
    PhysicalStateReview,
    StrictModel,
)
from physemrepair.physical_contract import PhysicalSemanticContract
from physemrepair.relation_fusion import RelationReviewQualityContext
from physemrepair.relation_graph_review import (
    PhysicalParentAssignment,
    RelationGraphObservation,
    RelationGraphRequest,
    validate_relation_graph_context,
)
from physemrepair.visual_grounding_verifier import (
    GravityAxis,
    NormalizedBox,
    NormalizedSupportSegment,
    VisualEntityObservation,
    VisualGroundingObservation,
    VisualGroundingPolicy,
)

CandidateStatus = Literal["SUPPORTED", "UNSUPPORTED", "UNKNOWN"]
RootDisposition = Literal["KEPT", "REPLACED", "ABSTAINED"]
ChainDisposition = Literal["KEPT", "REORDERED", "ABSTAINED"]
ReconciliationStatus = Literal[
    "NOT_APPLICABLE",
    "UNCHANGED",
    "RECONCILED",
    "ABSTAINED",
]
ParentKind = Literal["direct_support", "floor_support"]


class SceneSurfaceReconciliationPolicy(StrictModel):
    """Task-independent thresholds beyond the shared visual policy."""

    schema_version: Literal["unidomain-scene-surface-reconciliation-policy-v1"]
    policy_id: str = "unidomain_scene_surface_reconciliation_v1"
    min_replacement_root_consensus: int = Field(default=2, ge=2)
    max_consensus_surface_spread: float = Field(default=30.0, ge=0.0, le=1000.0)


class SurfaceCandidateEvidence(StrictModel):
    """Deterministic geometry result for one possible root support."""

    kind: ParentKind
    target: Optional[str] = None
    status: CandidateStatus
    confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    contact_gap: Optional[float] = Field(default=None, ge=0.0, le=1000.0)
    signed_contact_gap: Optional[float] = Field(default=None, ge=-1000.0, le=1000.0)
    orthogonal_overlap: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    direction_delta: Optional[float] = Field(default=None, ge=-2000.0, le=2000.0)
    surface_coordinate: Optional[float] = Field(default=None, ge=-1000.0, le=1000.0)
    reason: str

    @model_validator(mode="after")
    def validate_parent_shape(self) -> "SurfaceCandidateEvidence":
        if (self.kind == "direct_support") != (self.target is not None):
            raise ValueError("only a direct-support candidate names a target")
        measurements = (
            self.contact_gap,
            self.signed_contact_gap,
            self.orthogonal_overlap,
            self.direction_delta,
            self.surface_coordinate,
        )
        if self.status == "SUPPORTED" and (
            self.confidence is None or any(value is None for value in measurements)
        ):
            raise ValueError(
                "supported candidates require confidence and complete geometry"
            )
        return self


class RootSupportReconciliation(StrictModel):
    """One stack root's original decision, evidence, and final disposition."""

    subject: str
    original_kind: ParentKind
    original_target: Optional[str] = None
    candidates: List[SurfaceCandidateEvidence]
    disposition: RootDisposition
    selected_kind: Optional[ParentKind] = None
    selected_target: Optional[str] = None
    reason: str

    @model_validator(mode="after")
    def validate_disposition(self) -> "RootSupportReconciliation":
        if (self.original_kind == "direct_support") != (self.original_target is not None):
            raise ValueError("only original direct support names a target")
        if self.disposition == "ABSTAINED":
            if self.selected_kind is not None or self.selected_target is not None:
                raise ValueError("an abstained root cannot select a parent")
            return self
        if self.selected_kind is None:
            raise ValueError("a kept or replaced root must select a parent")
        if (self.selected_kind == "direct_support") != (self.selected_target is not None):
            raise ValueError("only selected direct support names a target")
        changed = (self.original_kind, self.original_target) != (
            self.selected_kind,
            self.selected_target,
        )
        if changed != (self.disposition == "REPLACED"):
            raise ValueError("root disposition disagrees with selected parent")
        return self


class ChainContactEvidence(StrictModel):
    """Strong bbox geometry for one consecutive upper/lower pair."""

    upper: str
    lower: str
    status: CandidateStatus
    contact_gap: Optional[float] = Field(default=None, ge=0.0, le=1000.0)
    orthogonal_overlap: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    direction_delta: Optional[float] = Field(
        default=None,
        ge=-2000.0,
        le=2000.0,
    )
    reason: str


class ChainOrderReconciliation(StrictModel):
    """One reviewed chain's original order and geometry-selected order."""

    chain_index: int = Field(ge=0)
    original_top_to_bottom: List[str] = Field(min_length=2)
    selected_top_to_bottom: Optional[List[str]] = None
    contacts: List[ChainContactEvidence] = Field(default_factory=list)
    disposition: ChainDisposition
    reason: str

    @model_validator(mode="after")
    def validate_disposition(self) -> "ChainOrderReconciliation":
        if self.disposition == "ABSTAINED":
            if self.selected_top_to_bottom is not None:
                raise ValueError("an abstained chain cannot expose a selected order")
            return self
        if self.selected_top_to_bottom is None:
            raise ValueError("a kept or reordered chain needs a selected order")
        if set(self.selected_top_to_bottom) != set(self.original_top_to_bottom):
            raise ValueError("chain reconciliation cannot change membership")
        changed = self.selected_top_to_bottom != self.original_top_to_bottom
        if changed != (self.disposition == "REORDERED"):
            raise ValueError("chain disposition disagrees with selected order")
        return self


class SceneSurfaceReconciliationResult(StrictModel):
    """Fail-closed, input-bound output of scene/root support reconciliation."""

    schema_version: Literal["unidomain-scene-surface-reconciliation-result-v1"]
    status: ReconciliationStatus
    review_input_semantic_sha256: str
    source_review_semantic_sha256: str
    observation_semantic_sha256: str
    quality_context_semantic_sha256: str
    contract_semantic_sha256: str
    visual_policy_semantic_sha256: str
    reconciliation_policy_semantic_sha256: str
    adaptive_color_regions_semantic_sha256: Optional[str] = None
    relation_request_semantic_sha256: Optional[str] = None
    relation_observation_semantic_sha256: Optional[str] = None
    relation_review_recommended: bool = False
    relation_review_subject_ids: List[str] = Field(default_factory=list)
    chain_results: List[ChainOrderReconciliation] = Field(default_factory=list)
    root_results: List[RootSupportReconciliation] = Field(default_factory=list)
    reconciled_review: Optional[PhysicalStateReview] = None
    change_log: List[str] = Field(default_factory=list)
    blockers: List[str] = Field(default_factory=list)

    @field_validator(
        "review_input_semantic_sha256",
        "source_review_semantic_sha256",
        "observation_semantic_sha256",
        "quality_context_semantic_sha256",
        "contract_semantic_sha256",
        "visual_policy_semantic_sha256",
        "reconciliation_policy_semantic_sha256",
        "adaptive_color_regions_semantic_sha256",
        "relation_request_semantic_sha256",
        "relation_observation_semantic_sha256",
    )
    @classmethod
    def validate_sha256(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("semantic SHA256 must be lowercase hexadecimal")
        return value

    @model_validator(mode="after")
    def validate_result(self) -> "SceneSurfaceReconciliationResult":
        if (
            self.relation_request_semantic_sha256 is None
        ) != (
            self.relation_observation_semantic_sha256 is None
        ):
            raise ValueError(
                "relation request and observation hashes must be paired"
            )
        if len(self.relation_review_subject_ids) != len(
            set(self.relation_review_subject_ids)
        ):
            raise ValueError("relation-review subject IDs must be unique")
        if self.relation_review_recommended != bool(
            self.relation_review_subject_ids
        ):
            raise ValueError(
                "relation-review recommendation requires exact subject IDs"
            )
        if self.relation_review_recommended and self.status != "ABSTAINED":
            raise ValueError(
                "relation review is recommended only for an abstained result"
            )
        chain_indexes = [result.chain_index for result in self.chain_results]
        if len(chain_indexes) != len(set(chain_indexes)):
            raise ValueError("chain reconciliation indexes must be unique")
        subjects = [result.subject for result in self.root_results]
        if len(subjects) != len(set(subjects)):
            raise ValueError("root reconciliation subjects must be unique")
        abstained = any(
            result.disposition == "ABSTAINED"
            for result in [*self.chain_results, *self.root_results]
        )
        changed = any(
            result.disposition == "REORDERED" for result in self.chain_results
        ) or any(
            result.disposition == "REPLACED" for result in self.root_results
        )
        expected: ReconciliationStatus
        if self.blockers and self.reconciled_review is None:
            expected = "ABSTAINED"
        elif not self.chain_results and not self.root_results:
            expected = "NOT_APPLICABLE"
        elif abstained:
            expected = "ABSTAINED"
        elif changed:
            expected = "RECONCILED"
        else:
            expected = "UNCHANGED"
        if self.status != expected:
            raise ValueError(f"reconciliation status must be {expected}")
        if expected == "ABSTAINED":
            if self.reconciled_review is not None or not self.blockers:
                raise ValueError("abstention requires blockers and cannot expose a review")
        elif self.reconciled_review is None or self.blockers:
            raise ValueError("non-abstained reconciliation requires a review and no blockers")
        if expected == "RECONCILED" and not self.change_log:
            raise ValueError("a reconciled result requires a change log")
        if expected != "RECONCILED" and self.change_log:
            raise ValueError("only a reconciled result may contain changes")
        return self


@dataclass(frozen=True)
class _Axes:
    gravity: Tuple[float, float]
    perpendicular: Tuple[float, float]


@dataclass(frozen=True)
class _PreliminaryRoot:
    subject: str
    original_kind: ParentKind
    original_target: Optional[str]
    candidates: Tuple[SurfaceCandidateEvidence, ...]
    selected: Optional[SurfaceCandidateEvidence]
    blocker: Optional[str]


@dataclass(frozen=True)
class _ChainCanonicalization:
    review: Optional[PhysicalStateReview]
    results: Tuple[ChainOrderReconciliation, ...]
    change_log: Tuple[str, ...]
    blockers: Tuple[str, ...]


def _semantic_sha256(value: StrictModel) -> str:
    content = json.dumps(
        value.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def _surface_basis_is_only_workspace_hypothesis(
    basis: str,
) -> bool:
    tokens = {
        token.strip()
        for token in basis.split("+")
        if token.strip()
    }
    workspace_tokens = {
        "surface:numpy-pillow-adaptive-color-v1",
        "surface_hypothesis:numpy-pillow-adaptive-color-v1",
    }
    if not tokens.intersection(workspace_tokens):
        return False
    independent_surface_tokens = {
        token
        for token in tokens
        if token.startswith("surface:")
        and token
        != "surface:numpy-pillow-adaptive-color-v1"
    }
    return not independent_surface_tokens


def _axes(axis: GravityAxis) -> _Axes:
    return {
        "positive_y": _Axes((0.0, 1.0), (1.0, 0.0)),
        "negative_y": _Axes((0.0, -1.0), (1.0, 0.0)),
        "positive_x": _Axes((1.0, 0.0), (0.0, 1.0)),
        "negative_x": _Axes((-1.0, 0.0), (0.0, 1.0)),
    }[axis]


def _project(point: Tuple[float, float], axis: Tuple[float, float]) -> float:
    return point[0] * axis[0] + point[1] * axis[1]


def _box_interval(
    box: NormalizedBox,
    axis: Tuple[float, float],
) -> Tuple[float, float]:
    values = [
        _project(point, axis)
        for point in (
            (box.x_min, box.y_min),
            (box.x_min, box.y_max),
            (box.x_max, box.y_min),
            (box.x_max, box.y_max),
        )
    ]
    return min(values), max(values)


def _segment_intervals(
    segment: NormalizedSupportSegment,
    axes: _Axes,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    points = (
        (segment.start.x, segment.start.y),
        (segment.end.x, segment.end.y),
    )
    gravity_values = [_project(point, axes.gravity) for point in points]
    perpendicular_values = [_project(point, axes.perpendicular) for point in points]
    return (
        (min(gravity_values), max(gravity_values)),
        (min(perpendicular_values), max(perpendicular_values)),
    )


def _interval_coverage(
    subject: Tuple[float, float],
    surface: Tuple[float, float],
) -> float:
    overlap = max(0.0, min(subject[1], surface[1]) - max(subject[0], surface[0]))
    width = subject[1] - subject[0]
    return overlap / width if width > 0.0 else 0.0


def _segment_is_usable(
    *,
    segment: NormalizedSupportSegment,
    observation: VisualGroundingObservation,
    axes: _Axes,
    policy: VisualGroundingPolicy,
) -> bool:
    dx_normalized = segment.end.x - segment.start.x
    dy_normalized = segment.end.y - segment.start.y
    dx_pixels = dx_normalized * observation.image.width / 1000.0
    dy_pixels = dy_normalized * observation.image.height / 1000.0
    length_normalized = math.hypot(dx_normalized, dy_normalized)
    length_pixels = math.hypot(dx_pixels, dy_pixels)
    gravity_pixels = abs(_project((dx_pixels, dy_pixels), axes.gravity))
    perpendicular_pixels = abs(_project((dx_pixels, dy_pixels), axes.perpendicular))
    perpendicular_normalized = abs(
        _project(
            (dx_normalized, dy_normalized),
            axes.perpendicular,
        )
    )
    tilt = math.degrees(math.atan2(gravity_pixels, perpendicular_pixels))
    return (
        length_pixels >= policy.min_surface_length_pixels
        and length_normalized >= policy.min_surface_length_normalized
        and perpendicular_pixels >= policy.min_surface_orthogonal_projection_pixels
        and perpendicular_normalized >= policy.min_surface_orthogonal_projection_normalized
        and tilt <= policy.max_surface_tilt
    )


def _segment_inside_box(
    segment: NormalizedSupportSegment,
    box: NormalizedBox,
) -> bool:
    return all(
        box.x_min <= point.x <= box.x_max and box.y_min <= point.y <= box.y_max
        for point in (segment.start, segment.end)
    )


def _candidate_from_surfaces(
    *,
    subject: VisualEntityObservation,
    kind: ParentKind,
    target: Optional[VisualEntityObservation],
    surfaces: Sequence[NormalizedSupportSegment],
    observation: VisualGroundingObservation,
    subject_bbox_is_strong: bool,
    visual_policy: VisualGroundingPolicy,
    target_bbox_is_strong: bool = False,
    surface_is_strong: bool = False,
) -> SurfaceCandidateEvidence:
    target_id = None if target is None else target.object_id
    if subject.status != "VISIBLE" or subject.bbox is None:
        return SurfaceCandidateEvidence(
            kind=kind,
            target=target_id,
            status="UNKNOWN",
            reason="stack root has no complete, uniquely localized pixel region",
        )
    if subject.confidence < visual_policy.min_identity_confidence:
        return SurfaceCandidateEvidence(
            kind=kind,
            target=target_id,
            status="UNKNOWN",
            confidence=subject.confidence,
            reason="stack-root identity confidence is below visual policy",
        )
    if not subject_bbox_is_strong:
        return SurfaceCandidateEvidence(
            kind=kind,
            target=target_id,
            status="UNKNOWN",
            confidence=subject.confidence,
            reason="stack-root bbox lacks independent detector or mask provenance",
        )
    if target is not None:
        if target.status != "VISIBLE" or target.bbox is None:
            return SurfaceCandidateEvidence(
                kind=kind,
                target=target_id,
                status="UNKNOWN",
                reason="candidate fixture has no complete, uniquely localized pixel region",
            )
        confidence = min(subject.confidence, target.confidence)
        if target.confidence < visual_policy.min_identity_confidence:
            return SurfaceCandidateEvidence(
                kind=kind,
                target=target_id,
                status="UNKNOWN",
                confidence=confidence,
                reason="candidate-fixture identity confidence is below visual policy",
            )
    else:
        confidence = subject.confidence

    axes = _axes(observation.gravity_axis)
    subject_gravity = _box_interval(subject.bbox, axes.gravity)
    subject_perpendicular = _box_interval(subject.bbox, axes.perpendicular)
    if target is not None and target_bbox_is_strong:
        target_perpendicular = _box_interval(target.bbox, axes.perpendicular)
        bbox_overlap = _interval_coverage(subject_perpendicular, target_perpendicular)
        if bbox_overlap < visual_policy.min_orthogonal_overlap:
            return SurfaceCandidateEvidence(
                kind=kind,
                target=target_id,
                status="UNSUPPORTED",
                confidence=confidence,
                orthogonal_overlap=bbox_overlap,
                reason="candidate fixture bbox is perpendicular-disjoint from the stack root",
            )

    if not surface_is_strong:
        return SurfaceCandidateEvidence(
            kind=kind,
            target=target_id,
            status="UNKNOWN",
            confidence=confidence,
            reason="candidate surface lacks independent pixel-derived provenance",
        )

    usable = [
        segment
        for segment in surfaces
        if (
            (target is None or _segment_inside_box(segment, target.bbox))
            and _segment_is_usable(
                segment=segment,
                observation=observation,
                axes=axes,
                policy=visual_policy,
            )
        )
    ]
    if not usable:
        return SurfaceCandidateEvidence(
            kind=kind,
            target=target_id,
            status="UNKNOWN",
            confidence=confidence,
            reason="candidate has no usable, pixel-localized support surface",
        )

    candidates: List[Tuple[float, float, float, float, float]] = []
    for segment in usable:
        gravity_interval, perpendicular_interval = _segment_intervals(
            segment,
            axes,
        )
        surface_coordinate = sum(gravity_interval) / 2.0
        signed_gap = surface_coordinate - subject_gravity[1]
        contact_gap = abs(signed_gap)
        overlap = _interval_coverage(
            subject_perpendicular,
            perpendicular_interval,
        )
        direction_delta = surface_coordinate - sum(subject_gravity) / 2.0
        candidates.append(
            (
                contact_gap,
                -overlap,
                signed_gap,
                direction_delta,
                surface_coordinate,
            )
        )
    contact_gap, negative_overlap, signed_gap, direction_delta, surface_coordinate = min(candidates)
    overlap = -negative_overlap
    supported = (
        overlap >= visual_policy.min_orthogonal_overlap
        and contact_gap <= visual_policy.max_contact_gap
        and direction_delta > visual_policy.direction_margin
        and (kind != "floor_support" or signed_gap >= 0.0)
    )
    return SurfaceCandidateEvidence(
        kind=kind,
        target=target_id,
        status="SUPPORTED" if supported else "UNSUPPORTED",
        confidence=confidence,
        contact_gap=contact_gap,
        signed_contact_gap=signed_gap,
        orthogonal_overlap=overlap,
        direction_delta=direction_delta,
        surface_coordinate=surface_coordinate,
        reason=(
            "stack-root boundary contacts this candidate surface under the frozen geometry policy"
            if supported
            else "candidate surface fails contact, projection, direction, or floor-side geometry"
        ),
    )


def _types_by_object(
    *,
    review_input: PhysicalReviewInput,
    review: PhysicalStateReview,
) -> Dict[str, Set[str]]:
    result = {
        entry.object_id: set(entry.type_predicates)
        for entry in review_input.entity_roster
    }
    for fixture in review.added_fixtures:
        result.setdefault(fixture.object_id, set()).add(fixture.type_predicate)
    return result


def _eligible_roots(
    *,
    review: PhysicalStateReview,
    stable_roots: Set[str],
) -> Tuple[List[str], List[str]]:
    decisions = {decision.subject: decision for decision in review.decisions}
    eligible: Set[str] = set()
    blockers: List[str] = []
    for chain in review.ordered_support_chains:
        subject = chain.top_to_bottom[-1]
        decision = decisions.get(subject)
        if decision is None or decision.status != "resolved":
            blockers.append(f"ordered support chain root {subject} has no resolved decision")
            continue
        expected = (chain.root_kind, chain.root_target)
        actual = (decision.kind, decision.target)
        if actual != expected:
            blockers.append(
                f"ordered support chain root {subject} disagrees with its decision: "
                f"{expected} != {actual}"
            )
            continue
        if decision.kind == "floor_support" or (
            decision.kind == "direct_support" and decision.target in stable_roots
        ):
            eligible.add(subject)

    # Recover the same structural notion when an upstream producer omitted
    # ordered chains: a stack root directly supports at least one other
    # reviewed object and itself terminates at a stable scene surface.
    direct_targets = {
        decision.target
        for decision in review.decisions
        if decision.status == "resolved"
        and decision.kind == "direct_support"
        and decision.target is not None
    }
    for decision in review.decisions:
        if decision.subject not in direct_targets or decision.status != "resolved":
            continue
        if decision.kind == "floor_support" or (
            decision.kind == "direct_support" and decision.target in stable_roots
        ):
            eligible.add(decision.subject)
    return sorted(eligible), blockers


def _select_supported_candidate(
    *,
    subject: str,
    candidates: Sequence[SurfaceCandidateEvidence],
    visual_policy: VisualGroundingPolicy,
) -> Tuple[Optional[SurfaceCandidateEvidence], Optional[str]]:
    supported = sorted(
        (candidate for candidate in candidates if candidate.status == "SUPPORTED"),
        key=lambda candidate: (
            candidate.contact_gap if candidate.contact_gap is not None else math.inf,
            -(candidate.orthogonal_overlap or 0.0),
            candidate.target or "",
        ),
    )
    if not supported:
        return None, f"{subject} has no visually supported scene-root candidate"
    if len(supported) > 1:
        first_gap = supported[0].contact_gap
        second_gap = supported[1].contact_gap
        assert first_gap is not None and second_gap is not None
        if second_gap - first_gap <= visual_policy.competitor_gap_margin:
            return None, f"{subject} has multiple non-exclusive scene-root candidates"
    return supported[0], None


def _parent_key(
    kind: ParentKind,
    target: Optional[str],
) -> Tuple[ParentKind, Optional[str]]:
    return kind, target


def _strong_direct_relation_assignment(
    *,
    subject: str,
    observation: Optional[RelationGraphObservation],
    stable_roots: Set[str],
    visual_policy: VisualGroundingPolicy,
) -> Optional[PhysicalParentAssignment]:
    if observation is None:
        return None
    assignment = next(
        (
            item
            for item in observation.assignments
            if item.child_id == subject
        ),
        None,
    )
    if (
        assignment is None
        or assignment.status != "RESOLVED"
        or assignment.parent_id not in stable_roots
        or assignment.relation_kind != "direct_support"
        or assignment.evidence_kind != "visible_contact"
        or assignment.confidence
        < max(0.90, visual_policy.min_identity_confidence)
    ):
        return None
    return assignment


def _promote_relation_supported_surface(
    *,
    candidate: SurfaceCandidateEvidence,
    assignment: Optional[PhysicalParentAssignment],
) -> SurfaceCandidateEvidence:
    """Bind a weak surface hypothesis to an independent visible-contact edge."""

    if (
        assignment is None
        or candidate.target != assignment.parent_id
        or candidate.status != "SUPPORTED"
    ):
        return candidate
    assert candidate.confidence is not None
    return SurfaceCandidateEvidence.model_validate(
        candidate.model_copy(
            update={
                "confidence": min(
                    candidate.confidence,
                    assignment.confidence,
                ),
                "reason": (
                    "root geometry matches an edge-blind high-confidence "
                    "visible-contact parent assignment"
                ),
            }
        ).model_dump(mode="json")
    )


def _chain_contact_evidence(
    *,
    upper: VisualEntityObservation,
    lower: VisualEntityObservation,
    observation: VisualGroundingObservation,
    visual_policy: VisualGroundingPolicy,
) -> ChainContactEvidence:
    if (
        upper.status != "VISIBLE"
        or lower.status != "VISIBLE"
        or upper.bbox is None
        or lower.bbox is None
    ):
        return ChainContactEvidence(
            upper=upper.object_id,
            lower=lower.object_id,
            status="UNKNOWN",
            reason="a chain member lacks a complete pixel region",
        )
    axes = _axes(observation.gravity_axis)
    upper_gravity = _box_interval(upper.bbox, axes.gravity)
    lower_gravity = _box_interval(lower.bbox, axes.gravity)
    upper_perpendicular = _box_interval(upper.bbox, axes.perpendicular)
    lower_perpendicular = _box_interval(lower.bbox, axes.perpendicular)
    contact_gap = abs(lower_gravity[0] - upper_gravity[1])
    overlap = _interval_coverage(
        upper_perpendicular,
        lower_perpendicular,
    )
    direction_delta = (
        sum(lower_gravity) / 2.0 - sum(upper_gravity) / 2.0
    )
    supported = (
        overlap >= visual_policy.min_orthogonal_overlap
        and contact_gap <= visual_policy.max_contact_gap
        and direction_delta > visual_policy.direction_margin
    )
    return ChainContactEvidence(
        upper=upper.object_id,
        lower=lower.object_id,
        status="SUPPORTED" if supported else "UNSUPPORTED",
        contact_gap=contact_gap,
        orthogonal_overlap=overlap,
        direction_delta=direction_delta,
        reason=(
            "complete strong regions establish unique adjacent support geometry"
            if supported
            else "regions fail contact, projection, or gravity-order geometry"
        ),
    )


def _canonicalize_reviewed_chains(
    *,
    review_input: PhysicalReviewInput,
    review: PhysicalStateReview,
    observation: VisualGroundingObservation,
    quality_context: RelationReviewQualityContext,
    visual_policy: VisualGroundingPolicy,
) -> _ChainCanonicalization:
    """Verify and, when uniquely determined, canonicalize reviewed chain order."""

    observations = {
        entity.object_id: entity for entity in observation.entities
    }
    strong_bbox_ids = set(quality_context.strong_bbox_entity_ids)
    reviewed_subjects = set(review_input.subjects_to_review)
    decision_by_subject = {
        decision.subject: decision for decision in review.decisions
    }
    seen_members: Set[str] = set()
    duplicate_members: Set[str] = set()
    for chain in review.ordered_support_chains:
        for member in chain.top_to_bottom:
            if member in seen_members:
                duplicate_members.add(member)
            seen_members.add(member)
    if duplicate_members:
        blocker = (
            "ordered support chains overlap on subjects: "
            f"{sorted(duplicate_members)}"
        )
        return _ChainCanonicalization(
            review=None,
            results=(),
            change_log=(),
            blockers=(blocker,),
        )

    all_strong_subjects = {
        subject
        for subject in reviewed_subjects
        if subject in strong_bbox_ids
        and subject in observations
        and observations[subject].status == "VISIBLE"
        and observations[subject].bbox is not None
        and observations[subject].confidence
        >= visual_policy.min_identity_confidence
    }
    updated_decisions = dict(decision_by_subject)
    updated_chains = list(review.ordered_support_chains)
    results: List[ChainOrderReconciliation] = []
    blockers: List[str] = []
    change_log: List[str] = []
    axes = _axes(observation.gravity_axis)

    for chain_index, chain in enumerate(review.ordered_support_chains):
        original_order = list(chain.top_to_bottom)
        missing_decisions = [
            member
            for member in original_order
            if member not in decision_by_subject
            or decision_by_subject[member].status != "resolved"
        ]
        if missing_decisions:
            reason = (
                "ordered chain has members without resolved decisions: "
                f"{sorted(missing_decisions)}"
            )
            blockers.append(reason)
            results.append(
                ChainOrderReconciliation(
                    chain_index=chain_index,
                    original_top_to_bottom=original_order,
                    disposition="ABSTAINED",
                    reason=reason,
                )
            )
            continue

        # Weak or partial boxes cannot authorize a rewrite.  Preserve the
        # validated reviewer order and let the later visual certificate decide
        # whether it is releasable.
        if not set(original_order).issubset(all_strong_subjects):
            results.append(
                ChainOrderReconciliation(
                    chain_index=chain_index,
                    original_top_to_bottom=original_order,
                    selected_top_to_bottom=original_order,
                    disposition="KEPT",
                    reason=(
                        "chain order was not rewritten because complete strong "
                        "regions are unavailable for every member"
                    ),
                )
            )
            continue

        selected_order = sorted(
            original_order,
            key=lambda member: (
                sum(
                    _box_interval(
                        observations[member].bbox,  # type: ignore[arg-type]
                        axes.gravity,
                    )
                )
                / 2.0,
                member,
            ),
        )
        contacts = [
            _chain_contact_evidence(
                upper=observations[upper],
                lower=observations[lower],
                observation=observation,
                visual_policy=visual_policy,
            )
            for upper, lower in zip(selected_order, selected_order[1:])
        ]
        contact_blockers = [
            f"{contact.upper}->{contact.lower} is {contact.status.lower()}"
            for contact in contacts
            if contact.status != "SUPPORTED"
        ]

        # Each member must have exactly the next selected member as its
        # supported movable parent.  This catches mixed/incomplete chain
        # memberships without consulting a task goal or candidate plan.
        for index, upper_id in enumerate(selected_order):
            expected_lower = (
                selected_order[index + 1]
                if index + 1 < len(selected_order)
                else None
            )
            supported_lowers = []
            for candidate_id in sorted(
                all_strong_subjects.difference({upper_id})
            ):
                evidence = _chain_contact_evidence(
                    upper=observations[upper_id],
                    lower=observations[candidate_id],
                    observation=observation,
                    visual_policy=visual_policy,
                )
                if evidence.status == "SUPPORTED":
                    supported_lowers.append(candidate_id)
            expected = [] if expected_lower is None else [expected_lower]
            if supported_lowers != expected:
                contact_blockers.append(
                    f"{upper_id} supported-lower candidates "
                    f"{supported_lowers} != {expected}"
                )

        if contact_blockers:
            reason = (
                "strong scene geometry cannot establish one exclusive chain: "
                + "; ".join(sorted(set(contact_blockers)))
            )
            blockers.append(reason)
            results.append(
                ChainOrderReconciliation(
                    chain_index=chain_index,
                    original_top_to_bottom=original_order,
                    contacts=contacts,
                    disposition="ABSTAINED",
                    reason=reason,
                )
            )
            continue

        if selected_order == original_order:
            results.append(
                ChainOrderReconciliation(
                    chain_index=chain_index,
                    original_top_to_bottom=original_order,
                    selected_top_to_bottom=selected_order,
                    contacts=contacts,
                    disposition="KEPT",
                    reason=(
                        "reviewed order agrees with complete, exclusive strong "
                        "bbox contact geometry"
                    ),
                )
            )
            continue

        for index, member in enumerate(selected_order):
            source = decision_by_subject[member]
            if index + 1 < len(selected_order):
                lower = selected_order[index + 1]
                confidence = min(
                    observations[member].confidence,
                    observations[lower].confidence,
                )
                kind: ParentKind = "direct_support"
                target: Optional[str] = lower
                evidence = (
                    "Deterministic scene geometry reconstructed the immediate "
                    f"support edge {member}->{lower} from complete strong boxes."
                )
            else:
                confidence = min(
                    source.confidence,
                    chain.confidence,
                    observations[member].confidence,
                )
                kind = chain.root_kind
                target = chain.root_target
                evidence = (
                    "Deterministic scene geometry identified this object as "
                    "the chain bottom; the reviewed scene-root hypothesis is "
                    "retained for independent surface reconciliation."
                )
            updated_decisions[member] = source.model_copy(
                update={
                    "kind": kind,
                    "target": target,
                    "confidence": confidence,
                    "visible_evidence": evidence,
                    "alternatives": [],
                }
            )
        updated_chains[chain_index] = chain.model_copy(
            update={
                "top_to_bottom": selected_order,
                "confidence": min(
                    chain.confidence,
                    *[
                        observations[member].confidence
                        for member in selected_order
                    ],
                ),
                "visible_evidence": (
                    "Deterministic scene geometry reordered the reviewed "
                    "members using exclusive direct-contact evidence."
                ),
            }
        )
        results.append(
            ChainOrderReconciliation(
                chain_index=chain_index,
                original_top_to_bottom=original_order,
                selected_top_to_bottom=selected_order,
                contacts=contacts,
                disposition="REORDERED",
                reason=(
                    "complete strong boxes uniquely determine a different "
                    "top-to-bottom order"
                ),
            )
        )
        change_log.append(
            "reconciled_chain_order:"
            f"{chain_index}:{'|'.join(original_order)}"
            f"->{'|'.join(selected_order)}"
        )

    if blockers:
        return _ChainCanonicalization(
            review=None,
            results=tuple(results),
            change_log=(),
            blockers=tuple(sorted(set(blockers))),
        )
    reconciled = review.model_copy(
        update={
            "decisions": [
                updated_decisions[decision.subject]
                for decision in review.decisions
            ],
            "ordered_support_chains": updated_chains,
        }
    )
    return _ChainCanonicalization(
        review=PhysicalStateReview.model_validate(
            reconciled.model_dump(mode="json")
        ),
        results=tuple(results),
        change_log=tuple(change_log),
        blockers=(),
    )


def _reconciled_decision(
    *,
    source: DirectLocationDecision,
    selected: SurfaceCandidateEvidence,
) -> DirectLocationDecision:
    assert selected.status == "SUPPORTED"
    assert selected.confidence is not None
    assert selected.contact_gap is not None
    assert selected.orthogonal_overlap is not None
    return source.model_copy(
        update={
            "kind": selected.kind,
            "target": selected.target,
            "confidence": selected.confidence,
            "visible_evidence": (
                "Deterministic scene-surface reconciliation selected the "
                f"unique shared root {selected.target or 'physical floor'} "
                f"(contact_gap={selected.contact_gap:.3f}, "
                f"orthogonal_overlap={selected.orthogonal_overlap:.3f})."
            ),
            # Candidate geometry and the original parent remain preserved in
            # RootSupportReconciliation; reviewer confidence alternatives are
            # not carried into a deterministic replacement.
            "alternatives": [],
        }
    )


def reconcile_scene_root_supports(
    *,
    review_input: PhysicalReviewInput,
    review: PhysicalStateReview,
    observation: VisualGroundingObservation,
    quality_context: RelationReviewQualityContext,
    contract: PhysicalSemanticContract,
    visual_policy: VisualGroundingPolicy,
    policy: Optional[SceneSurfaceReconciliationPolicy] = None,
    adaptive_color_regions: Optional[AdaptiveColorRegionResult] = None,
    relation_request: Optional[RelationGraphRequest] = None,
    relation_observation: Optional[RelationGraphObservation] = None,
) -> SceneSurfaceReconciliationResult:
    """Reconcile scene-level stack roots before symbolic reconstruction.

    The function is pure and fail-closed.  If any eligible root is ambiguous,
    ``reconciled_review`` is ``None``; callers must not partially apply the
    other roots.
    """

    reconciliation_policy = policy or SceneSurfaceReconciliationPolicy(
        schema_version="unidomain-scene-surface-reconciliation-policy-v1"
    )
    observation_sha256 = _semantic_sha256(observation)
    if quality_context.observation_semantic_sha256 != observation_sha256:
        raise ValueError(
            "quality context is not bound to the supplied visual observation"
        )
    observation_ids = {entity.object_id for entity in observation.entities}
    review_types = _types_by_object(
        review_input=review_input,
        review=review,
    )
    unknown_quality_ids = (
        set(quality_context.strong_bbox_entity_ids)
        | set(quality_context.strong_surface_entity_ids)
    ).difference(observation_ids | {"__physical_floor__"})
    if unknown_quality_ids:
        raise ValueError(
            "quality context references unknown visual entities: "
            f"{sorted(unknown_quality_ids)}"
        )
    if adaptive_color_regions is not None and (
        adaptive_color_regions.image != observation.image
        or adaptive_color_regions.gravity_axis != observation.gravity_axis
    ):
        raise ValueError(
            "adaptive color regions are not bound to the visual observation"
        )
    if (relation_request is None) != (relation_observation is None):
        raise ValueError(
            "relation request and observation must be supplied together"
        )
    if (
        relation_request is not None
        and relation_observation is not None
    ):
        if (
            relation_observation.image != observation.image
            or relation_observation.gravity_axis != observation.gravity_axis
            or relation_request.image != observation.image
            or relation_request.gravity_axis != observation.gravity_axis
        ):
            raise ValueError(
                "relation request/observation is not bound to the visual observation"
            )
        relation_feedback = validate_relation_graph_context(
            request=relation_request,
            observation=relation_observation,
        )
        if relation_feedback:
            raise ValueError(
                "relation observation is not exactly bound to its request: "
                + "; ".join(relation_feedback)
            )
        mismatched_relation_types = [
            entity.object_id
            for entity in relation_request.entities
            if (
                entity.object_id not in review_types
                or set(entity.type_predicates)
                != review_types[entity.object_id]
            )
        ]
        if mismatched_relation_types:
            raise ValueError(
                "relation request types are not bound to the physical review "
                f"roster: {sorted(mismatched_relation_types)}"
            )
        unknown_relation_ids = {
            entity.object_id
            for entity in relation_request.entities
        }.difference(observation_ids)
        if unknown_relation_ids:
            raise ValueError(
                "relation request references unknown visual entities: "
                f"{sorted(unknown_relation_ids)}"
            )
    bindings = {
        "review_input_semantic_sha256": _semantic_sha256(review_input),
        "source_review_semantic_sha256": _semantic_sha256(review),
        "observation_semantic_sha256": observation_sha256,
        "quality_context_semantic_sha256": _semantic_sha256(quality_context),
        "contract_semantic_sha256": _semantic_sha256(contract),
        "visual_policy_semantic_sha256": _semantic_sha256(visual_policy),
        "reconciliation_policy_semantic_sha256": _semantic_sha256(
            reconciliation_policy
        ),
        "adaptive_color_regions_semantic_sha256": (
            None
            if adaptive_color_regions is None
            else _semantic_sha256(adaptive_color_regions)
        ),
        "relation_observation_semantic_sha256": (
            None
            if relation_observation is None
            else _semantic_sha256(relation_observation)
        ),
        "relation_request_semantic_sha256": (
            None
            if relation_request is None
            else _semantic_sha256(relation_request)
        ),
    }
    types = review_types
    stable_roots = {
        object_id
        for object_id, object_types in types.items()
        if object_types.intersection(contract.stable_root_type_predicates)
    }
    chain_canonicalization = _canonicalize_reviewed_chains(
        review_input=review_input,
        review=review,
        observation=observation,
        quality_context=quality_context,
        visual_policy=visual_policy,
    )
    if chain_canonicalization.blockers:
        return SceneSurfaceReconciliationResult(
            schema_version="unidomain-scene-surface-reconciliation-result-v1",
            status="ABSTAINED",
            **bindings,
            chain_results=list(chain_canonicalization.results),
            blockers=list(chain_canonicalization.blockers),
        )
    assert chain_canonicalization.review is not None
    working_review = chain_canonicalization.review
    eligible_roots, structural_blockers = _eligible_roots(
        review=working_review,
        stable_roots=stable_roots,
    )
    if structural_blockers:
        return SceneSurfaceReconciliationResult(
            schema_version="unidomain-scene-surface-reconciliation-result-v1",
            status="ABSTAINED",
            **bindings,
            chain_results=list(chain_canonicalization.results),
            root_results=[],
            blockers=sorted(set(structural_blockers)),
        )
    if not eligible_roots:
        chain_changed = bool(chain_canonicalization.change_log)
        return SceneSurfaceReconciliationResult(
            schema_version="unidomain-scene-surface-reconciliation-result-v1",
            status=(
                "RECONCILED"
                if chain_changed
                else (
                    "UNCHANGED"
                    if chain_canonicalization.results
                    else "NOT_APPLICABLE"
                )
            ),
            **bindings,
            chain_results=list(chain_canonicalization.results),
            reconciled_review=working_review,
            change_log=list(chain_canonicalization.change_log),
        )

    observations = {entity.object_id: entity for entity in observation.entities}
    strong_bbox_ids = set(quality_context.strong_bbox_entity_ids)
    # A workspace baseline estimated from the same tower bottoms is a useful
    # geometric hypothesis, but never independent fixture-surface evidence.
    strong_surface_ids = {
        object_id
        for object_id in quality_context.strong_surface_entity_ids
        if not _surface_basis_is_only_workspace_hypothesis(
            quality_context.evidence_basis.get(object_id, "")
        )
    }
    table_ids = sorted(
        object_id
        for object_id, object_types in types.items()
        if "table" in object_types
    )
    workspace_target = (
        table_ids[0]
        if len(table_ids) == 1
        and adaptive_color_regions is not None
        and adaptive_color_regions.workspace_support is not None
        else None
    )
    decisions = {
        decision.subject: decision for decision in working_review.decisions
    }
    preliminary: Dict[str, _PreliminaryRoot] = {}
    for subject in eligible_roots:
        decision = decisions[subject]
        assert decision.status == "resolved"
        assert decision.kind in {"direct_support", "floor_support"}
        subject_observation = observations.get(subject)
        candidates: List[SurfaceCandidateEvidence] = []
        relation_assignment = _strong_direct_relation_assignment(
            subject=subject,
            observation=relation_observation,
            stable_roots=stable_roots,
            visual_policy=visual_policy,
        )
        if subject_observation is None:
            preliminary[subject] = _PreliminaryRoot(
                subject=subject,
                original_kind=decision.kind,
                original_target=decision.target,
                candidates=(),
                selected=None,
                blocker=f"{subject} has no visual entity observation",
            )
            continue
        for target_id in sorted(stable_roots):
            if target_id == subject:
                continue
            target = observations.get(target_id)
            if target is None:
                candidates.append(
                    SurfaceCandidateEvidence(
                        kind="direct_support",
                        target=target_id,
                        status="UNKNOWN",
                        reason="stable-root fixture is absent from the visual observation",
                    )
                )
                continue
            surfaces = list(target.support_surfaces)
            if (
                target_id == workspace_target
                and adaptive_color_regions is not None
                and adaptive_color_regions.workspace_support is not None
            ):
                surfaces.append(adaptive_color_regions.workspace_support)
            candidate = _candidate_from_surfaces(
                subject=subject_observation,
                kind="direct_support",
                target=target,
                surfaces=surfaces,
                observation=observation,
                subject_bbox_is_strong=(subject in strong_bbox_ids),
                visual_policy=visual_policy,
                target_bbox_is_strong=(target_id in strong_bbox_ids),
                surface_is_strong=(target_id in strong_surface_ids),
            )
            if (
                candidate.status != "SUPPORTED"
                and relation_assignment is not None
                and relation_assignment.parent_id == target_id
                and surfaces
            ):
                relation_geometry = _candidate_from_surfaces(
                    subject=subject_observation,
                    kind="direct_support",
                    target=target,
                    surfaces=surfaces,
                    observation=observation,
                    subject_bbox_is_strong=(subject in strong_bbox_ids),
                    visual_policy=visual_policy,
                    target_bbox_is_strong=(target_id in strong_bbox_ids),
                    # The edge-blind visible-contact assignment supplies the
                    # independent semantic ownership missing from the
                    # root-derived workspace hypothesis.
                    surface_is_strong=True,
                )
                candidate = _promote_relation_supported_surface(
                    candidate=relation_geometry,
                    assignment=relation_assignment,
                )
            candidates.append(candidate)
        candidates.append(
            _candidate_from_surfaces(
                subject=subject_observation,
                kind="floor_support",
                target=None,
                surfaces=observation.floor_surfaces,
                observation=observation,
                subject_bbox_is_strong=(subject in strong_bbox_ids),
                visual_policy=visual_policy,
                surface_is_strong=("__physical_floor__" in strong_surface_ids),
            )
        )
        selected, blocker = _select_supported_candidate(
            subject=subject,
            candidates=candidates,
            visual_policy=visual_policy,
        )
        preliminary[subject] = _PreliminaryRoot(
            subject=subject,
            original_kind=decision.kind,
            original_target=decision.target,
            candidates=tuple(candidates),
            selected=selected,
            blocker=blocker,
        )

    relation_review_subject_ids: List[str] = []
    if (
        relation_observation is None
        and len(eligible_roots)
        >= reconciliation_policy.min_replacement_root_consensus
    ):
        unresolved = [
            item
            for item in preliminary.values()
            if item.selected is None
        ]
        weak_surface_helpful = all(
            any(
                candidate.kind == "direct_support"
                and candidate.status == "UNKNOWN"
                and (
                    "lacks independent pixel-derived provenance"
                    in candidate.reason
                )
                for candidate in item.candidates
            )
            for item in unresolved
        )
        complete_strong_roots = all(
            subject in strong_bbox_ids
            and subject in observations
            and observations[subject].status == "VISIBLE"
            and observations[subject].bbox is not None
            for subject in eligible_roots
        )
        if unresolved and weak_surface_helpful and complete_strong_roots:
            # Roots that already have one unique pixel-supported candidate do
            # not need a visual-claim exemption to justify this extra call.
            # They remain in the edge-blind relation roster as scene context,
            # while only genuinely unresolved roots authorize the review.
            relation_review_subject_ids = sorted(
                item.subject for item in unresolved
            )

    selected_groups: Dict[
        Tuple[ParentKind, Optional[str]],
        List[_PreliminaryRoot],
    ] = {}
    for item in preliminary.values():
        if item.selected is None:
            continue
        key = _parent_key(item.selected.kind, item.selected.target)
        selected_groups.setdefault(key, []).append(item)

    results: List[RootSupportReconciliation] = []
    blockers: List[str] = []
    replacements: Dict[str, SurfaceCandidateEvidence] = {}
    for subject in eligible_roots:
        item = preliminary[subject]
        original = _parent_key(item.original_kind, item.original_target)
        if item.selected is None:
            reason = item.blocker or f"{subject} scene root is unresolved"
            blockers.append(reason)
            results.append(
                RootSupportReconciliation(
                    subject=subject,
                    original_kind=item.original_kind,
                    original_target=item.original_target,
                    candidates=list(item.candidates),
                    disposition="ABSTAINED",
                    reason=reason,
                )
            )
            continue
        selected_key = _parent_key(item.selected.kind, item.selected.target)
        if selected_key == original:
            results.append(
                RootSupportReconciliation(
                    subject=subject,
                    original_kind=item.original_kind,
                    original_target=item.original_target,
                    candidates=list(item.candidates),
                    disposition="KEPT",
                    selected_kind=item.selected.kind,
                    selected_target=item.selected.target,
                    reason="the reviewed root agrees with the unique pixel-supported surface",
                )
            )
            continue

        consensus = selected_groups[selected_key]
        coordinates = [
            member.selected.surface_coordinate
            for member in consensus
            if member.selected is not None
            and member.selected.surface_coordinate is not None
        ]
        consensus_ok = (
            len(consensus)
            >= reconciliation_policy.min_replacement_root_consensus
            and len(coordinates) == len(consensus)
            and max(coordinates) - min(coordinates)
            <= reconciliation_policy.max_consensus_surface_spread
        )
        if not consensus_ok:
            reason = (
                f"{subject} replacement lacks "
                f"{reconciliation_policy.min_replacement_root_consensus}-root "
                "shared-surface consensus"
            )
            blockers.append(reason)
            results.append(
                RootSupportReconciliation(
                    subject=subject,
                    original_kind=item.original_kind,
                    original_target=item.original_target,
                    candidates=list(item.candidates),
                    disposition="ABSTAINED",
                    reason=reason,
                )
            )
            continue
        replacements[subject] = item.selected
        results.append(
            RootSupportReconciliation(
                subject=subject,
                original_kind=item.original_kind,
                original_target=item.original_target,
                candidates=list(item.candidates),
                disposition="REPLACED",
                selected_kind=item.selected.kind,
                selected_target=item.selected.target,
                reason=(
                    f"{len(consensus)} independent stack roots contact the "
                    "same unique scene surface"
                ),
            )
        )

    if blockers:
        return SceneSurfaceReconciliationResult(
            schema_version="unidomain-scene-surface-reconciliation-result-v1",
            status="ABSTAINED",
            **bindings,
            chain_results=list(chain_canonicalization.results),
            root_results=results,
            blockers=sorted(set(blockers)),
            relation_review_recommended=bool(
                relation_review_subject_ids
            ),
            relation_review_subject_ids=relation_review_subject_ids,
        )

    updated_decisions = [
        (
            _reconciled_decision(
                source=decision,
                selected=replacements[decision.subject],
            )
            if decision.subject in replacements
            else decision
        )
        for decision in working_review.decisions
    ]
    updated_by_subject = {
        decision.subject: decision for decision in updated_decisions
    }
    updated_chains = []
    for chain in working_review.ordered_support_chains:
        subject = chain.top_to_bottom[-1]
        if subject not in replacements:
            updated_chains.append(chain)
            continue
        decision = updated_by_subject[subject]
        assert decision.kind in {"direct_support", "floor_support"}
        updated_chains.append(
            chain.model_copy(
                update={
                    "root_kind": decision.kind,
                    "root_target": decision.target,
                    "confidence": min(chain.confidence, decision.confidence),
                    "visible_evidence": (
                        f"{chain.visible_evidence} Root support was replaced "
                        "by deterministic shared-surface geometry."
                    ),
                }
            )
        )
    reconciled = working_review.model_copy(
        update={
            "decisions": updated_decisions,
            "ordered_support_chains": updated_chains,
        }
    )
    root_change_log = [
        (
            f"reconciled_scene_root:{subject}:"
            f"{preliminary[subject].original_kind}:"
            f"{preliminary[subject].original_target or '__physical_floor__'}"
            f"->{selected.kind}:"
            f"{selected.target or '__physical_floor__'}"
        )
        for subject, selected in sorted(replacements.items())
    ]
    change_log = [
        *chain_canonicalization.change_log,
        *root_change_log,
    ]
    return SceneSurfaceReconciliationResult(
        schema_version="unidomain-scene-surface-reconciliation-result-v1",
        status=(
            "RECONCILED"
            if replacements or chain_canonicalization.change_log
            else "UNCHANGED"
        ),
        **bindings,
        chain_results=list(chain_canonicalization.results),
        root_results=results,
        reconciled_review=PhysicalStateReview.model_validate(
            reconciled.model_dump(mode="json")
        ),
        change_log=change_log,
    )


__all__ = [
    "ChainContactEvidence",
    "ChainOrderReconciliation",
    "RootSupportReconciliation",
    "SceneSurfaceReconciliationPolicy",
    "SceneSurfaceReconciliationResult",
    "SurfaceCandidateEvidence",
    "reconcile_scene_root_supports",
]
