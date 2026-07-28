"""Conservative fusion of an independent relation graph into a visual certificate.

This module generalizes the former rack-only reviewer to three exact physical
relations already represented by the edge-blind relation graph:
``direct_support``, ``inside``, and ``rack_membership``.  Only a frozen
whitelist of unresolved geometry categories is reviewable.  A geometric
``FAIL`` is reviewable only when its underlying bbox/surface provenance is
weak; a failure backed by detector/mask regions and a pixel-derived support
surface remains authoritative.

This module performs no model calls and writes no artifacts.  Instead it
returns a strict audit model that binds the base certificate and relation
observation by semantic SHA256 while carrying the newly derived legal
``VisualGroundingCertificate``.
"""

from __future__ import annotations

import hashlib
import json
from typing import Dict, List, Literal, Optional, Set

from pydantic import Field, field_validator, model_validator

from physemrepair.models import StrictModel
from physemrepair.relation_graph_review import (
    CandidateRelationClaim,
    IndependentRelationEvidence,
    RelationGraphObservation,
    RelationGraphRequest,
    evaluate_candidate_relation_evidence,
)
from physemrepair.visual_grounding_verifier import (
    VisualCertificateStatus,
    VisualClaimResult,
    VisualGroundingCertificate,
    VisualGroundingObservation,
    VisualGroundingPolicy,
    VisualGroundingRequest,
)

_RACK_DEPTH_ISSUE = "rack_depth_or_contact_unverified"
_RACK_PARTIAL_EXTENT_ISSUE = "contact_extent_incomplete"
_UNKNOWN_ISSUES = {
    # A unique but partially occluded rack item has sufficient identity
    # evidence to request an independent relation judgment.  Its incomplete
    # bbox is never used to prove contact directly.
    "rack_membership": {
        _RACK_DEPTH_ISSUE,
        _RACK_PARTIAL_EXTENT_ISSUE,
    },
    "direct_support": {
        "fixture_support_surface_missing",
        "fixture_support_surface_unusable",
        "support_geometry_unavailable",
        "competing_rack_membership_unresolved",
    },
    "inside": {"containment_depth_unverified"},
}
_WEAK_GEOMETRY_FAIL_ISSUES = {
    "rack_membership": {
        "rack_region_overlap_too_small",
        "rack_orthogonal_membership_failed",
    },
    "direct_support": {
        "support_contact_gap_too_large",
        "support_direction_reversed",
        "support_projection_disjoint",
    },
    "inside": {"containment_center_outside"},
}
_MIN_RELATION_CONFIDENCE = 0.90

RelationFusionContextIssue = Literal[
    "request_not_applicable",
    "image_receipt_mismatch",
    "gravity_axis_mismatch",
    "entity_roster_mismatch",
    "unknown_parent_reference",
    "physical_parent_cycle",
]
RelationFusionEligibilityReason = Literal[
    "eligible",
    "base_status_not_unknown",
    "certificate_level_issues_present",
    "no_nonpass_claims",
    "nonpass_claim_not_rack_depth_eligible",
]


class RelationReviewQualityContext(StrictModel):
    """Frozen provenance used only to distinguish weak from strong geometry."""

    schema_version: Literal["unidomain-relation-review-quality-v1"]
    observation_semantic_sha256: str
    strong_bbox_entity_ids: List[str] = Field(default_factory=list)
    strong_surface_entity_ids: List[str] = Field(default_factory=list)
    evidence_basis: Dict[str, str] = Field(default_factory=dict)

    @field_validator("observation_semantic_sha256")
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("observation SHA256 must be lowercase hexadecimal")
        return value

    @field_validator("strong_bbox_entity_ids", "strong_surface_entity_ids")
    @classmethod
    def validate_unique_ids(cls, value: List[str]) -> List[str]:
        if len(value) != len(set(value)):
            raise ValueError("quality-context entity IDs must be unique")
        return value


class EligibleRelationFusionClaim(StrictModel):
    """Independent evidence and disposition for one eligible claim."""

    candidate_claim: CandidateRelationClaim
    independent_evidence: IndependentRelationEvidence
    original_status: Literal["FAIL", "UNKNOWN"]
    issue_codes: List[str] = Field(min_length=1)
    weak_geometry: bool
    upgraded: bool

    @model_validator(mode="after")
    def validate_claim_audit(self) -> "EligibleRelationFusionClaim":
        if len(self.issue_codes) != len(set(self.issue_codes)):
            raise ValueError("eligible issue codes must be unique")
        if self.original_status == "FAIL" and not self.weak_geometry:
            raise ValueError("a geometric FAIL is eligible only with weak provenance")
        if self.independent_evidence.claim_id != self.candidate_claim.claim_id:
            raise ValueError("independent evidence must reference the candidate claim")
        if self.upgraded and self.independent_evidence.status != "PASS":
            raise ValueError("an upgraded claim requires PASS evidence")
        return self


class VisualRelationFusionEligibility(StrictModel):
    """Pure pre-call decision for whether relation review can help."""

    schema_version: Literal["unidomain-visual-relation-eligibility-v1"]
    should_run_relation_review: bool
    eligible_claim_ids: List[str] = Field(default_factory=list)
    reason: RelationFusionEligibilityReason

    @field_validator("eligible_claim_ids")
    @classmethod
    def validate_unique_claim_ids(cls, value: List[str]) -> List[str]:
        if len(value) != len(set(value)):
            raise ValueError("eligible relation claim IDs must be unique")
        return value

    @model_validator(mode="after")
    def validate_decision(self) -> "VisualRelationFusionEligibility":
        if self.should_run_relation_review:
            if not self.eligible_claim_ids or self.reason != "eligible":
                raise ValueError("a positive relation-review decision requires eligible IDs")
        elif self.eligible_claim_ids or self.reason == "eligible":
            raise ValueError("a negative relation-review decision cannot expose eligible IDs")
        return self


class VisualRelationFusionResult(StrictModel):
    """Auditable binding between two visual sources and the fused certificate."""

    schema_version: Literal[
        "unidomain-visual-relation-fusion-v1",
        "unidomain-visual-relation-fusion-v2",
        "unidomain-visual-relation-fusion-v3",
    ]
    request_sha256: str
    policy_sha256: str
    base_certificate_semantic_sha256: str
    relation_observation_semantic_sha256: str
    relation_request_semantic_sha256: Optional[str] = None
    base_observation_semantic_sha256: Optional[str] = None
    quality_context_semantic_sha256: Optional[str] = None
    relation_context_valid: bool
    relation_context_issues: List[RelationFusionContextIssue] = Field(default_factory=list)
    min_relation_confidence: float = Field(ge=0.0, le=1.0)
    precall_eligibility: VisualRelationFusionEligibility
    eligible_claims: List[EligibleRelationFusionClaim] = Field(default_factory=list)
    upgraded_claim_ids: List[str] = Field(default_factory=list)
    original_certificate_status: VisualCertificateStatus
    final_certificate_status: VisualCertificateStatus
    final_certificate: VisualGroundingCertificate

    @field_validator(
        "request_sha256",
        "policy_sha256",
        "base_certificate_semantic_sha256",
        "relation_observation_semantic_sha256",
    )
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("semantic SHA256 must be lowercase hexadecimal")
        return value

    @field_validator(
        "base_observation_semantic_sha256",
        "quality_context_semantic_sha256",
        "relation_request_semantic_sha256",
    )
    @classmethod
    def validate_optional_sha256(
        cls,
        value: Optional[str],
    ) -> Optional[str]:
        if value is not None and (len(value) != 64 or any(character not in "0123456789abcdef" for character in value)):
            raise ValueError("semantic SHA256 must be lowercase hexadecimal")
        return value

    @field_validator("relation_context_issues")
    @classmethod
    def validate_unique_context_issues(
        cls,
        value: List[RelationFusionContextIssue],
    ) -> List[RelationFusionContextIssue]:
        if len(value) != len(set(value)):
            raise ValueError("relation context issues must be unique")
        return value

    @field_validator("upgraded_claim_ids")
    @classmethod
    def validate_unique_upgrades(cls, value: List[str]) -> List[str]:
        if len(value) != len(set(value)):
            raise ValueError("upgraded claim IDs must be unique")
        return value

    @model_validator(mode="after")
    def validate_fusion_result(self) -> "VisualRelationFusionResult":
        quality_bound = self.base_observation_semantic_sha256 is not None or self.quality_context_semantic_sha256 is not None
        if self.schema_version.endswith("-v1") and quality_bound:
            raise ValueError("v1 fusion cannot contain quality bindings")
        if self.schema_version.endswith("-v2") and (
            self.base_observation_semantic_sha256 is None or self.quality_context_semantic_sha256 is None
        ):
            raise ValueError("v2 fusion requires observation and quality-context bindings")
        if self.schema_version.endswith("-v3") and (
            self.relation_request_semantic_sha256 is None
        ):
            raise ValueError("v3 fusion requires a relation-request binding")
        if self.schema_version.endswith("-v3") and (
            (
                self.base_observation_semantic_sha256 is None
            )
            != (
                self.quality_context_semantic_sha256 is None
            )
        ):
            raise ValueError(
                "v3 fusion quality bindings must be supplied together"
            )
        if not self.schema_version.endswith("-v3") and (
            self.relation_request_semantic_sha256 is not None
        ):
            raise ValueError(
                "only v3 fusion may contain a relation-request binding"
            )
        if self.relation_context_valid != (not self.relation_context_issues):
            raise ValueError("relation_context_valid disagrees with context issues")
        claim_ids = [item.candidate_claim.claim_id for item in self.eligible_claims]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("eligible fusion claim IDs must be unique")
        if claim_ids != self.precall_eligibility.eligible_claim_ids:
            raise ValueError("fusion evidence must cover every pre-call eligible claim")
        expected_upgrades = [
            item.candidate_claim.claim_id
            for item in self.eligible_claims
            if (self.relation_context_valid and item.independent_evidence.status == "PASS")
        ]
        if any(
            item.upgraded != (self.relation_context_valid and item.independent_evidence.status == "PASS")
            for item in self.eligible_claims
        ):
            raise ValueError("claim upgrade disposition disagrees with evidence/context")
        if self.upgraded_claim_ids != expected_upgrades:
            raise ValueError("upgraded claim IDs disagree with eligible claim records")
        if not self.relation_context_valid and self.upgraded_claim_ids:
            raise ValueError("a context-mismatched relation graph cannot upgrade claims")
        if self.final_certificate_status != self.final_certificate.status:
            raise ValueError("final certificate status field disagrees with certificate")
        if self.final_certificate.request_sha256 != self.request_sha256:
            raise ValueError("final certificate request binding changed")
        if self.final_certificate.policy_sha256 != self.policy_sha256:
            raise ValueError("final certificate policy binding changed")
        if self.upgraded_claim_ids:
            if (
                self.final_certificate.relation_observation_semantic_sha256 != self.relation_observation_semantic_sha256
                or self.final_certificate.relation_request_semantic_sha256
                != self.relation_request_semantic_sha256
                or self.final_certificate.relation_upgraded_claim_ids != self.upgraded_claim_ids
            ):
                raise ValueError(
                    "final certificate lost its relation-evidence binding"
                )
        elif (
            self.final_certificate.relation_observation_semantic_sha256 is not None
            or self.final_certificate.relation_request_semantic_sha256
            is not None
            or self.final_certificate.relation_upgraded_claim_ids
        ):
            raise ValueError("non-upgraded certificate cannot claim relation evidence")
        return self


def _semantic_sha256(value: StrictModel) -> str:
    content = json.dumps(
        value.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def _relation_context_issues(
    *,
    request: VisualGroundingRequest,
    observation: RelationGraphObservation,
    relation_request: Optional[RelationGraphRequest] = None,
) -> List[RelationFusionContextIssue]:
    issues: List[RelationFusionContextIssue] = []
    if request.applicability != "REQUIRED":
        issues.append("request_not_applicable")
        return issues

    assert request.image is not None
    assert request.gravity_axis is not None
    if observation.image != request.image:
        issues.append("image_receipt_mismatch")
    if observation.gravity_axis != request.gravity_axis:
        issues.append("gravity_axis_mismatch")

    expected_by_id = {
        entity.object_id: set(entity.type_predicates)
        for entity in request.entities
    }
    expected = set(expected_by_id)
    observed = {assignment.child_id for assignment in observation.assignments}
    allowed_parents = expected
    if relation_request is None:
        if observed != expected:
            issues.append("entity_roster_mismatch")
    else:
        relation_by_id = {
            entity.object_id: set(entity.type_predicates)
            for entity in relation_request.entities
        }
        relation_ids = set(relation_by_id)
        if (
            relation_request.image != request.image
            or relation_request.image != observation.image
        ):
            issues.append("image_receipt_mismatch")
        if (
            relation_request.gravity_axis != request.gravity_axis
            or relation_request.gravity_axis
            != observation.gravity_axis
        ):
            issues.append("gravity_axis_mismatch")
        if (
            observed != relation_ids
            or any(
                relation_by_id[object_id]
                != expected_by_id[object_id]
                for object_id in relation_ids.intersection(expected)
            )
        ):
            issues.append("entity_roster_mismatch")
        allowed_parents = relation_ids

    parent_by_child = {
        assignment.child_id: assignment.parent_id for assignment in observation.assignments if assignment.status == "RESOLVED"
    }
    if any(
        parent_id not in allowed_parents
        for parent_id in parent_by_child.values()
    ) or any(
        competitor not in allowed_parents
        for assignment in observation.assignments
        for competitor in assignment.competing_parent_ids
    ):
        issues.append("unknown_parent_reference")

    valid_parents = {
        child_id: parent_id
        for child_id, parent_id in parent_by_child.items()
        if child_id in expected and parent_id in expected
    }
    cycle_found = False
    for start in sorted(valid_parents):
        visited: Set[str] = set()
        current = start
        while current in valid_parents:
            if current in visited:
                cycle_found = True
                break
            visited.add(current)
            parent = valid_parents[current]
            assert parent is not None
            current = parent
        if cycle_found:
            break
    if cycle_found:
        issues.append("physical_parent_cycle")
    return list(dict.fromkeys(issues))


def _identity_claims_pass(
    *,
    request: VisualGroundingRequest,
    result_by_id: dict[str, VisualClaimResult],
    subjects: Set[str],
) -> bool:
    identity_claim_ids = [
        claim.claim_id for claim in request.claims if claim.kind == "object_identity" and claim.subject in subjects
    ]
    return all(result_by_id[claim_id].status == "PASS" for claim_id in identity_claim_ids)


def _candidate_relation_kind(
    *,
    claim_id: str,
    request: VisualGroundingRequest,
) -> Optional[Literal["direct_support", "inside", "rack_membership"]]:
    claim_by_id = {claim.claim_id: claim for claim in request.claims}
    claim = claim_by_id[claim_id]
    if claim.kind == "inside":
        return "inside"
    if claim.kind == "direct_support":
        return "rack_membership" if claim.predicate == "on_rack" else "direct_support"
    return None


def _claim_geometry_is_strong(
    *,
    claim_id: str,
    relation_kind: Literal[
        "direct_support",
        "inside",
        "rack_membership",
    ],
    request: VisualGroundingRequest,
    quality_context: Optional[RelationReviewQualityContext],
) -> bool:
    # Without a provenance sidecar, fail closed and treat geometry as strong.
    if quality_context is None:
        return True
    claim_by_id = {claim.claim_id: claim for claim in request.claims}
    entity_by_id = {entity.object_id: entity for entity in request.entities}
    claim = claim_by_id[claim_id]
    if claim.target is None:
        return True
    strong_boxes = set(quality_context.strong_bbox_entity_ids)
    strong_surfaces = set(quality_context.strong_surface_entity_ids)
    if relation_kind == "direct_support":
        target = entity_by_id[claim.target]
        target_strong = claim.target in strong_surfaces if target.is_fixture else claim.target in strong_boxes
        return claim.subject in strong_boxes and target_strong
    return claim.subject in strong_boxes and claim.target in strong_boxes


def is_reviewable_weak_geometry_failure(
    *,
    claim_id: str,
    request: VisualGroundingRequest,
    result_by_id: dict[str, VisualClaimResult],
    quality_context: Optional[RelationReviewQualityContext],
) -> bool:
    """Return whether a FAIL is only a whitelisted weak-geometry conflict."""

    result = result_by_id[claim_id]
    relation_kind = _candidate_relation_kind(
        claim_id=claim_id,
        request=request,
    )
    if result.status != "FAIL" or relation_kind is None or not result.issues:
        return False
    issue_codes = {issue.code for issue in result.issues}
    return issue_codes.issubset(_WEAK_GEOMETRY_FAIL_ISSUES[relation_kind]) and not _claim_geometry_is_strong(
        claim_id=claim_id,
        relation_kind=relation_kind,
        request=request,
        quality_context=quality_context,
    )


def _is_eligible_relation_claim(
    *,
    claim_id: str,
    request: VisualGroundingRequest,
    result_by_id: dict[str, VisualClaimResult],
    quality_context: Optional[RelationReviewQualityContext],
) -> bool:
    claim_by_id = {claim.claim_id: claim for claim in request.claims}
    claim = claim_by_id[claim_id]
    result = result_by_id[claim_id]
    issue_codes = [issue.code for issue in result.issues]
    relation_kind = _candidate_relation_kind(
        claim_id=claim_id,
        request=request,
    )
    if relation_kind is None or claim.target is None or not issue_codes:
        return False

    issue_set = set(issue_codes)
    if result.status == "UNKNOWN":
        eligible_issues = _UNKNOWN_ISSUES[relation_kind]
        if not issue_set.issubset(eligible_issues):
            return False
    elif result.status == "FAIL":
        if not is_reviewable_weak_geometry_failure(
            claim_id=claim_id,
            request=request,
            result_by_id=result_by_id,
            quality_context=quality_context,
        ):
            return False
    else:
        return False

    if relation_kind == "rack_membership":
        entity_by_id = {entity.object_id: entity for entity in request.entities}
        target = entity_by_id.get(claim.target)
        if target is None or "rack" not in target.type_predicates:
            return False
    return _identity_claims_pass(
        request=request,
        result_by_id=result_by_id,
        subjects={claim.subject, claim.target},
    )


def assess_visual_relation_fusion_eligibility(
    *,
    request: VisualGroundingRequest,
    base_certificate: VisualGroundingCertificate,
    policy: VisualGroundingPolicy,
    quality_context: Optional[RelationReviewQualityContext] = None,
) -> VisualRelationFusionEligibility:
    """Return a positive pre-call decision only if every blocker is fusible.

    This function is intentionally independent of a relation observation so
    callers can avoid an extra VLM call when the base certificate already has
    a FAIL, identity uncertainty, request-level issue, or any unsupported
    UNKNOWN category.
    """

    if not base_certificate.is_bound_to(request=request, policy=policy):
        raise ValueError("base visual certificate is not bound to the request and policy")
    if base_certificate.status not in {"UNKNOWN", "FAIL"} or (base_certificate.status == "FAIL" and quality_context is None):
        return VisualRelationFusionEligibility(
            schema_version="unidomain-visual-relation-eligibility-v1",
            should_run_relation_review=False,
            reason="base_status_not_unknown",
        )
    if base_certificate.issues:
        return VisualRelationFusionEligibility(
            schema_version="unidomain-visual-relation-eligibility-v1",
            should_run_relation_review=False,
            reason="certificate_level_issues_present",
        )

    nonpass_claim_ids = [result.claim_id for result in base_certificate.claim_results if result.status != "PASS"]
    if not nonpass_claim_ids:
        return VisualRelationFusionEligibility(
            schema_version="unidomain-visual-relation-eligibility-v1",
            should_run_relation_review=False,
            reason="no_nonpass_claims",
        )
    result_by_id = {result.claim_id: result for result in base_certificate.claim_results}
    if not all(
        _is_eligible_relation_claim(
            claim_id=claim_id,
            request=request,
            result_by_id=result_by_id,
            quality_context=quality_context,
        )
        for claim_id in nonpass_claim_ids
    ):
        return VisualRelationFusionEligibility(
            schema_version="unidomain-visual-relation-eligibility-v1",
            should_run_relation_review=False,
            reason="nonpass_claim_not_rack_depth_eligible",
        )
    return VisualRelationFusionEligibility(
        schema_version="unidomain-visual-relation-eligibility-v1",
        should_run_relation_review=True,
        eligible_claim_ids=nonpass_claim_ids,
        reason="eligible",
    )


def all_visual_relation_blockers_reviewable_except(
    *,
    request: VisualGroundingRequest,
    base_certificate: VisualGroundingCertificate,
    policy: VisualGroundingPolicy,
    exempt_claim_ids: Set[str],
    quality_context: Optional[
        RelationReviewQualityContext
    ] = None,
) -> bool:
    """Check a specialized review without weakening unrelated blockers.

    Scene-root reconciliation can replace a small, explicit set of current
    root claims rather than fuse them in place.  Those claims may therefore be
    exempted from ordinary relation-fusion eligibility, but every other
    non-PASS claim must still satisfy the same conservative eligibility rules.
    This helper rejects identity exemptions; its caller is responsible for
    deriving ``exempt_claim_ids`` from the reconciler's exact movable-root set.
    """

    if not base_certificate.is_bound_to(
        request=request,
        policy=policy,
    ):
        raise ValueError(
            "base visual certificate is not bound to the request and policy"
        )
    if (
        base_certificate.status not in {"UNKNOWN", "FAIL"}
        or (
            base_certificate.status == "FAIL"
            and quality_context is None
        )
        or base_certificate.issues
        or not exempt_claim_ids
    ):
        return False

    result_by_id = {
        result.claim_id: result
        for result in base_certificate.claim_results
    }
    claim_by_id = {
        claim.claim_id: claim for claim in request.claims
    }
    nonpass_claim_ids = {
        claim_id
        for claim_id, result in result_by_id.items()
        if result.status != "PASS"
    }
    if not exempt_claim_ids.issubset(nonpass_claim_ids):
        return False
    if any(
        claim_id not in claim_by_id
        or claim_by_id[claim_id].kind
        not in {"direct_support", "floor_support"}
        for claim_id in exempt_claim_ids
    ):
        return False

    return all(
        _is_eligible_relation_claim(
            claim_id=claim_id,
            request=request,
            result_by_id=result_by_id,
            quality_context=quality_context,
        )
        for claim_id in (
            nonpass_claim_ids.difference(exempt_claim_ids)
        )
    )


def _certificate_with_fused_results(
    *,
    base: VisualGroundingCertificate,
    results: List[VisualClaimResult],
    relation_observation_semantic_sha256: str,
    relation_request_semantic_sha256: Optional[str],
    upgraded_claim_ids: List[str],
) -> VisualGroundingCertificate:
    if base.applicability == "NOT_APPLICABLE":
        return VisualGroundingCertificate.model_validate(base.model_dump(mode="json"))

    status: VisualCertificateStatus = "PASS"
    result_statuses = [result.status for result in results]
    issue_verdicts = [issue.verdict for issue in base.issues]
    if "FAIL" in result_statuses or "FAIL" in issue_verdicts:
        status = "FAIL"
    elif "UNKNOWN" in result_statuses or "UNKNOWN" in issue_verdicts:
        status = "UNKNOWN"
    return VisualGroundingCertificate(
        schema_version=(
            (
                "unidomain-visual-grounding-certificate-v3"
                if relation_request_semantic_sha256 is not None
                else "unidomain-visual-grounding-certificate-v2"
            )
            if upgraded_claim_ids
            else "unidomain-visual-grounding-certificate-v1"
        ),
        status=status,
        applicability=base.applicability,
        policy_id=base.policy_id,
        request_sha256=base.request_sha256,
        image_receipt=base.image_receipt,
        policy_sha256=base.policy_sha256,
        claim_ids=list(base.claim_ids),
        checked_claim_count=base.checked_claim_count,
        claim_results=results,
        issues=list(base.issues),
        relation_observation_semantic_sha256=(relation_observation_semantic_sha256 if upgraded_claim_ids else None),
        relation_request_semantic_sha256=(
            relation_request_semantic_sha256
            if upgraded_claim_ids
            else None
        ),
        relation_upgraded_claim_ids=list(upgraded_claim_ids),
    )


def fuse_visual_relation_evidence(
    *,
    request: VisualGroundingRequest,
    base_certificate: VisualGroundingCertificate,
    policy: VisualGroundingPolicy,
    relation_observation: RelationGraphObservation,
    relation_request: Optional[RelationGraphRequest] = None,
    base_observation: Optional[VisualGroundingObservation] = None,
    quality_context: Optional[RelationReviewQualityContext] = None,
) -> VisualRelationFusionResult:
    """Upgrade only whitelisted weak/unresolved relations with strong evidence."""

    if not base_certificate.is_bound_to(
        request=request,
        policy=policy,
    ):
        raise ValueError("base visual certificate is not bound to the request and policy")
    if (base_observation is None) != (quality_context is None):
        raise ValueError("base observation and quality context must be supplied together")
    if (
        base_observation is not None
        and quality_context is not None
        and quality_context.observation_semantic_sha256 != _semantic_sha256(base_observation)
    ):
        raise ValueError("quality context is not bound to the base observation")

    context_issues = _relation_context_issues(
        request=request,
        observation=relation_observation,
        relation_request=relation_request,
    )
    context_valid = not context_issues
    precall_eligibility = assess_visual_relation_fusion_eligibility(
        request=request,
        base_certificate=base_certificate,
        policy=policy,
        quality_context=quality_context,
    )
    permitted_claim_ids = set(precall_eligibility.eligible_claim_ids)
    claim_by_id = {claim.claim_id: claim for claim in request.claims}
    eligible_audits: List[EligibleRelationFusionClaim] = []
    upgraded_ids: List[str] = []
    fused_results: List[VisualClaimResult] = []

    for base_result in base_certificate.claim_results:
        if base_result.claim_id not in permitted_claim_ids:
            fused_results.append(VisualClaimResult.model_validate(base_result.model_dump(mode="json")))
            continue

        source_claim = claim_by_id[base_result.claim_id]
        assert source_claim.target is not None
        relation_kind = _candidate_relation_kind(
            claim_id=source_claim.claim_id,
            request=request,
        )
        assert relation_kind is not None
        candidate_claim = CandidateRelationClaim(
            claim_id=source_claim.claim_id,
            child_id=source_claim.subject,
            parent_id=source_claim.target,
            relation_kind=relation_kind,
        )
        evidence = evaluate_candidate_relation_evidence(
            claim=candidate_claim,
            observation=relation_observation,
            min_confidence=max(
                policy.min_identity_confidence,
                _MIN_RELATION_CONFIDENCE,
            ),
        )
        upgraded = context_valid and evidence.status == "PASS"
        eligible_audits.append(
            EligibleRelationFusionClaim(
                candidate_claim=candidate_claim,
                independent_evidence=evidence,
                original_status=base_result.status,
                issue_codes=list(dict.fromkeys(issue.code for issue in base_result.issues)),
                weak_geometry=(
                    base_result.status == "FAIL"
                    and not _claim_geometry_is_strong(
                        claim_id=source_claim.claim_id,
                        relation_kind=relation_kind,
                        request=request,
                        quality_context=quality_context,
                    )
                ),
                upgraded=upgraded,
            )
        )
        if upgraded:
            upgraded_ids.append(base_result.claim_id)
            fused_results.append(
                VisualClaimResult(
                    claim_id=base_result.claim_id,
                    status="PASS",
                    issues=[],
                    measurements=dict(base_result.measurements),
                )
            )
        else:
            fused_results.append(VisualClaimResult.model_validate(base_result.model_dump(mode="json")))

    relation_observation_sha256 = _semantic_sha256(relation_observation)
    relation_request_sha256 = (
        None
        if relation_request is None
        else _semantic_sha256(relation_request)
    )
    final_certificate = _certificate_with_fused_results(
        base=base_certificate,
        results=fused_results,
        relation_observation_semantic_sha256=(relation_observation_sha256),
        relation_request_semantic_sha256=(
            relation_request_sha256
        ),
        upgraded_claim_ids=upgraded_ids,
    )
    if not final_certificate.is_bound_to(request=request, policy=policy):
        raise RuntimeError("fused certificate lost its frozen request binding")

    return VisualRelationFusionResult(
        schema_version=(
            "unidomain-visual-relation-fusion-v3"
            if relation_request is not None
            else (
                "unidomain-visual-relation-fusion-v2"
                if quality_context is not None
                else "unidomain-visual-relation-fusion-v1"
            )
        ),
        request_sha256=base_certificate.request_sha256,
        policy_sha256=base_certificate.policy_sha256,
        base_certificate_semantic_sha256=_semantic_sha256(base_certificate),
        relation_observation_semantic_sha256=relation_observation_sha256,
        relation_request_semantic_sha256=(
            relation_request_sha256
        ),
        base_observation_semantic_sha256=(None if base_observation is None else _semantic_sha256(base_observation)),
        quality_context_semantic_sha256=(None if quality_context is None else _semantic_sha256(quality_context)),
        relation_context_valid=context_valid,
        relation_context_issues=context_issues,
        min_relation_confidence=max(
            policy.min_identity_confidence,
            _MIN_RELATION_CONFIDENCE,
        ),
        precall_eligibility=precall_eligibility,
        eligible_claims=eligible_audits,
        upgraded_claim_ids=upgraded_ids,
        original_certificate_status=base_certificate.status,
        final_certificate_status=final_certificate.status,
        final_certificate=final_certificate,
    )


__all__ = [
    "EligibleRelationFusionClaim",
    "RelationFusionContextIssue",
    "RelationFusionEligibilityReason",
    "RelationReviewQualityContext",
    "VisualRelationFusionEligibility",
    "VisualRelationFusionResult",
    "all_visual_relation_blockers_reviewable_except",
    "assess_visual_relation_fusion_eligibility",
    "fuse_visual_relation_evidence",
    "is_reviewable_weak_geometry_failure",
]
