"""Conservative fusion of an independent relation graph into a visual certificate.

The base pixel-geometry certificate remains authoritative for every result
except one deliberately narrow uncertainty: an ``on_rack`` claim whose only
issue is that 2-D evidence cannot verify rack depth/contact.  Such a claim may
be upgraded only when an independently produced, same-image relation graph
reports the exact ``rack_membership`` edge with high-confidence evidence that
is stronger than projection alone.

This module performs no model calls and writes no artifacts.  Instead it
returns a strict audit model that binds the base certificate and relation
observation by semantic SHA256 while carrying the newly derived legal
``VisualGroundingCertificate``.
"""

from __future__ import annotations

import hashlib
import json
from typing import List, Literal, Set

from pydantic import Field, field_validator, model_validator

from unidomain.online_repair.relation_graph_stage import (
    CandidateRelationClaim,
    IndependentRelationEvidence,
    RelationGraphObservation,
    evaluate_candidate_relation_evidence,
)
from unidomain.online_repair.schemas import StrictModel
from unidomain.online_repair.visual_grounding import (
    VisualCertificateStatus,
    VisualClaimResult,
    VisualGroundingCertificate,
    VisualGroundingPolicy,
    VisualGroundingRequest,
)

_RACK_DEPTH_ISSUE = "rack_depth_or_contact_unverified"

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


class EligibleRelationFusionClaim(StrictModel):
    """Independent evidence and disposition for one narrowly eligible claim."""

    candidate_claim: CandidateRelationClaim
    independent_evidence: IndependentRelationEvidence
    upgraded: bool

    @model_validator(mode="after")
    def validate_claim_audit(self) -> "EligibleRelationFusionClaim":
        if self.candidate_claim.relation_kind != "rack_membership":
            raise ValueError(
                "visual relation fusion accepts only rack_membership claims"
            )
        if (
            self.independent_evidence.claim_id
            != self.candidate_claim.claim_id
        ):
            raise ValueError(
                "independent evidence must reference the candidate claim"
            )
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
                raise ValueError(
                    "a positive relation-review decision requires eligible IDs"
                )
        elif self.eligible_claim_ids or self.reason == "eligible":
            raise ValueError(
                "a negative relation-review decision cannot expose eligible IDs"
            )
        return self


class VisualRelationFusionResult(StrictModel):
    """Auditable binding between two visual sources and the fused certificate."""

    schema_version: Literal["unidomain-visual-relation-fusion-v1"]
    request_sha256: str
    policy_sha256: str
    base_certificate_semantic_sha256: str
    relation_observation_semantic_sha256: str
    relation_context_valid: bool
    relation_context_issues: List[RelationFusionContextIssue] = Field(
        default_factory=list
    )
    min_relation_confidence: float = Field(ge=0.0, le=1.0)
    precall_eligibility: VisualRelationFusionEligibility
    eligible_claims: List[EligibleRelationFusionClaim] = Field(
        default_factory=list
    )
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
        if len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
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
        if self.relation_context_valid != (
            not self.relation_context_issues
        ):
            raise ValueError(
                "relation_context_valid disagrees with context issues"
            )
        claim_ids = [
            item.candidate_claim.claim_id
            for item in self.eligible_claims
        ]
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("eligible fusion claim IDs must be unique")
        if claim_ids != self.precall_eligibility.eligible_claim_ids:
            raise ValueError(
                "fusion evidence must cover every pre-call eligible claim"
            )
        expected_upgrades = [
            item.candidate_claim.claim_id
            for item in self.eligible_claims
            if (
                self.relation_context_valid
                and item.independent_evidence.status == "PASS"
            )
        ]
        if any(
            item.upgraded
            != (
                self.relation_context_valid
                and item.independent_evidence.status == "PASS"
            )
            for item in self.eligible_claims
        ):
            raise ValueError(
                "claim upgrade disposition disagrees with evidence/context"
            )
        if self.upgraded_claim_ids != expected_upgrades:
            raise ValueError(
                "upgraded claim IDs disagree with eligible claim records"
            )
        if (
            not self.relation_context_valid
            and self.upgraded_claim_ids
        ):
            raise ValueError(
                "a context-mismatched relation graph cannot upgrade claims"
            )
        if (
            self.final_certificate_status
            != self.final_certificate.status
        ):
            raise ValueError(
                "final certificate status field disagrees with certificate"
            )
        if self.final_certificate.request_sha256 != self.request_sha256:
            raise ValueError("final certificate request binding changed")
        if self.final_certificate.policy_sha256 != self.policy_sha256:
            raise ValueError("final certificate policy binding changed")
        if self.upgraded_claim_ids:
            if (
                self.final_certificate.relation_observation_semantic_sha256
                != self.relation_observation_semantic_sha256
                or self.final_certificate.relation_upgraded_claim_ids
                != self.upgraded_claim_ids
            ):
                raise ValueError(
                    "final certificate lost its relation-observation binding"
                )
        elif (
            self.final_certificate.relation_observation_semantic_sha256
            is not None
            or self.final_certificate.relation_upgraded_claim_ids
        ):
            raise ValueError(
                "non-upgraded certificate cannot claim relation evidence"
            )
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

    expected = {entity.object_id for entity in request.entities}
    observed = {
        assignment.child_id for assignment in observation.assignments
    }
    if observed != expected:
        issues.append("entity_roster_mismatch")

    parent_by_child = {
        assignment.child_id: assignment.parent_id
        for assignment in observation.assignments
        if assignment.status == "RESOLVED"
    }
    if any(
        parent_id not in expected
        for parent_id in parent_by_child.values()
    ) or any(
        competitor not in expected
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
    return issues


def _identity_claims_pass(
    *,
    request: VisualGroundingRequest,
    result_by_id: dict[str, VisualClaimResult],
    subjects: Set[str],
) -> bool:
    identity_claim_ids = [
        claim.claim_id
        for claim in request.claims
        if claim.kind == "object_identity" and claim.subject in subjects
    ]
    return all(
        result_by_id[claim_id].status == "PASS"
        for claim_id in identity_claim_ids
    )


def _is_eligible_rack_claim(
    *,
    claim_id: str,
    request: VisualGroundingRequest,
    result_by_id: dict[str, VisualClaimResult],
) -> bool:
    claim_by_id = {claim.claim_id: claim for claim in request.claims}
    claim = claim_by_id[claim_id]
    result = result_by_id[claim_id]
    issue_codes = [issue.code for issue in result.issues]
    if not (
        result.status == "UNKNOWN"
        and issue_codes
        and all(code == _RACK_DEPTH_ISSUE for code in issue_codes)
        and claim.kind == "direct_support"
        and claim.predicate == "on_rack"
        and claim.target is not None
    ):
        return False

    entity_by_id = {
        entity.object_id: entity for entity in request.entities
    }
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
) -> VisualRelationFusionEligibility:
    """Return a positive pre-call decision only if every blocker is fusible.

    This function is intentionally independent of a relation observation so
    callers can avoid an extra VLM call when the base certificate already has
    a FAIL, identity uncertainty, request-level issue, or any unsupported
    UNKNOWN category.
    """

    if not base_certificate.is_bound_to(request=request, policy=policy):
        raise ValueError(
            "base visual certificate is not bound to the request and policy"
        )
    if base_certificate.status != "UNKNOWN":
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

    nonpass_claim_ids = [
        result.claim_id
        for result in base_certificate.claim_results
        if result.status != "PASS"
    ]
    if not nonpass_claim_ids:
        return VisualRelationFusionEligibility(
            schema_version="unidomain-visual-relation-eligibility-v1",
            should_run_relation_review=False,
            reason="no_nonpass_claims",
        )
    result_by_id = {
        result.claim_id: result
        for result in base_certificate.claim_results
    }
    if not all(
        _is_eligible_rack_claim(
            claim_id=claim_id,
            request=request,
            result_by_id=result_by_id,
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


def _certificate_with_fused_results(
    *,
    base: VisualGroundingCertificate,
    results: List[VisualClaimResult],
    relation_observation_semantic_sha256: str,
    upgraded_claim_ids: List[str],
) -> VisualGroundingCertificate:
    if base.applicability == "NOT_APPLICABLE":
        return VisualGroundingCertificate.model_validate(
            base.model_dump(mode="json")
        )

    status: VisualCertificateStatus = "PASS"
    result_statuses = [result.status for result in results]
    issue_verdicts = [issue.verdict for issue in base.issues]
    if "FAIL" in result_statuses or "FAIL" in issue_verdicts:
        status = "FAIL"
    elif "UNKNOWN" in result_statuses or "UNKNOWN" in issue_verdicts:
        status = "UNKNOWN"
    return VisualGroundingCertificate(
        schema_version=(
            "unidomain-visual-grounding-certificate-v2"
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
        relation_observation_semantic_sha256=(
            relation_observation_semantic_sha256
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
) -> VisualRelationFusionResult:
    """Narrowly upgrade rack-depth UNKNOWNs using same-image strong evidence."""

    if not base_certificate.is_bound_to(
        request=request,
        policy=policy,
    ):
        raise ValueError(
            "base visual certificate is not bound to the request and policy"
        )

    context_issues = _relation_context_issues(
        request=request,
        observation=relation_observation,
    )
    context_valid = not context_issues
    precall_eligibility = assess_visual_relation_fusion_eligibility(
        request=request,
        base_certificate=base_certificate,
        policy=policy,
    )
    permitted_claim_ids = set(precall_eligibility.eligible_claim_ids)
    claim_by_id = {claim.claim_id: claim for claim in request.claims}
    eligible_audits: List[EligibleRelationFusionClaim] = []
    upgraded_ids: List[str] = []
    fused_results: List[VisualClaimResult] = []

    for base_result in base_certificate.claim_results:
        if base_result.claim_id not in permitted_claim_ids:
            fused_results.append(
                VisualClaimResult.model_validate(
                    base_result.model_dump(mode="json")
                )
            )
            continue

        source_claim = claim_by_id[base_result.claim_id]
        assert source_claim.target is not None
        candidate_claim = CandidateRelationClaim(
            claim_id=source_claim.claim_id,
            child_id=source_claim.subject,
            parent_id=source_claim.target,
            relation_kind="rack_membership",
        )
        evidence = evaluate_candidate_relation_evidence(
            claim=candidate_claim,
            observation=relation_observation,
            min_confidence=policy.min_identity_confidence,
        )
        upgraded = context_valid and evidence.status == "PASS"
        eligible_audits.append(
            EligibleRelationFusionClaim(
                candidate_claim=candidate_claim,
                independent_evidence=evidence,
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
            fused_results.append(
                VisualClaimResult.model_validate(
                    base_result.model_dump(mode="json")
                )
            )

    relation_observation_sha256 = _semantic_sha256(
        relation_observation
    )
    final_certificate = _certificate_with_fused_results(
        base=base_certificate,
        results=fused_results,
        relation_observation_semantic_sha256=(
            relation_observation_sha256
        ),
        upgraded_claim_ids=upgraded_ids,
    )
    if not final_certificate.is_bound_to(request=request, policy=policy):
        raise RuntimeError("fused certificate lost its frozen request binding")

    return VisualRelationFusionResult(
        schema_version="unidomain-visual-relation-fusion-v1",
        request_sha256=base_certificate.request_sha256,
        policy_sha256=base_certificate.policy_sha256,
        base_certificate_semantic_sha256=_semantic_sha256(
            base_certificate
        ),
        relation_observation_semantic_sha256=relation_observation_sha256,
        relation_context_valid=context_valid,
        relation_context_issues=context_issues,
        min_relation_confidence=policy.min_identity_confidence,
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
    "VisualRelationFusionEligibility",
    "VisualRelationFusionResult",
    "assess_visual_relation_fusion_eligibility",
    "fuse_visual_relation_evidence",
]
