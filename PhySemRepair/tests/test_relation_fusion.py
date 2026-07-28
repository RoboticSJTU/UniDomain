"""Tests for conservative fusion of independent rack-relation evidence."""

import hashlib
import json
from pathlib import Path

import pytest
from physemrepair.pddl_parsing import parse_problem_text
from physemrepair.physical_contract import load_physical_contract
from physemrepair.relation_fusion import (
    RelationReviewQualityContext,
    all_visual_relation_blockers_reviewable_except,
    assess_visual_relation_fusion_eligibility,
    fuse_visual_relation_evidence,
)
from physemrepair.relation_graph_review import (
    PhysicalParentAssignment,
    RelationGraphEntitySpec,
    RelationGraphObservation,
    RelationGraphRequest,
)
from physemrepair.visual_grounding_verifier import (
    NormalizedBox,
    VisualClaimResult,
    VisualEntityObservation,
    VisualEntitySpec,
    VisualGroundingCertificate,
    VisualGroundingClaim,
    VisualGroundingIssue,
    VisualGroundingObservation,
    VisualGroundingRequest,
    VisualImageReceipt,
    build_visual_grounding_request,
    certify_visual_grounding,
    load_visual_grounding_policy,
)

ROOT = Path(__file__).resolve().parent / "fixtures"
CONTRACT = load_physical_contract(ROOT / "data/physemrepair/physical_semantics.json")
POLICY = load_visual_grounding_policy()
IMAGE = VisualImageReceipt(sha256="a" * 64, width=1000, height=800)


def _problem():
    return parse_problem_text(
        """
        (define (problem rack-fusion)
          (:domain d)
          (:objects robot rack bowl)
          (:init
            (rack rack)
            (bowl bowl)
            (hand_free robot)
            (on_rack bowl rack))
          (:goal (and (on_rack bowl rack)))
        )
        """
    )


def _request():
    return build_visual_grounding_request(
        problem=_problem(),
        plan=[],
        contract=CONTRACT,
        image=IMAGE,
    )


def _visible(object_id, box):
    return VisualEntityObservation(
        object_id=object_id,
        status="VISIBLE",
        region_source="vlm_bbox",
        bbox=NormalizedBox(
            x_min=box[0],
            y_min=box[1],
            x_max=box[2],
            y_max=box[3],
        ),
        confidence=0.95,
        visible_cues=["one uniquely localized object"],
    )


def _base_certificate(*, fail=False):
    request = _request()
    bowl_box = (0, 100, 50, 200) if fail else (200, 100, 400, 350)
    observation = VisualGroundingObservation(
        schema_version="unidomain-visual-grounding-observation-v1",
        image=IMAGE,
        gravity_axis="positive_y",
        producer="base-region-model",
        entities=[
            _visible("bowl", bowl_box),
            _visible("rack", (100, 250, 900, 700)),
        ],
    )
    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )
    return request, certificate


def _relation_observation(
    request,
    *,
    evidence_kind="front_occlusion",
    confidence=0.95,
    image=IMAGE,
    gravity_axis="positive_y",
    include_rack=True,
):
    assignments = [
        PhysicalParentAssignment(
            child_id="bowl",
            status="RESOLVED",
            parent_id="rack",
            relation_kind="rack_membership",
            evidence_kind=evidence_kind,
            confidence=confidence,
            evidence_cues=["front rack rail visibly occludes the bowl rim"],
        )
    ]
    if include_rack:
        assignments.append(
            PhysicalParentAssignment(
                child_id="rack",
                status="UNOBSERVED",
                confidence=0.9,
                evidence_cues=["rack has no requested parent in view"],
            )
        )
    assert {
        "bowl",
        "rack",
    }.issubset(
        {entity.object_id for entity in request.entities}
    )
    return RelationGraphObservation(
        schema_version="unidomain-relation-graph-observation-v1",
        image=image,
        gravity_axis=gravity_axis,
        producer="independent-relation-model",
        assignments=assignments,
    )


def _semantic_sha256(model):
    encoded = json.dumps(
        model.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _replace_results(
    base,
    replacements,
):
    results = [replacements.get(result.claim_id, result) for result in base.claim_results]
    statuses = [result.status for result in results]
    verdicts = [issue.verdict for issue in base.issues]
    status = "PASS"
    if "FAIL" in statuses or "FAIL" in verdicts:
        status = "FAIL"
    elif "UNKNOWN" in statuses or "UNKNOWN" in verdicts:
        status = "UNKNOWN"
    return VisualGroundingCertificate(
        schema_version="unidomain-visual-grounding-certificate-v1",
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
    )


def _relation_claim_id(request):
    return next(claim.claim_id for claim in request.claims if claim.predicate == "on_rack")


def test_precall_eligibility_returns_exact_rack_depth_claim_ids():
    request, base = _base_certificate()
    relation_id = _relation_claim_id(request)

    decision = assess_visual_relation_fusion_eligibility(
        request=request,
        base_certificate=base,
        policy=POLICY,
    )

    assert decision.should_run_relation_review is True
    assert decision.eligible_claim_ids == [relation_id]
    assert decision.reason == "eligible"


def test_scene_root_exemption_keeps_unrelated_blockers_strict():
    problem = parse_problem_text(
        """
        (define (problem scene-root-exemption)
          (:domain d)
          (:objects robot rack bowl root)
          (:init
            (rack rack)
            (bowl bowl)
            (hand_free robot)
            (on_rack bowl rack)
            (on_floor root))
          (:goal (and (on_rack bowl rack) (on_floor root)))
        )
        """
    )
    request = build_visual_grounding_request(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        image=IMAGE,
    )
    observation = VisualGroundingObservation(
        schema_version="unidomain-visual-grounding-observation-v1",
        image=IMAGE,
        gravity_axis="positive_y",
        producer="scene-root-test-observer",
        entities=[
            _visible("bowl", (200, 100, 400, 350)),
            _visible("rack", (100, 250, 900, 700)),
            _visible("root", (450, 500, 550, 600)),
        ],
    )
    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )
    floor_claim_id = next(
        claim.claim_id
        for claim in request.claims
        if claim.predicate == "on_floor"
    )

    ordinary = assess_visual_relation_fusion_eligibility(
        request=request,
        base_certificate=certificate,
        policy=POLICY,
    )
    specialized = (
        all_visual_relation_blockers_reviewable_except(
            request=request,
            base_certificate=certificate,
            policy=POLICY,
            exempt_claim_ids={floor_claim_id},
        )
    )

    assert ordinary.should_run_relation_review is False
    assert specialized is True
    assert (
        all_visual_relation_blockers_reviewable_except(
            request=request,
            base_certificate=certificate,
            policy=POLICY,
            exempt_claim_ids={
                next(
                    claim.claim_id
                    for claim in request.claims
                    if claim.kind == "object_identity"
                    and claim.subject == "root"
                )
            },
        )
        is False
    )


def test_partial_unique_rack_item_is_relation_review_eligible():
    request = _request()
    observation = VisualGroundingObservation(
        schema_version="unidomain-visual-grounding-observation-v1",
        image=IMAGE,
        gravity_axis="positive_y",
        producer="partial-mask-plus-fixture-observer",
        entities=[
            VisualEntityObservation(
                object_id="bowl",
                status="PARTIALLY_VISIBLE",
                region_source="mask_bbox",
                bbox=NormalizedBox(
                    x_min=200,
                    y_min=100,
                    x_max=400,
                    y_max=220,
                ),
                confidence=0.95,
                visible_cues=["unique color region; lower extent occluded by rack"],
            ),
            _visible("rack", (100, 250, 900, 700)),
        ],
    )
    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )
    relation_id = _relation_claim_id(request)
    relation_result = next(
        result
        for result in certificate.claim_results
        if result.claim_id == relation_id
    )

    assert relation_result.status == "UNKNOWN"
    assert {issue.code for issue in relation_result.issues} == {
        "contact_extent_incomplete"
    }
    decision = assess_visual_relation_fusion_eligibility(
        request=request,
        base_certificate=certificate,
        policy=POLICY,
    )
    assert decision.should_run_relation_review is True
    assert decision.eligible_claim_ids == [relation_id]


def test_only_exact_rack_depth_unknown_is_upgraded_by_strong_same_image_edge():
    request, base = _base_certificate()
    relation = _relation_observation(request)
    relation_id = _relation_claim_id(request)

    result = fuse_visual_relation_evidence(
        request=request,
        base_certificate=base,
        policy=POLICY,
        relation_observation=relation,
    )

    assert base.status == "UNKNOWN"
    assert result.original_certificate_status == "UNKNOWN"
    assert result.final_certificate_status == "PASS"
    assert result.final_certificate.status == "PASS"
    assert result.final_certificate.schema_version == ("unidomain-visual-grounding-certificate-v2")
    assert result.final_certificate.is_bound_to(
        request=request,
        policy=POLICY,
    )
    assert result.final_certificate.is_bound_to_relation_observation(relation)
    changed_relation = relation.model_copy(update={"producer": "different-relation-producer"})
    assert not result.final_certificate.is_bound_to_relation_observation(changed_relation)
    assert result.relation_context_valid is True
    assert result.relation_context_issues == []
    assert result.upgraded_claim_ids == [relation_id]
    assert len(result.eligible_claims) == 1
    audit = result.eligible_claims[0]
    assert audit.candidate_claim.child_id == "bowl"
    assert audit.candidate_claim.parent_id == "rack"
    assert audit.candidate_claim.relation_kind == "rack_membership"
    assert audit.independent_evidence.status == "PASS"
    assert audit.upgraded is True
    fused_relation = next(claim for claim in result.final_certificate.claim_results if claim.claim_id == relation_id)
    assert fused_relation.status == "PASS"
    assert fused_relation.issues == []
    assert result.relation_observation_semantic_sha256 == (_semantic_sha256(relation))
    assert result.final_certificate.relation_observation_semantic_sha256 == result.relation_observation_semantic_sha256
    assert result.final_certificate.relation_upgraded_claim_ids == [relation_id]
    assert result.base_certificate_semantic_sha256 == _semantic_sha256(base)


def test_projection_only_relation_evidence_cannot_upgrade():
    request, base = _base_certificate()

    result = fuse_visual_relation_evidence(
        request=request,
        base_certificate=base,
        policy=POLICY,
        relation_observation=_relation_observation(
            request,
            evidence_kind="projection_only",
        ),
    )

    assert result.final_certificate_status == "UNKNOWN"
    assert result.upgraded_claim_ids == []
    assert len(result.eligible_claims) == 1
    audit = result.eligible_claims[0]
    assert audit.independent_evidence.status == "UNKNOWN"
    assert audit.independent_evidence.reason == "projection_only"
    assert audit.upgraded is False


def test_below_policy_relation_confidence_cannot_upgrade():
    request, base = _base_certificate()

    result = fuse_visual_relation_evidence(
        request=request,
        base_certificate=base,
        policy=POLICY,
        relation_observation=_relation_observation(
            request,
            confidence=POLICY.min_identity_confidence - 0.01,
        ),
    )

    assert result.min_relation_confidence == 0.9
    assert result.final_certificate_status == "UNKNOWN"
    assert result.eligible_claims[0].independent_evidence.reason == ("below_confidence_threshold")


def test_base_fail_is_never_upgraded():
    request, base = _base_certificate(fail=True)

    result = fuse_visual_relation_evidence(
        request=request,
        base_certificate=base,
        policy=POLICY,
        relation_observation=_relation_observation(request),
    )

    assert base.status == "FAIL"
    assert result.eligible_claims == []
    assert result.upgraded_claim_ids == []
    assert result.final_certificate_status == "FAIL"
    assert result.final_certificate.model_dump(mode="json") == base.model_dump(mode="json")
    eligibility = assess_visual_relation_fusion_eligibility(
        request=request,
        base_certificate=base,
        policy=POLICY,
    )
    assert eligibility.should_run_relation_review is False
    assert eligibility.eligible_claim_ids == []
    assert eligibility.reason == "base_status_not_unknown"


def test_weak_rack_fail_is_eligible_but_strong_bbox_fail_is_not():
    request, base = _base_certificate(fail=True)
    weak = RelationReviewQualityContext(
        schema_version="unidomain-relation-review-quality-v1",
        observation_semantic_sha256="c" * 64,
        strong_bbox_entity_ids=[],
        strong_surface_entity_ids=[],
    )
    strong = weak.model_copy(update={"strong_bbox_entity_ids": ["bowl", "rack"]})

    weak_decision = assess_visual_relation_fusion_eligibility(
        request=request,
        base_certificate=base,
        policy=POLICY,
        quality_context=weak,
    )
    strong_decision = assess_visual_relation_fusion_eligibility(
        request=request,
        base_certificate=base,
        policy=POLICY,
        quality_context=strong,
    )

    assert weak_decision.should_run_relation_review
    assert not strong_decision.should_run_relation_review


@pytest.mark.parametrize(
    ("kind", "predicate", "parent_type", "issue_code", "relation_kind", "cue"),
    [
        (
            "direct_support",
            "on_table",
            "table",
            "fixture_support_surface_missing",
            "direct_support",
            "visible_contact",
        ),
        (
            "direct_support",
            "on_table",
            "table",
            "competing_rack_membership_unresolved",
            "direct_support",
            "visible_contact",
        ),
        (
            "inside",
            "in_bowl",
            "bowl",
            "containment_depth_unverified",
            "inside",
            "enclosure",
        ),
    ],
)
def test_table_and_inside_unknowns_use_exact_relation_kind(
    kind,
    predicate,
    parent_type,
    issue_code,
    relation_kind,
    cue,
):
    request = VisualGroundingRequest(
        schema_version="unidomain-visual-grounding-request-v1",
        applicability="REQUIRED",
        image=IMAGE,
        gravity_axis="positive_y",
        entities=[
            VisualEntitySpec(object_id="child"),
            VisualEntitySpec(
                object_id="parent",
                type_predicates=[parent_type],
                is_fixture=True,
            ),
        ],
        claims=[
            VisualGroundingClaim(
                claim_id="identity:child",
                kind="object_identity",
                subject="child",
            ),
            VisualGroundingClaim(
                claim_id="identity:parent",
                kind="object_identity",
                subject="parent",
            ),
            VisualGroundingClaim(
                claim_id=f"relation:{predicate}:child:parent",
                kind=kind,
                subject="child",
                target="parent",
                predicate=predicate,
            ),
        ],
        reason="test relation generalization",
    )
    relation_id = f"relation:{predicate}:child:parent"
    base = VisualGroundingCertificate(
        schema_version="unidomain-visual-grounding-certificate-v1",
        status="UNKNOWN",
        applicability="REQUIRED",
        policy_id=POLICY.policy_id,
        request_sha256=_semantic_sha256(request),
        image_receipt=IMAGE,
        policy_sha256=_semantic_sha256(POLICY),
        claim_ids=[claim.claim_id for claim in request.claims],
        checked_claim_count=3,
        claim_results=[
            VisualClaimResult(claim_id="identity:child", status="PASS"),
            VisualClaimResult(claim_id="identity:parent", status="PASS"),
            VisualClaimResult(
                claim_id=relation_id,
                status="UNKNOWN",
                issues=[
                    VisualGroundingIssue(
                        code=issue_code,
                        verdict="UNKNOWN",
                        explanation="test-only unresolved geometry",
                        claim_id=relation_id,
                        subjects=["child", "parent"],
                    )
                ],
            ),
        ],
    )
    relation = RelationGraphObservation(
        schema_version="unidomain-relation-graph-observation-v1",
        image=IMAGE,
        gravity_axis="positive_y",
        producer="independent-relation-model",
        assignments=[
            PhysicalParentAssignment(
                child_id="child",
                status="RESOLVED",
                parent_id="parent",
                relation_kind=relation_kind,
                evidence_kind=cue,
                confidence=0.95,
                evidence_cues=["exact strong relation cue"],
            ),
            PhysicalParentAssignment(
                child_id="parent",
                status="UNOBSERVED",
                confidence=0.9,
            ),
        ],
    )

    result = fuse_visual_relation_evidence(
        request=request,
        base_certificate=base,
        policy=POLICY,
        relation_observation=relation,
    )

    assert result.upgraded_claim_ids == [relation_id]
    assert result.final_certificate.status == "PASS"
    assert result.eligible_claims[0].candidate_claim.relation_kind == relation_kind


@pytest.mark.parametrize(
    "issue_codes",
    [
        ["entity_identity_ambiguous"],
        [
            "rack_depth_or_contact_unverified",
            "another_unknown",
        ],
    ],
)
def test_identity_or_any_other_unknown_issue_is_not_eligible(issue_codes):
    request, base = _base_certificate()
    relation_id = _relation_claim_id(request)
    replacement = VisualClaimResult(
        claim_id=relation_id,
        status="UNKNOWN",
        issues=[
            VisualGroundingIssue(
                code=code,
                verdict="UNKNOWN",
                explanation="test-only uncertainty",
                claim_id=relation_id,
                subjects=["bowl", "rack"],
            )
            for code in issue_codes
        ],
    )
    modified = _replace_results(base, {relation_id: replacement})

    result = fuse_visual_relation_evidence(
        request=request,
        base_certificate=modified,
        policy=POLICY,
        relation_observation=_relation_observation(request),
    )

    assert result.eligible_claims == []
    assert result.upgraded_claim_ids == []
    assert result.final_certificate.model_dump(mode="json") == modified.model_dump(mode="json")


def test_separate_identity_unknown_blocks_rack_upgrade():
    request, base = _base_certificate()
    identity_id = next(
        claim.claim_id for claim in request.claims if claim.kind == "object_identity" and claim.subject == "bowl"
    )
    identity_unknown = VisualClaimResult(
        claim_id=identity_id,
        status="UNKNOWN",
        issues=[
            VisualGroundingIssue(
                code="entity_identity_ambiguous",
                verdict="UNKNOWN",
                explanation="bowl identity is ambiguous",
                claim_id=identity_id,
                subjects=["bowl"],
            )
        ],
    )
    modified = _replace_results(base, {identity_id: identity_unknown})

    result = fuse_visual_relation_evidence(
        request=request,
        base_certificate=modified,
        policy=POLICY,
        relation_observation=_relation_observation(request),
    )

    assert result.eligible_claims == []
    assert result.upgraded_claim_ids == []
    assert result.final_certificate_status == "UNKNOWN"
    final_identity = next(claim for claim in result.final_certificate.claim_results if claim.claim_id == identity_id)
    assert final_identity.status == "UNKNOWN"
    eligibility = assess_visual_relation_fusion_eligibility(
        request=request,
        base_certificate=modified,
        policy=POLICY,
    )
    assert eligibility.should_run_relation_review is False
    assert eligibility.eligible_claim_ids == []
    assert eligibility.reason == "nonpass_claim_not_rack_depth_eligible"


def test_certificate_level_issue_blocks_relation_review_call():
    request, base = _base_certificate()
    certificate_issue = VisualGroundingIssue(
        code="visual_observation_context_unknown",
        verdict="UNKNOWN",
        explanation="test-only certificate-level blocker",
    )
    modified = VisualGroundingCertificate(
        schema_version="unidomain-visual-grounding-certificate-v1",
        status="UNKNOWN",
        applicability=base.applicability,
        policy_id=base.policy_id,
        request_sha256=base.request_sha256,
        image_receipt=base.image_receipt,
        policy_sha256=base.policy_sha256,
        claim_ids=list(base.claim_ids),
        checked_claim_count=base.checked_claim_count,
        claim_results=list(base.claim_results),
        issues=[certificate_issue],
    )

    decision = assess_visual_relation_fusion_eligibility(
        request=request,
        base_certificate=modified,
        policy=POLICY,
    )

    assert decision.should_run_relation_review is False
    assert decision.eligible_claim_ids == []
    assert decision.reason == "certificate_level_issues_present"
    fusion = fuse_visual_relation_evidence(
        request=request,
        base_certificate=modified,
        policy=POLICY,
        relation_observation=_relation_observation(request),
    )
    assert fusion.precall_eligibility == decision
    assert fusion.eligible_claims == []
    assert fusion.upgraded_claim_ids == []
    assert fusion.final_certificate.model_dump(mode="json") == modified.model_dump(mode="json")


def test_other_unknown_claim_blocks_relation_review_call():
    request, base = _base_certificate()
    relation_id = _relation_claim_id(request)
    other_unknown = VisualClaimResult(
        claim_id=relation_id,
        status="UNKNOWN",
        issues=[
            VisualGroundingIssue(
                code="rack_depth_or_contact_unverified",
                verdict="UNKNOWN",
                explanation="depth is unknown",
                claim_id=relation_id,
                subjects=["bowl", "rack"],
            ),
            VisualGroundingIssue(
                code="nonexclusive_physical_parent",
                verdict="UNKNOWN",
                explanation="another parent remains plausible",
                claim_id=relation_id,
                subjects=["bowl", "rack"],
            ),
        ],
    )
    modified = _replace_results(base, {relation_id: other_unknown})

    decision = assess_visual_relation_fusion_eligibility(
        request=request,
        base_certificate=modified,
        policy=POLICY,
    )

    assert decision.should_run_relation_review is False
    assert decision.eligible_claim_ids == []
    assert decision.reason == "nonpass_claim_not_rack_depth_eligible"


@pytest.mark.parametrize(
    ("image", "gravity_axis", "expected_issues"),
    [
        (
            VisualImageReceipt(
                sha256="b" * 64,
                width=1000,
                height=800,
            ),
            "positive_y",
            ["image_receipt_mismatch"],
        ),
        (
            IMAGE,
            "positive_x",
            ["gravity_axis_mismatch"],
        ),
        (
            VisualImageReceipt(
                sha256="b" * 64,
                width=1000,
                height=800,
            ),
            "positive_x",
            [
                "image_receipt_mismatch",
                "gravity_axis_mismatch",
            ],
        ),
    ],
)
def test_relation_receipt_or_gravity_mismatch_never_upgrades(
    image,
    gravity_axis,
    expected_issues,
):
    request, base = _base_certificate()

    result = fuse_visual_relation_evidence(
        request=request,
        base_certificate=base,
        policy=POLICY,
        relation_observation=_relation_observation(
            request,
            image=image,
            gravity_axis=gravity_axis,
        ),
    )

    assert result.relation_context_valid is False
    assert result.relation_context_issues == expected_issues
    assert result.eligible_claims[0].independent_evidence.status == "PASS"
    assert result.eligible_claims[0].upgraded is False
    assert result.upgraded_claim_ids == []
    assert result.final_certificate_status == "UNKNOWN"


def test_unbound_partial_relation_roster_never_upgrades():
    request, base = _base_certificate()

    result = fuse_visual_relation_evidence(
        request=request,
        base_certificate=base,
        policy=POLICY,
        relation_observation=_relation_observation(
            request,
            include_rack=False,
        ),
    )

    assert result.relation_context_valid is False
    assert result.relation_context_issues == [
        "entity_roster_mismatch"
    ]
    assert result.upgraded_claim_ids == []
    assert result.final_certificate_status == "UNKNOWN"


def test_exact_bound_relation_subrequest_can_upgrade_one_claim():
    request = _request()
    request = VisualGroundingRequest.model_validate(
        request.model_copy(
            update={
                "entities": [
                    *request.entities,
                    VisualEntitySpec(
                        object_id="irrelevant",
                        type_predicates=["block"],
                        required_identity=False,
                        can_directly_support=True,
                    ),
                ]
            }
        ).model_dump(mode="json")
    )
    observation = VisualGroundingObservation(
        schema_version=(
            "unidomain-visual-grounding-observation-v1"
        ),
        image=IMAGE,
        gravity_axis="positive_y",
        producer="base-region-model",
        entities=[
            _visible("bowl", (200, 100, 400, 350)),
            _visible("rack", (100, 250, 900, 700)),
            _visible("irrelevant", (800, 100, 900, 200)),
        ],
    )
    base = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )
    relation_request = RelationGraphRequest(
        schema_version="unidomain-relation-graph-request-v1",
        image=IMAGE,
        gravity_axis="positive_y",
        entities=[
            RelationGraphEntitySpec(
                object_id=entity.object_id,
                type_predicates=list(entity.type_predicates),
            )
            for entity in request.entities
            if entity.object_id in {"bowl", "rack"}
        ],
    )
    relation = _relation_observation(request)

    result = fuse_visual_relation_evidence(
        request=request,
        base_certificate=base,
        policy=POLICY,
        relation_observation=relation,
        relation_request=relation_request,
    )

    assert result.schema_version.endswith("-v3")
    assert result.relation_context_valid is True
    assert result.relation_request_semantic_sha256 is not None
    assert result.final_certificate.schema_version.endswith("-v3")
    assert result.final_certificate.is_bound_to_relation_request(
        relation_request
    )
    assert result.upgraded_claim_ids == [
        "relation:on_rack:bowl:rack"
    ]
    assert result.final_certificate_status == "PASS"


def test_relation_entity_outside_full_roster_never_upgrades():
    request, base = _base_certificate()
    relation = _relation_observation(request)
    relation = relation.model_copy(
        update={
            "assignments": [
                *relation.assignments,
                PhysicalParentAssignment(
                    child_id="intruder",
                    status="UNOBSERVED",
                    confidence=0.9,
                    evidence_cues=["not part of the frozen request"],
                ),
            ]
        }
    )

    result = fuse_visual_relation_evidence(
        request=request,
        base_certificate=base,
        policy=POLICY,
        relation_observation=relation,
    )

    assert result.relation_context_valid is False
    assert result.relation_context_issues == [
        "entity_roster_mismatch"
    ]
    assert result.upgraded_claim_ids == []
    assert result.final_certificate_status == "UNKNOWN"


def test_unbound_base_certificate_is_rejected():
    request, base = _base_certificate()
    changed_policy = POLICY.model_copy(update={"min_identity_confidence": (POLICY.min_identity_confidence - 0.01)})

    with pytest.raises(ValueError, match="not bound"):
        fuse_visual_relation_evidence(
            request=request,
            base_certificate=base,
            policy=changed_policy,
            relation_observation=_relation_observation(request),
        )
