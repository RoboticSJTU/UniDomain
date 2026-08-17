"""Tests for task-independent scene-surface/root-support reconciliation."""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path

import pytest
from physemrepair.color_regions import AdaptiveColorRegionResult
from physemrepair.models import (
    DirectLocationDecision,
    EntityRosterEntry,
    OrderedSupportChain,
    PhysicalReviewInput,
    PhysicalStateReview,
)
from physemrepair.physical_contract import load_physical_contract
from physemrepair.pipeline import (
    _build_scene_relation_region_request,
    _relation_request_covers_region_request,
)
from physemrepair.relation_fusion import RelationReviewQualityContext
from physemrepair.relation_graph_review import (
    PhysicalParentAssignment,
    RelationGraphEntitySpec,
    RelationGraphObservation,
    RelationGraphRequest,
    build_relation_graph_request,
)
from physemrepair.scene_surface_reconciliation import (
    reconcile_scene_root_supports,
)
from physemrepair.visual_evidence_stage import (
    VisualRegionEntitySpec,
    VisualRegionRequest,
)
from physemrepair.visual_grounding_verifier import (
    NormalizedBox,
    NormalizedPoint,
    NormalizedSupportSegment,
    VisualEntityObservation,
    VisualGroundingCertificate,
    VisualGroundingObservation,
    VisualGroundingRequest,
    VisualImageReceipt,
    load_visual_grounding_policy,
)

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
CONTRACT = load_physical_contract(
    PROJECT / "src/physemrepair/resources/physical_semantics.json"
)
VISUAL_POLICY = load_visual_grounding_policy(
    PROJECT / "src/physemrepair/resources/visual_grounding_policy.json"
)
IMAGE = VisualImageReceipt(
    sha256="0" * 64,
    width=1000,
    height=1000,
)


def _decision(subject, kind, target=None):
    return DirectLocationDecision(
        subject=subject,
        status="resolved",
        kind=kind,
        target=target,
        confidence=0.95,
        visible_evidence="reviewer evidence",
    )


def _review(*, root_kind="direct_support", root_target="drawer"):
    decisions = [
        _decision("left_top", "direct_support", "left_root"),
        _decision("left_root", root_kind, root_target),
        _decision("right_top", "direct_support", "right_root"),
        _decision("right_root", root_kind, root_target),
    ]
    chains = [
        OrderedSupportChain(
            top_to_bottom=["left_top", "left_root"],
            root_kind=root_kind,
            root_target=root_target,
            confidence=0.95,
            visible_evidence="left tower",
        ),
        OrderedSupportChain(
            top_to_bottom=["right_top", "right_root"],
            root_kind=root_kind,
            root_target=root_target,
            confidence=0.95,
            visible_evidence="right tower",
        ),
    ]
    return PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=decisions,
        ordered_support_chains=chains,
    )


def _review_input():
    return PhysicalReviewInput(
        schema_version="unidomain-physical-review-input-v1",
        entity_roster=[
            EntityRosterEntry(object_id="robot"),
            EntityRosterEntry(object_id="table", type_predicates=["table"]),
            EntityRosterEntry(object_id="drawer", type_predicates=["drawer"]),
            EntityRosterEntry(object_id="left_top"),
            EntityRosterEntry(object_id="left_root"),
            EntityRosterEntry(object_id="right_top"),
            EntityRosterEntry(object_id="right_root"),
        ],
        subjects_to_review=[
            "left_top",
            "left_root",
            "right_top",
            "right_root",
        ],
        physical_parent_kinds=[
            "direct_support",
            "inside",
            "held",
            "floor_support",
        ],
        allowed_new_fixture_types=["rack"],
    )


def _entity(object_id, box, *, surfaces=(), confidence=0.95, status="VISIBLE"):
    return VisualEntityObservation(
        object_id=object_id,
        status=status,
        region_source="mask_bbox" if box is not None else None,
        bbox=box,
        support_surfaces=list(surfaces),
        confidence=confidence,
    )


def _horizontal_observation(*, competing_drawer=False):
    table_surface = NormalizedSupportSegment(
        start=NormalizedPoint(x=90, y=700),
        end=NormalizedPoint(x=360, y=700),
    )
    drawer_box = (
        NormalizedBox(x_min=0, y_min=600, x_max=1000, y_max=900)
        if competing_drawer
        else NormalizedBox(x_min=700, y_min=500, x_max=900, y_max=800)
    )
    drawer_surfaces = (
        [
            NormalizedSupportSegment(
                start=NormalizedPoint(x=90, y=700),
                end=NormalizedPoint(x=360, y=700),
            )
        ]
        if competing_drawer
        else []
    )
    return VisualGroundingObservation(
        schema_version="unidomain-visual-grounding-observation-v1",
        image=IMAGE,
        gravity_axis="positive_y",
        producer="independent-test-observer",
        entities=[
            _entity(
                "left_root",
                NormalizedBox(
                    x_min=100,
                    y_min=620,
                    x_max=150,
                    y_max=700,
                ),
            ),
            _entity(
                "right_root",
                NormalizedBox(
                    x_min=300,
                    y_min=620,
                    x_max=350,
                    y_max=700,
                ),
            ),
            _entity(
                "table",
                NormalizedBox(
                    x_min=0,
                    y_min=600,
                    x_max=1000,
                    y_max=1000,
                ),
                surfaces=[table_surface],
            ),
            _entity(
                "drawer",
                drawer_box,
                surfaces=drawer_surfaces,
            ),
        ],
    )


def _semantic_sha256(value):
    payload = json.dumps(
        value.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _quality(observation, *, competing_drawer=False):
    strong_surfaces = ["table"]
    if competing_drawer:
        strong_surfaces.append("drawer")
    return RelationReviewQualityContext(
        schema_version="unidomain-relation-review-quality-v1",
        observation_semantic_sha256=_semantic_sha256(observation),
        strong_bbox_entity_ids=[
            "drawer",
            "left_root",
            "right_root",
        ],
        strong_surface_entity_ids=strong_surfaces,
        evidence_basis={
            "drawer": "bbox:mask_bbox",
            "left_root": "bbox:mask_bbox",
            "right_root": "bbox:mask_bbox",
            "table": "surface:independent-test",
        },
    )


def _root_parents(review):
    return {
        decision.subject: (decision.kind, decision.target)
        for decision in review.decisions
        if decision.subject in {"left_root", "right_root"}
    }


def test_interface_has_no_task_plan_or_problem_inputs():
    assert set(inspect.signature(reconcile_scene_root_supports).parameters) == {
        "review_input",
        "review",
        "observation",
        "quality_context",
        "contract",
        "visual_policy",
        "policy",
        "adaptive_color_regions",
        "relation_request",
        "relation_observation",
    }


def test_scene_relation_observation_requires_its_exact_request():
    observation = _horizontal_observation()
    relation = RelationGraphObservation(
        schema_version="unidomain-relation-graph-observation-v1",
        image=observation.image,
        gravity_axis=observation.gravity_axis,
        producer="unbound-test-observer",
        assignments=[],
    )

    with pytest.raises(
        ValueError,
        match="request and observation must be supplied together",
    ):
        reconcile_scene_root_supports(
            review_input=_review_input(),
            review=_review(),
            observation=observation,
            quality_context=_quality(observation),
            contract=CONTRACT,
            visual_policy=VISUAL_POLICY,
            relation_observation=relation,
        )


def test_shared_table_surface_replaces_wrong_drawer_roots():
    observation = _horizontal_observation()
    result = reconcile_scene_root_supports(
        review_input=_review_input(),
        review=_review(),
        observation=observation,
        quality_context=_quality(observation),
        contract=CONTRACT,
        visual_policy=VISUAL_POLICY,
    )

    assert result.status == "RECONCILED"
    assert result.reconciled_review is not None
    assert _root_parents(result.reconciled_review) == {
        "left_root": ("direct_support", "table"),
        "right_root": ("direct_support", "table"),
    }
    assert {
        (chain.root_kind, chain.root_target)
        for chain in result.reconciled_review.ordered_support_chains
    } == {("direct_support", "table")}
    assert all(item.disposition == "REPLACED" for item in result.root_results)
    assert len(result.change_log) == 2
    assert all(
        len(getattr(result, field)) == 64
        for field in (
            "review_input_semantic_sha256",
            "source_review_semantic_sha256",
            "observation_semantic_sha256",
            "quality_context_semantic_sha256",
            "contract_semantic_sha256",
            "visual_policy_semantic_sha256",
            "reconciliation_policy_semantic_sha256",
        )
    )


def test_independent_surface_survives_workspace_hypothesis_sidecar():
    observation = _horizontal_observation()
    quality = _quality(observation)
    quality = quality.model_copy(
        update={
            "evidence_basis": {
                **quality.evidence_basis,
                "table": (
                    "surface:independent-test"
                    "+surface_hypothesis:"
                    "numpy-pillow-adaptive-color-v1"
                ),
            }
        }
    )

    result = reconcile_scene_root_supports(
        review_input=_review_input(),
        review=_review(),
        observation=observation,
        quality_context=quality,
        contract=CONTRACT,
        visual_policy=VISUAL_POLICY,
    )

    assert result.status == "RECONCILED"
    assert result.reconciled_review is not None
    assert set(_root_parents(result.reconciled_review).values()) == {
        ("direct_support", "table")
    }


def test_strong_geometry_repairs_reversed_chains_before_root_reconciliation():
    wrong_review = PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=[
            _decision("left_root", "direct_support", "left_top"),
            _decision("left_top", "direct_support", "drawer"),
            _decision("right_root", "direct_support", "right_top"),
            _decision("right_top", "direct_support", "drawer"),
        ],
        ordered_support_chains=[
            OrderedSupportChain(
                top_to_bottom=["left_root", "left_top"],
                root_kind="direct_support",
                root_target="drawer",
                confidence=0.95,
                visible_evidence="reviewer reversed the left tower",
            ),
            OrderedSupportChain(
                top_to_bottom=["right_root", "right_top"],
                root_kind="direct_support",
                root_target="drawer",
                confidence=0.95,
                visible_evidence="reviewer reversed the right tower",
            ),
        ],
    )
    base_observation = _horizontal_observation()
    observation = base_observation.model_copy(
        update={
            "entities": [
                *base_observation.entities,
                _entity(
                    "left_top",
                    NormalizedBox(
                        x_min=100,
                        y_min=540,
                        x_max=150,
                        y_max=620,
                    ),
                ),
                _entity(
                    "right_top",
                    NormalizedBox(
                        x_min=300,
                        y_min=540,
                        x_max=350,
                        y_max=620,
                    ),
                ),
            ]
        }
    )
    quality = _quality(observation).model_copy(
        update={
            "strong_bbox_entity_ids": [
                "drawer",
                "left_top",
                "left_root",
                "right_top",
                "right_root",
            ]
        }
    )
    quality = quality.model_copy(
        update={"observation_semantic_sha256": _semantic_sha256(observation)}
    )

    result = reconcile_scene_root_supports(
        review_input=_review_input(),
        review=wrong_review,
        observation=observation,
        quality_context=quality,
        contract=CONTRACT,
        visual_policy=VISUAL_POLICY,
    )

    assert result.status == "RECONCILED"
    assert result.reconciled_review is not None
    assert [
        chain.top_to_bottom
        for chain in result.reconciled_review.ordered_support_chains
    ] == [
        ["left_top", "left_root"],
        ["right_top", "right_root"],
    ]
    decisions = {
        decision.subject: (decision.kind, decision.target)
        for decision in result.reconciled_review.decisions
    }
    assert decisions == {
        "left_root": ("direct_support", "table"),
        "left_top": ("direct_support", "left_root"),
        "right_root": ("direct_support", "table"),
        "right_top": ("direct_support", "right_root"),
    }
    assert all(
        chain_result.disposition == "REORDERED"
        for chain_result in result.chain_results
    )
    assert len(result.change_log) == 4


def test_shared_table_surface_replaces_unsupported_floor_label():
    observation = _horizontal_observation()
    result = reconcile_scene_root_supports(
        review_input=_review_input(),
        review=_review(root_kind="floor_support", root_target=None),
        observation=observation,
        quality_context=_quality(observation),
        contract=CONTRACT,
        visual_policy=VISUAL_POLICY,
    )

    assert result.status == "RECONCILED"
    assert result.reconciled_review is not None
    assert _root_parents(result.reconciled_review) == {
        "left_root": ("direct_support", "table"),
        "right_root": ("direct_support", "table"),
    }


def test_equally_supported_scene_roots_abstain_instead_of_guessing():
    observation = _horizontal_observation(competing_drawer=True)
    result = reconcile_scene_root_supports(
        review_input=_review_input(),
        review=_review(),
        observation=observation,
        quality_context=_quality(observation, competing_drawer=True),
        contract=CONTRACT,
        visual_policy=VISUAL_POLICY,
    )

    assert result.status == "ABSTAINED"
    assert result.reconciled_review is None
    assert len(result.blockers) == 2
    assert all(
        item.disposition == "ABSTAINED" for item in result.root_results
    )


def test_vlm_only_surface_cannot_authorize_state_repair():
    observation = _horizontal_observation()
    weak_quality = _quality(observation).model_copy(
        update={"strong_surface_entity_ids": []}
    )

    result = reconcile_scene_root_supports(
        review_input=_review_input(),
        review=_review(),
        observation=observation,
        quality_context=weak_quality,
        contract=CONTRACT,
        visual_policy=VISUAL_POLICY,
    )

    assert result.status == "ABSTAINED"
    assert result.reconciled_review is None
    assert all(
        any(
            candidate.target == "table"
            and candidate.status == "UNKNOWN"
            and "pixel-derived provenance" in candidate.reason
            for candidate in item.candidates
        )
        for item in result.root_results
    )


def test_relation_review_subjects_include_only_unresolved_roots():
    table_surface = NormalizedSupportSegment(
        start=NormalizedPoint(x=90, y=700),
        end=NormalizedPoint(x=360, y=700),
    )
    drawer_surface = NormalizedSupportSegment(
        start=NormalizedPoint(x=650, y=700),
        end=NormalizedPoint(x=850, y=700),
    )
    observation = VisualGroundingObservation(
        schema_version=(
            "unidomain-visual-grounding-observation-v1"
        ),
        image=IMAGE,
        gravity_axis="positive_y",
        producer="mixed-root-support-test-observer",
        entities=[
            _entity(
                "left_root",
                NormalizedBox(
                    x_min=100,
                    y_min=620,
                    x_max=150,
                    y_max=700,
                ),
            ),
            _entity(
                "right_root",
                NormalizedBox(
                    x_min=700,
                    y_min=620,
                    x_max=750,
                    y_max=700,
                ),
            ),
            _entity(
                "table",
                NormalizedBox(
                    x_min=0,
                    y_min=600,
                    x_max=500,
                    y_max=1000,
                ),
                surfaces=[table_surface],
            ),
            _entity(
                "drawer",
                NormalizedBox(
                    x_min=600,
                    y_min=600,
                    x_max=900,
                    y_max=900,
                ),
                surfaces=[drawer_surface],
            ),
        ],
    )
    quality = RelationReviewQualityContext(
        schema_version="unidomain-relation-review-quality-v1",
        observation_semantic_sha256=_semantic_sha256(observation),
        strong_bbox_entity_ids=[
            "drawer",
            "left_root",
            "right_root",
            "table",
        ],
        # The left root has an independently proved table surface.  The
        # right-side drawer surface is only a weak hypothesis and therefore
        # still needs relation review.
        strong_surface_entity_ids=["table"],
        evidence_basis={
            "drawer": "bbox:mask_bbox",
            "left_root": "bbox:mask_bbox",
            "right_root": "bbox:mask_bbox",
            "table": "surface:independent-test",
        },
    )

    result = reconcile_scene_root_supports(
        review_input=_review_input(),
        review=_review(root_target="table"),
        observation=observation,
        quality_context=quality,
        contract=CONTRACT,
        visual_policy=VISUAL_POLICY,
    )

    assert result.status == "ABSTAINED"
    assert result.relation_review_recommended is True
    assert result.relation_review_subject_ids == ["right_root"]
    roots = {
        item.subject: item.disposition
        for item in result.root_results
    }
    assert roots == {
        "left_root": "KEPT",
        "right_root": "ABSTAINED",
    }


def test_weak_kept_chains_do_not_shrink_relation_roster():
    observation = _horizontal_observation()
    weak_quality = _quality(observation).model_copy(
        update={"strong_surface_entity_ids": []}
    )
    reconciliation = reconcile_scene_root_supports(
        review_input=_review_input(),
        review=_review(),
        observation=observation,
        quality_context=weak_quality,
        contract=CONTRACT,
        visual_policy=VISUAL_POLICY,
    )
    source_ids = [
        "left_top",
        "left_root",
        "right_top",
        "right_root",
        "table",
        "drawer",
    ]
    request = VisualRegionRequest(
        schema_version="unidomain-visual-region-request-v1",
        image=observation.image,
        gravity_axis=observation.gravity_axis,
        entities=[
            VisualRegionEntitySpec(
                object_id=object_id,
                evidence_role="required",
            )
            for object_id in source_ids
        ],
    )

    targeted, excluded = _build_scene_relation_region_request(
        request=request,
        reconciliation=reconciliation,
    )

    assert excluded == []
    assert [
        entity.object_id for entity in targeted.entities
    ] == source_ids


def test_relation_reuse_requires_new_targeted_roster_coverage():
    observation = _horizontal_observation()
    base = VisualRegionRequest(
        schema_version="unidomain-visual-region-request-v1",
        image=observation.image,
        gravity_axis=observation.gravity_axis,
        entities=[
            VisualRegionEntitySpec(
                object_id=object_id,
                type_predicates=(
                    ["table"] if object_id == "table" else []
                ),
                evidence_role="required",
            )
            for object_id in ("left_root", "table")
        ],
    )
    relation_request = build_relation_graph_request(base)
    expanded = base.model_copy(
        update={
            "entities": [
                *base.entities,
                VisualRegionEntitySpec(
                    object_id="new_context",
                    evidence_role="required",
                ),
            ]
        }
    )

    assert _relation_request_covers_region_request(
        relation_request=relation_request,
        expected=base,
    )
    assert not _relation_request_covers_region_request(
        relation_request=relation_request,
        expected=expanded,
    )


def test_single_root_cannot_authorize_a_parent_replacement():
    review_input = _review_input().model_copy(
        update={
            "subjects_to_review": ["left_top", "left_root"],
        }
    )
    review = PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=[
            _decision("left_top", "direct_support", "left_root"),
            _decision("left_root", "direct_support", "drawer"),
        ],
        ordered_support_chains=[
            OrderedSupportChain(
                top_to_bottom=["left_top", "left_root"],
                root_kind="direct_support",
                root_target="drawer",
                confidence=0.95,
                visible_evidence="one tower",
            )
        ],
    )

    observation = _horizontal_observation()
    result = reconcile_scene_root_supports(
        review_input=review_input,
        review=review,
        observation=observation,
        quality_context=_quality(observation),
        contract=CONTRACT,
        visual_policy=VISUAL_POLICY,
    )

    assert result.status == "ABSTAINED"
    assert result.reconciled_review is None
    assert "2-root shared-surface consensus" in result.blockers[0]


def test_existing_pixel_supported_table_roots_are_kept():
    observation = _horizontal_observation()
    result = reconcile_scene_root_supports(
        review_input=_review_input(),
        review=_review(root_target="table"),
        observation=observation,
        quality_context=_quality(observation),
        contract=CONTRACT,
        visual_policy=VISUAL_POLICY,
    )

    assert result.status == "UNCHANGED"
    assert result.reconciled_review == _review(root_target="table")
    assert all(item.disposition == "KEPT" for item in result.root_results)


def test_inconsistent_chain_and_decision_abstain_before_geometry():
    review = _review()
    inconsistent_chain = review.ordered_support_chains[0].model_copy(
        update={"root_target": "table"}
    )
    review = review.model_copy(
        update={
            "ordered_support_chains": [
                inconsistent_chain,
                review.ordered_support_chains[1],
            ]
        }
    )

    observation = _horizontal_observation()
    result = reconcile_scene_root_supports(
        review_input=_review_input(),
        review=review,
        observation=observation,
        quality_context=_quality(observation),
        contract=CONTRACT,
        visual_policy=VISUAL_POLICY,
    )

    assert result.status == "ABSTAINED"
    assert result.reconciled_review is None
    assert result.root_results == []
    assert "disagrees with its decision" in result.blockers[0]


def test_gravity_axis_is_not_hard_coded_to_vertical_image_y():
    table_surface = NormalizedSupportSegment(
        start=NormalizedPoint(x=700, y=90),
        end=NormalizedPoint(x=700, y=360),
    )
    observation = VisualGroundingObservation(
        schema_version="unidomain-visual-grounding-observation-v1",
        image=IMAGE,
        gravity_axis="positive_x",
        producer="independent-test-observer",
        entities=[
            _entity(
                "left_root",
                NormalizedBox(
                    x_min=620,
                    y_min=100,
                    x_max=700,
                    y_max=150,
                ),
            ),
            _entity(
                "right_root",
                NormalizedBox(
                    x_min=620,
                    y_min=300,
                    x_max=700,
                    y_max=350,
                ),
            ),
            _entity(
                "table",
                NormalizedBox(
                    x_min=600,
                    y_min=0,
                    x_max=1000,
                    y_max=1000,
                ),
                surfaces=[table_surface],
            ),
            _entity(
                "drawer",
                NormalizedBox(
                    x_min=500,
                    y_min=700,
                    x_max=800,
                    y_max=900,
                ),
            ),
        ],
    )

    result = reconcile_scene_root_supports(
        review_input=_review_input(),
        review=_review(root_kind="floor_support", root_target=None),
        observation=observation,
        quality_context=_quality(observation),
        contract=CONTRACT,
        visual_policy=VISUAL_POLICY,
    )

    assert result.status == "RECONCILED"
    assert result.reconciled_review is not None
    assert set(_root_parents(result.reconciled_review).values()) == {
        ("direct_support", "table")
    }


@pytest.mark.parametrize(
    ("task_id", "attempt"),
    [
        ("Combination-38", "attempt_003"),
        ("Combination-39", "attempt_001"),
    ],
)
def test_archived_wrong_stack_roots_need_independent_relation_before_repair(
    task_id,
    attempt,
):
    artifact = (
        PROJECT
        / "results/failure15_selected_development/raw_evidence"
        / task_id
        / attempt
        / "gate"
    )
    review_input = PhysicalReviewInput.model_validate_json(
        (artifact / "reviews/physical/inference_view.json").read_text(
            encoding="utf-8"
        )
    )
    review = PhysicalStateReview.model_validate_json(
        (artifact / "reviews/physical/validated.json").read_text(
            encoding="utf-8"
        )
    )
    observation = VisualGroundingObservation.model_validate_json(
        (artifact / "visual_grounding/observation.json").read_text(
            encoding="utf-8"
        )
    )
    quality_context = RelationReviewQualityContext.model_validate_json(
        (
            artifact
            / "visual_grounding/relation_review_quality.json"
        ).read_text(encoding="utf-8")
    )
    adaptive = AdaptiveColorRegionResult.model_validate_json(
        (artifact / "visual_grounding/adaptive_color_regions.json").read_text(
            encoding="utf-8"
        )
    )

    without_relation = reconcile_scene_root_supports(
        review_input=review_input,
        review=review,
        observation=observation,
        quality_context=quality_context,
        contract=CONTRACT,
        visual_policy=VISUAL_POLICY,
        adaptive_color_regions=adaptive,
    )

    assert without_relation.status == "ABSTAINED"
    assert without_relation.relation_review_recommended is True
    assert set(without_relation.relation_review_subject_ids) == {
        "block_green",
        "block_blue",
    }
    region_request = VisualRegionRequest.model_validate_json(
        (artifact / "visual_grounding/region_request.json").read_text(
            encoding="utf-8"
        )
    )
    full_request = VisualGroundingRequest.model_validate_json(
        (artifact / "visual_grounding/full_request.json").read_text(
            encoding="utf-8"
        )
    )
    full_certificate = VisualGroundingCertificate.model_validate_json(
        (
            artifact
            / "visual_grounding/full_geometry_certificate.json"
        ).read_text(encoding="utf-8")
    )
    targeted, excluded = _build_scene_relation_region_request(
        request=region_request,
        reconciliation=without_relation,
        claim_request=full_request,
        certificate=full_certificate,
    )
    if task_id == "Combination-38":
        assert set(excluded) == {
            "block_yellow",
            "block_purple",
            "block_red",
            "block_orange",
        }
        assert {
            entity.object_id for entity in targeted.entities
        } == {
            "block_blue",
            "block_green",
            "bowl_green",
            "bowl_orange",
            "bowl_white",
            "bowl_yellow",
            "drawer_green",
            "rack1",
            "table",
        }
    else:
        assert excluded == []
        assert {
            entity.object_id for entity in targeted.entities
        } == {
            entity.object_id for entity in region_request.entities
        }

    relation = RelationGraphObservation(
        schema_version="unidomain-relation-graph-observation-v1",
        image=observation.image,
        gravity_axis=observation.gravity_axis,
        producer="independent-archived-replay",
        assignments=[
            *[
                PhysicalParentAssignment(
                    child_id=subject,
                    status="RESOLVED",
                    parent_id="table",
                    relation_kind="direct_support",
                    evidence_kind="visible_contact",
                    confidence=0.98,
                    evidence_cues=[
                        "the tower bottom visibly contacts the common table plane"
                    ],
                )
                for subject in ("block_green", "block_blue")
            ],
            PhysicalParentAssignment(
                child_id="table",
                status="UNOBSERVED",
                confidence=0.98,
                evidence_cues=[
                    "the stable table has no parent requested in view"
                ],
            ),
        ],
    )
    roster_types = {
        entry.object_id: entry.type_predicates
        for entry in review_input.entity_roster
    }
    relation_request = RelationGraphRequest(
        schema_version="unidomain-relation-graph-request-v1",
        image=observation.image,
        gravity_axis=observation.gravity_axis,
        entities=[
            RelationGraphEntitySpec(
                object_id=object_id,
                type_predicates=list(
                    roster_types.get(object_id, [])
                ),
            )
            for object_id in (
                "block_green",
                "block_blue",
                "table",
            )
        ],
    )
    result = reconcile_scene_root_supports(
        review_input=review_input,
        review=review,
        observation=observation,
        quality_context=quality_context,
        contract=CONTRACT,
        visual_policy=VISUAL_POLICY,
        adaptive_color_regions=adaptive,
        relation_request=relation_request,
        relation_observation=relation,
    )

    assert result.status == "RECONCILED"
    assert result.reconciled_review is not None
    decisions = {
        decision.subject: (decision.kind, decision.target)
        for decision in result.reconciled_review.decisions
    }
    assert decisions["block_green"] == ("direct_support", "table")
    assert decisions["block_blue"] == ("direct_support", "table")
    assert decisions["block_yellow"] == ("direct_support", "block_purple")
    assert decisions["block_red"] == ("direct_support", "block_orange")
