"""Tests for the Week-6 pixel-grounded fourth certificate."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from unidomain.online_repair.contract import load_physical_contract
from unidomain.online_repair.sexpr import parse_plan_text, parse_problem_text
from unidomain.online_repair.visual_grounding import (
    NormalizedBox,
    NormalizedPoint,
    NormalizedSupportSegment,
    VisualEntityObservation,
    VisualGroundingCertificate,
    VisualGroundingObservation,
    VisualImageReceipt,
    build_visual_grounding_request,
    certify_visual_grounding,
    load_visual_grounding_policy,
    not_applicable_visual_request,
)

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = load_physical_contract(
    ROOT / "data/online_repair/physical_semantic_contract_v1.json"
)
POLICY = load_visual_grounding_policy()
IMAGE = VisualImageReceipt(sha256="a" * 64, width=1000, height=800)
TALL_IMAGE = VisualImageReceipt(sha256="b" * 64, width=100, height=1000)


def _stack_problem():
    return parse_problem_text(
        """
        (define (problem visual-stack)
          (:domain d)
          (:objects robot table a b c)
          (:init
            (table table)
            (hand_free robot)
            (on a b)
            (on_table b table)
            (on_table c table)
            (clear a)
            (clear c))
          (:goal (and (on b a) (on_table a table)))
        )
        """
    )


def _box(x_min, y_min, x_max, y_max):
    return NormalizedBox(
        x_min=x_min,
        y_min=y_min,
        x_max=x_max,
        y_max=y_max,
    )


def _surface(x_start, y, x_end):
    return NormalizedSupportSegment(
        start=NormalizedPoint(x=x_start, y=y),
        end=NormalizedPoint(x=x_end, y=y),
    )


def _segment(x_start, y_start, x_end, y_end):
    return NormalizedSupportSegment(
        start=NormalizedPoint(x=x_start, y=y_start),
        end=NormalizedPoint(x=x_end, y=y_end),
    )


def _visible(object_id, bbox, *, surfaces=(), confidence=0.95):
    return VisualEntityObservation(
        object_id=object_id,
        status="VISIBLE",
        region_source="vlm_bbox",
        bbox=bbox,
        support_surfaces=list(surfaces),
        confidence=confidence,
        visible_cues=["requested object has one localized region"],
    )


def _partially_visible(
    object_id,
    bbox,
    *,
    surfaces=(),
    confidence=0.95,
):
    return VisualEntityObservation(
        object_id=object_id,
        status="PARTIALLY_VISIBLE",
        region_source="vlm_bbox",
        bbox=bbox,
        support_surfaces=list(surfaces),
        confidence=confidence,
        visible_cues=["identity is unique but extent is occluded"],
    )


def _request(*, image=IMAGE):
    return build_visual_grounding_request(
        problem=_stack_problem(),
        plan=parse_plan_text(
            "(unstack robot a b)\n(place_on_table robot a table)"
        ),
        contract=CONTRACT,
        image=image,
    )


def _observation(*entities, image=IMAGE, floor_surfaces=()):
    return VisualGroundingObservation(
        schema_version="unidomain-visual-grounding-observation-v1",
        image=image,
        gravity_axis="positive_y",
        producer="test-region-producer",
        entities=list(entities),
        floor_surfaces=list(floor_surfaces),
    )


def test_passthrough_is_explicit_not_applicable_and_consumes_no_image():
    request = not_applicable_visual_request()

    certificate = certify_visual_grounding(
        request=request,
        observation=None,
        policy=POLICY,
    )

    assert certificate.status == "NOT_APPLICABLE"
    assert certificate.checked_claim_count == 0
    assert request.image is None
    assert certificate.image_receipt is None
    assert certificate.claim_ids == []
    assert len(certificate.request_sha256) == 64
    assert len(certificate.policy_sha256) == 64
    json.loads(certificate.model_dump_json())


def test_request_extracts_only_action_critical_component_and_excludes_robot():
    request = _request()

    entity_ids = {entity.object_id for entity in request.entities}
    relation_ids = {
        claim.claim_id
        for claim in request.claims
        if claim.kind != "object_identity"
    }

    assert entity_ids == {"a", "b", "table"}
    assert "robot" not in entity_ids
    assert "c" not in entity_ids
    assert relation_ids == {
        "relation:on:a:b",
        "relation:on_table:b:table",
    }
    table = next(
        entity for entity in request.entities if entity.object_id == "table"
    )
    assert table.is_fixture is True


def test_complete_regions_and_contact_geometry_pass():
    request = _request()
    observation = _observation(
        _visible("a", _box(100, 100, 200, 200)),
        _visible("b", _box(100, 200, 200, 300)),
        _visible(
            "table",
            _box(0, 300, 1000, 900),
            surfaces=[_surface(0, 300, 1000)],
        ),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "PASS"
    assert all(
        result.status == "PASS" for result in certificate.claim_results
    )


@pytest.mark.parametrize("partial_id", ["a", "b", "table"])
def test_partial_extent_cannot_prove_direct_contact(partial_id):
    request = _request()
    builders = {
        "a": lambda: _partially_visible(
            "a",
            _box(100, 100, 200, 200),
        ),
        "b": lambda: _partially_visible(
            "b",
            _box(100, 200, 200, 300),
        ),
        "table": lambda: _partially_visible(
            "table",
            _box(0, 300, 1000, 900),
            surfaces=[_surface(0, 300, 1000)],
        ),
    }
    observation = _observation(
        builders["a"]()
        if partial_id == "a"
        else _visible("a", _box(100, 100, 200, 200)),
        builders["b"]()
        if partial_id == "b"
        else _visible("b", _box(100, 200, 200, 300)),
        builders["table"]()
        if partial_id == "table"
        else _visible(
            "table",
            _box(0, 300, 1000, 900),
            surfaces=[_surface(0, 300, 1000)],
        ),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "UNKNOWN"
    assert any(
        issue.code == "contact_extent_incomplete"
        for result in certificate.claim_results
        for issue in result.issues
    )


def test_reversed_support_direction_is_a_measurable_failure():
    request = _request()
    observation = _observation(
        _visible("a", _box(100, 200, 200, 300)),
        _visible("b", _box(100, 100, 200, 200)),
        _visible(
            "table",
            _box(0, 200, 1000, 900),
            surfaces=[_surface(0, 200, 1000)],
        ),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "FAIL"
    relation = next(
        result
        for result in certificate.claim_results
        if result.claim_id == "relation:on:a:b"
    )
    assert relation.status == "FAIL"
    assert {issue.code for issue in relation.issues} == {
        "support_direction_reversed"
    }


def test_missing_region_is_unknown_even_with_other_valid_geometry():
    request = _request()
    observation = _observation(
        _visible("a", _box(100, 100, 200, 200)),
        VisualEntityObservation(
            object_id="b",
            status="AMBIGUOUS",
            confidence=0.99,
            visible_cues=["two equally plausible blocks"],
        ),
        _visible(
            "table",
            _box(0, 300, 1000, 900),
            surfaces=[_surface(0, 300, 1000)],
        ),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "UNKNOWN"
    assert any(
        issue.code == "entity_identity_ambiguous"
        for result in certificate.claim_results
        for issue in result.issues
    )


def test_fixture_bbox_without_contact_surface_cannot_prove_on_table():
    request = _request()
    observation = _observation(
        _visible("a", _box(100, 100, 200, 200)),
        _visible("b", _box(100, 200, 200, 300)),
        _visible("table", _box(0, 300, 1000, 900)),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "UNKNOWN"
    table_relation = next(
        result
        for result in certificate.claim_results
        if result.claim_id == "relation:on_table:b:table"
    )
    assert {issue.code for issue in table_relation.issues} == {
        "fixture_support_surface_missing"
    }


def test_fixture_direction_uses_contact_surface_not_broad_bbox_center():
    request = _request()
    observation = _observation(
        _visible("a", _box(100, 100, 200, 200)),
        _visible("b", _box(100, 200, 200, 300)),
        _visible(
            "table",
            _box(0, 0, 1000, 300),
            surfaces=[_surface(0, 300, 1000)],
        ),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "PASS"


def test_hidden_inside_subject_is_unknown_not_a_visual_oracle():
    problem = parse_problem_text(
        """
        (define (problem hidden)
          (:domain d)
          (:objects robot drawer block)
          (:init
            (drawer drawer)
            (hand_free robot)
            (in_drawer block drawer))
          (:goal (and (in_drawer block drawer)))
        )
        """
    )
    request = build_visual_grounding_request(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        image=IMAGE,
    )
    observation = _observation(
        VisualEntityObservation(
            object_id="block",
            status="NOT_VISIBLE",
            confidence=0.99,
            visible_cues=["drawer is closed"],
        ),
        _visible("drawer", _box(100, 100, 900, 700)),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "UNKNOWN"
    assert any(
        issue.code == "entity_not_visible"
        for result in certificate.claim_results
        for issue in result.issues
    )


def test_missing_whole_observation_fails_closed_as_unknown():
    certificate = certify_visual_grounding(
        request=_request(),
        observation=None,
        policy=POLICY,
    )

    assert certificate.status == "UNKNOWN"
    assert {issue.code for issue in certificate.issues} == {
        "visual_observation_missing"
    }
    assert all(
        result.status == "UNKNOWN" for result in certificate.claim_results
    )


def test_required_certificate_cannot_be_forged_with_zero_claims():
    with pytest.raises(ValidationError):
        VisualGroundingCertificate(
            schema_version="unidomain-visual-grounding-certificate-v1",
            status="PASS",
            applicability="REQUIRED",
            policy_id=POLICY.policy_id,
            request_sha256="c" * 64,
            image_receipt=IMAGE,
            policy_sha256="d" * 64,
            claim_ids=[],
            checked_claim_count=0,
        )


def test_certificate_binds_exact_request_image_policy_and_claim_set():
    request = _request()
    observation = _observation(
        _visible("a", _box(100, 100, 200, 200)),
        _visible("b", _box(100, 200, 200, 300)),
        _visible(
            "table",
            _box(0, 300, 1000, 900),
            surfaces=[_surface(0, 300, 1000)],
        ),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.image_receipt == IMAGE
    assert certificate.claim_ids == [
        claim.claim_id for claim in request.claims
    ]
    assert len(certificate.claim_ids) == len(set(certificate.claim_ids))
    assert certificate.is_bound_to(request=request, policy=POLICY)
    changed_request = request.model_copy(
        update={"reason": request.reason + " changed"}
    )
    changed_request_certificate = certify_visual_grounding(
        request=changed_request,
        observation=observation,
        policy=POLICY,
    )
    changed_policy = POLICY.model_copy(
        update={"max_contact_gap": POLICY.max_contact_gap + 1.0}
    )
    changed_policy_certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=changed_policy,
    )
    assert (
        changed_request_certificate.request_sha256
        != certificate.request_sha256
    )
    assert not certificate.is_bound_to(
        request=changed_request,
        policy=POLICY,
    )
    assert (
        changed_policy_certificate.policy_sha256
        != certificate.policy_sha256
    )
    assert not certificate.is_bound_to(
        request=request,
        policy=changed_policy,
    )


@pytest.mark.parametrize("mutation", ["duplicate_claim", "wrong_claim", "duplicate_result"])
def test_certificate_rejects_nonexact_or_duplicate_claim_bindings(mutation):
    request = _request()
    certificate = certify_visual_grounding(
        request=request,
        observation=None,
        policy=POLICY,
    )
    payload = json.loads(certificate.model_dump_json())
    if mutation == "duplicate_claim":
        payload["claim_ids"][1] = payload["claim_ids"][0]
    elif mutation == "wrong_claim":
        payload["claim_ids"][0] = "forged:claim"
    else:
        payload["claim_results"][1]["claim_id"] = payload["claim_results"][0][
            "claim_id"
        ]

    with pytest.raises(ValidationError):
        VisualGroundingCertificate.model_validate(payload)


def test_inside_requires_substantial_subject_containment_not_only_center():
    problem = parse_problem_text(
        """
        (define (problem oversized-inside)
          (:domain d)
          (:objects robot drawer block)
          (:init
            (drawer drawer)
            (hand_free robot)
            (in_drawer block drawer))
          (:goal (and (in_drawer block drawer)))
        )
        """
    )
    request = build_visual_grounding_request(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        image=IMAGE,
    )
    observation = _observation(
        _visible("block", _box(0, 0, 1000, 1000)),
        _visible("drawer", _box(100, 100, 900, 900)),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "FAIL"
    relation = next(
        result
        for result in certificate.claim_results
        if result.claim_id == "relation:in_drawer:block:drawer"
    )
    assert relation.measurements["inside_subject_overlap"] == pytest.approx(
        0.64
    )


def test_bbox_containment_without_depth_evidence_is_unknown():
    problem = parse_problem_text(
        """
        (define (problem projected-inside)
          (:domain d)
          (:objects robot drawer block)
          (:init
            (drawer drawer)
            (hand_free robot)
            (in_drawer block drawer))
          (:goal (and (in_drawer block drawer)))
        )
        """
    )
    request = build_visual_grounding_request(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        image=IMAGE,
    )
    observation = _observation(
        _visible("block", _box(200, 200, 300, 300)),
        _visible("drawer", _box(100, 100, 900, 900)),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "UNKNOWN"
    relation = next(
        result
        for result in certificate.claim_results
        if result.claim_id == "relation:in_drawer:block:drawer"
    )
    assert {issue.code for issue in relation.issues} == {
        "containment_depth_unverified"
    }


def test_fixture_surface_outside_fixture_bbox_is_not_evidence():
    request = _request()
    observation = _observation(
        _visible("a", _box(100, 100, 200, 200)),
        _visible("b", _box(100, 200, 200, 300)),
        _visible(
            "table",
            _box(0, 300, 1000, 900),
            surfaces=[_surface(0, 250, 1000)],
        ),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "UNKNOWN"
    relation = next(
        result
        for result in certificate.claim_results
        if result.claim_id == "relation:on_table:b:table"
    )
    assert {issue.code for issue in relation.issues} == {
        "fixture_support_surface_unusable"
    }


def test_short_nearly_vertical_fixture_segment_cannot_false_pass():
    request = _request()
    observation = _observation(
        _visible("a", _box(150, 100, 151, 200)),
        _visible("b", _box(150, 200, 151, 300)),
        _visible(
            "table",
            _box(0, 300, 1000, 900),
            surfaces=[_segment(150, 300, 151, 319)],
        ),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "UNKNOWN"
    relation = next(
        result
        for result in certificate.claim_results
        if result.claim_id == "relation:on_table:b:table"
    )
    assert {issue.code for issue in relation.issues} == {
        "fixture_support_surface_unusable"
    }


def test_surface_angle_is_measured_after_restoring_image_aspect_ratio():
    request = _request(image=TALL_IMAGE)
    observation = _observation(
        _visible("a", _box(100, 100, 200, 200)),
        _visible("b", _box(100, 200, 200, 300)),
        _visible(
            "table",
            _box(0, 300, 1000, 900),
            surfaces=[_segment(100, 300, 200, 310)],
        ),
        image=TALL_IMAGE,
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "UNKNOWN"
    relation = next(
        result
        for result in certificate.claim_results
        if result.claim_id == "relation:on_table:b:table"
    )
    assert {issue.code for issue in relation.issues} == {
        "fixture_support_surface_unusable"
    }


def test_short_fixture_segment_does_not_count_as_full_support():
    request = _request()
    observation = _observation(
        _visible("a", _box(100, 100, 200, 200)),
        _visible("b", _box(100, 200, 200, 300)),
        _visible(
            "table",
            _box(0, 300, 1000, 900),
            surfaces=[_surface(150, 300, 151)],
        ),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "UNKNOWN"
    relation = next(
        result
        for result in certificate.claim_results
        if result.claim_id == "relation:on_table:b:table"
    )
    assert {issue.code for issue in relation.issues} == {
        "fixture_support_surface_unusable"
    }


def test_rack_bbox_overlap_without_contact_or_depth_evidence_is_unknown():
    problem = parse_problem_text(
        """
        (define (problem rack-depth)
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
    request = build_visual_grounding_request(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        image=IMAGE,
    )
    observation = _observation(
        _visible("bowl", _box(200, 100, 400, 350)),
        _visible("rack", _box(100, 250, 900, 700)),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "UNKNOWN"
    assert any(
        issue.code == "rack_depth_or_contact_unverified"
        for result in certificate.claim_results
        for issue in result.issues
    )


def test_declared_but_omitted_rack_is_optional_competitor_context():
    problem = parse_problem_text(
        """
        (define (problem competitor)
          (:domain d)
          (:objects robot table rack book)
          (:init
            (table table)
            (rack rack)
            (hand_free robot)
            (on_table book table))
          (:goal (and (on_table book table)))
        )
        """
    )
    request = build_visual_grounding_request(
        problem=problem,
        plan=parse_plan_text("(pick_from_table robot book table)"),
        contract=CONTRACT,
        image=IMAGE,
    )
    rack_spec = next(
        entity for entity in request.entities if entity.object_id == "rack"
    )
    assert rack_spec.required_identity is False
    assert "identity:rack" not in {
        claim.claim_id for claim in request.claims
    }
    observation = _observation(
        _visible("book", _box(100, 100, 200, 200)),
        _visible(
            "table",
            _box(0, 200, 1000, 900),
            surfaces=[_surface(0, 200, 1000)],
        ),
        _visible("rack", _box(50, 50, 250, 300)),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "UNKNOWN"
    relation = next(
        result
        for result in certificate.claim_results
        if result.claim_id == "relation:on_table:book:table"
    )
    assert {issue.code for issue in relation.issues} == {
        "competing_rack_membership_unresolved"
    }


@pytest.mark.parametrize("rack_mode", ["missing", "ambiguous"])
def test_unlocalized_optional_support_context_cannot_be_bypassed(rack_mode):
    problem = parse_problem_text(
        """
        (define (problem competitor-unlocalized)
          (:domain d)
          (:objects robot table rack book)
          (:init
            (table table)
            (rack rack)
            (hand_free robot)
            (on_table book table))
          (:goal (and (on_table book table)))
        )
        """
    )
    request = build_visual_grounding_request(
        problem=problem,
        plan=parse_plan_text("(pick_from_table robot book table)"),
        contract=CONTRACT,
        image=IMAGE,
    )
    entities = [
        _visible("book", _box(100, 100, 200, 200)),
        _visible(
            "table",
            _box(0, 200, 1000, 900),
            surfaces=[_surface(0, 200, 1000)],
        ),
    ]
    if rack_mode == "ambiguous":
        entities.append(
            VisualEntityObservation(
                object_id="rack",
                status="AMBIGUOUS",
                confidence=0.5,
                visible_cues=["possible rack-like structure"],
            )
        )

    certificate = certify_visual_grounding(
        request=request,
        observation=_observation(*entities),
        policy=POLICY,
    )

    assert certificate.status == "UNKNOWN"
    assert any(
        issue.code == "competing_support_context_unlocalized"
        for result in certificate.claim_results
        for issue in result.issues
    )


def test_on_rack_cannot_pass_when_table_is_equal_direct_parent():
    problem = parse_problem_text(
        """
        (define (problem rack-table-competition)
          (:domain d)
          (:objects robot rack table bowl)
          (:init
            (rack rack)
            (table table)
            (bowl bowl)
            (hand_free robot)
            (on_rack bowl rack))
          (:goal (and (on_rack bowl rack)))
        )
        """
    )
    request = build_visual_grounding_request(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        image=IMAGE,
    )
    observation = _observation(
        _visible("bowl", _box(100, 100, 200, 200)),
        _visible(
            "rack",
            _box(50, 150, 250, 300),
            surfaces=[_surface(50, 200, 250)],
        ),
        _visible(
            "table",
            _box(0, 200, 1000, 900),
            surfaces=[_surface(0, 200, 1000)],
        ),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "UNKNOWN"
    relation = next(
        result
        for result in certificate.claim_results
        if result.claim_id == "relation:on_rack:bowl:rack"
    )
    assert {issue.code for issue in relation.issues} == {
        "nonexclusive_physical_parent"
    }


def test_rack_boundary_contact_can_prove_membership_without_area_overlap():
    problem = parse_problem_text(
        """
        (define (problem rack-boundary)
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
    request = build_visual_grounding_request(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        image=IMAGE,
    )
    observation = _observation(
        _visible("bowl", _box(100, 100, 200, 200)),
        _visible(
            "rack",
            _box(50, 200, 250, 400),
            surfaces=[_surface(50, 200, 250)],
        ),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    relation = next(
        result
        for result in certificate.claim_results
        if result.claim_id == "relation:on_rack:bowl:rack"
    )
    assert relation.status == "PASS"


@pytest.mark.parametrize("partial_id", ["bowl", "rack"])
def test_partial_extent_cannot_prove_rack_membership(partial_id):
    problem = parse_problem_text(
        """
        (define (problem rack-partial)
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
    request = build_visual_grounding_request(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        image=IMAGE,
    )
    bowl = (
        _partially_visible("bowl", _box(100, 100, 200, 200))
        if partial_id == "bowl"
        else _visible("bowl", _box(100, 100, 200, 200))
    )
    rack = (
        _partially_visible(
            "rack",
            _box(50, 200, 250, 400),
            surfaces=[_surface(50, 200, 250)],
        )
        if partial_id == "rack"
        else _visible(
            "rack",
            _box(50, 200, 250, 400),
            surfaces=[_surface(50, 200, 250)],
        )
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=_observation(bowl, rack),
        policy=POLICY,
    )

    relation = next(
        result
        for result in certificate.claim_results
        if result.claim_id == "relation:on_rack:bowl:rack"
    )
    assert relation.status == "UNKNOWN"
    assert {issue.code for issue in relation.issues} == {
        "contact_extent_incomplete"
    }


def test_unlocalized_subject_only_fixture_does_not_block_other_component():
    problem = parse_problem_text(
        """
        (define (problem unrelated-fixture)
          (:domain d)
          (:objects robot table rack book bowl)
          (:init
            (table table)
            (rack rack)
            (bowl bowl)
            (hand_free robot)
            (on_table book table)
            (on_rack bowl rack))
          (:goal (and (on_table book table)))
        )
        """
    )
    request = build_visual_grounding_request(
        problem=problem,
        plan=parse_plan_text("(pick_from_table robot book table)"),
        contract=CONTRACT,
        image=IMAGE,
    )
    observation = _observation(
        _visible("book", _box(100, 100, 200, 200)),
        _visible(
            "table",
            _box(0, 200, 1000, 900),
            surfaces=[_surface(0, 200, 1000)],
        ),
        _visible("rack", _box(600, 300, 900, 700)),
        VisualEntityObservation(
            object_id="bowl",
            status="AMBIGUOUS",
            confidence=0.0,
            visible_cues=["not uniquely localized"],
        ),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "PASS"


def test_unlocalized_containment_only_root_is_not_a_support_competitor():
    problem = parse_problem_text(
        """
        (define (problem containment-root)
          (:domain d)
          (:objects robot table drawer book)
          (:init
            (table table)
            (drawer drawer)
            (hand_free robot)
            (on_table book table))
          (:goal (and (on_table book table)))
        )
        """
    )
    request = build_visual_grounding_request(
        problem=problem,
        plan=parse_plan_text("(pick_from_table robot book table)"),
        contract=CONTRACT,
        image=IMAGE,
    )
    drawer = next(
        entity
        for entity in request.entities
        if entity.object_id == "drawer"
    )
    assert drawer.is_stable_root is True
    assert drawer.can_directly_support is False
    observation = _observation(
        _visible("book", _box(100, 100, 200, 200)),
        _visible(
            "table",
            _box(0, 200, 1000, 900),
            surfaces=[_surface(0, 200, 1000)],
        ),
        VisualEntityObservation(
            object_id="drawer",
            status="AMBIGUOUS",
            confidence=0.0,
            visible_cues=["drawer extent is not uniquely localized"],
        ),
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "PASS"


def _floor_request():
    problem = parse_problem_text(
        """
        (define (problem floor-support)
          (:domain d)
          (:objects robot crate)
          (:init
            (hand_free robot)
            (on_floor crate))
          (:goal (and (on_floor crate)))
        )
        """
    )
    return build_visual_grounding_request(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        image=IMAGE,
    )


def test_floor_support_uses_signed_gravity_direction():
    request = _floor_request()
    observation = _observation(
        _visible("crate", _box(100, 100, 200, 200)),
        floor_surfaces=[_surface(0, 190, 1000)],
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "FAIL"
    relation = next(
        result
        for result in certificate.claim_results
        if result.claim_id == "relation:on_floor:crate:__physical_floor__"
    )
    assert relation.measurements["signed_contact_gap"] == pytest.approx(-10.0)
    assert {issue.code for issue in relation.issues} == {
        "floor_support_direction_reversed"
    }


def test_floor_support_with_safe_below_contact_segment_passes():
    request = _floor_request()
    observation = _observation(
        _visible("crate", _box(100, 100, 200, 200)),
        floor_surfaces=[_surface(0, 200, 1000)],
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "PASS"
    relation = next(
        result
        for result in certificate.claim_results
        if result.claim_id == "relation:on_floor:crate:__physical_floor__"
    )
    assert relation.measurements["signed_contact_gap"] == pytest.approx(0.0)


def test_floor_rejects_short_vertical_segment_as_unusable():
    request = _floor_request()
    observation = _observation(
        _visible("crate", _box(150, 100, 151, 200)),
        floor_surfaces=[_segment(150, 190, 151, 209)],
    )

    certificate = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )

    assert certificate.status == "UNKNOWN"
    relation = next(
        result
        for result in certificate.claim_results
        if result.claim_id == "relation:on_floor:crate:__physical_floor__"
    )
    assert {issue.code for issue in relation.issues} == {
        "floor_surface_unusable"
    }
