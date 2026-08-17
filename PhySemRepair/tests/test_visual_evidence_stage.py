"""Tests for PhySemRepair's edge-blind visual evidence collection."""

import json
import re
from pathlib import Path

import pytest
from physemrepair.color_regions import BASIC_COLOR_RGB
from physemrepair.evidence_provenance import semantic_sha256
from physemrepair.pddl_parsing import parse_plan_text, parse_problem_text
from physemrepair.physical_contract import load_physical_contract
from physemrepair.relation_fusion import RelationReviewQualityContext
from physemrepair.visual_evidence_stage import (
    VisualGroundingObservationDraft,
    VisualRegionEntitySpec,
    VisualRegionRequest,
    fuse_visual_recertification_relation,
    normalize_visual_image,
    recertify_visual_grounding_observation,
    run_visual_grounding_stage,
    validate_visual_observation_context,
)
from physemrepair.visual_grounding_verifier import (
    NormalizedBox,
    VisualEntityObservation,
    VisualGroundingObservation,
    VisualImageReceipt,
    image_receipt,
    load_visual_grounding_policy,
)
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent / "fixtures"
CONTRACT = load_physical_contract(ROOT / "data/physemrepair/physical_semantics.json")
POLICY = load_visual_grounding_policy()


def _problem():
    return parse_problem_text(
        """
        (define (problem stage)
          (:domain d)
          (:objects robot table a b)
          (:init
            (table table)
            (hand_free robot)
            (on a b)
            (on_table b table))
          (:goal (and (on b a) (on_table a table)))
        )
        """
    )


def _floor_root_problem():
    return parse_problem_text(
        """
        (define (problem stale-root)
          (:domain d)
          (:objects robot table a b)
          (:init
            (table table)
            (hand_free robot)
            (on a b)
            (on_floor b))
          (:goal (and (on b a) (on_table a table)))
        )
        """
    )


def _hidden_instruction_problem():
    return parse_problem_text(
        """
        (define (problem hidden-instruction)
          (:domain d)
          (:objects robot drawer_yellow tissue1)
          (:init
            (drawer drawer_yellow)
            (tissue tissue1)
            (hand_free robot)
            (in_drawer tissue1 drawer_yellow))
          (:goal (and (in_drawer tissue1 drawer_yellow)))
        )
        """
    )


def _image(path):
    Image.new("RGB", (32, 24), (240, 240, 240)).save(path)
    return path


def _block_problem():
    return parse_problem_text(
        """
        (define (problem adaptive-stage)
          (:domain d)
          (:objects
            robot table1
            block_yellow block_purple block_green
            block_red block_orange block_blue)
          (:init
            (table table1)
            (hand_free robot)
            (on block_yellow block_purple)
            (on block_purple block_green)
            (on_table block_green table1)
            (on block_red block_orange)
            (on block_orange block_blue)
            (on_table block_blue table1)
            (clear block_yellow)
            (clear block_red))
          (:goal
            (and
              (on block_yellow block_purple)
              (on block_purple block_green)
              (on_table block_green table1)
              (on block_red block_orange)
              (on block_orange block_blue)
              (on_table block_blue table1)))
        )
        """
    )


def _block_image(path, *, duplicate_right_tower=False):
    image = Image.new("RGB", (320, 240), (238, 238, 232))
    draw = ImageDraw.Draw(image)
    rows = {
        "yellow": (120, 145),
        "purple": (145, 170),
        "green": (170, 195),
        "red": (120, 145),
        "orange": (145, 170),
        "blue": (170, 195),
    }
    for color in ("yellow", "purple", "green"):
        top, bottom = rows[color]
        draw.rectangle((120, top, 150, bottom), fill=BASIC_COLOR_RGB[color])
    for color in ("red", "orange", "blue"):
        top, bottom = rows[color]
        draw.rectangle((180, top, 210, bottom), fill=BASIC_COLOR_RGB[color])
    if duplicate_right_tower:
        for color in ("red", "orange", "blue"):
            top, bottom = rows[color]
            draw.rectangle(
                (250, top, 280, bottom),
                fill=BASIC_COLOR_RGB[color],
            )
    image.save(path)
    return path


def _rack_problem():
    return parse_problem_text(
        """
        (define (problem adaptive-rack-stage)
          (:domain d)
          (:objects robot rack1 bowl1)
          (:init
            (rack rack1)
            (bowl bowl1)
            (hand_free robot)
            (on_rack bowl1 rack1))
          (:goal (and (on_rack bowl1 rack1)))
        )
        """
    )


class _RegionAgent:
    model = "fake-region-model"
    _kwargs = {"temperature": 0.0}

    def __init__(self, *, invalid=False, duplicate_regions=False):
        self.invalid = invalid
        self.duplicate_regions = duplicate_regions
        self.calls = 0
        self.prompts = []
        self.image_paths = []

    def call(self, prompt, image_path_list=None, n=1):
        assert image_path_list and len(image_path_list) == 1
        assert n == 1
        self.calls += 1
        self.prompts.append(prompt)
        self.image_paths.append(Path(image_path_list[0]))
        if self.invalid:
            return "{}"
        sha = re.search(r'"sha256": "([0-9a-f]{64})"', prompt).group(1)
        width = int(re.search(r'"width": (\d+)', prompt).group(1))
        height = int(re.search(r'"height": (\d+)', prompt).group(1))
        return json.dumps(
            {
                "schema_version": ("unidomain-visual-grounding-observation-draft-v1"),
                "image": {
                    "sha256": sha,
                    "width": width,
                    "height": height,
                },
                "gravity_axis": "positive_y",
                "entities": [
                    {
                        "object_id": "a",
                        "status": "VISIBLE",
                        "region_source": "vlm_bbox",
                        "bbox": {
                            "x_min": 100,
                            "y_min": 100,
                            "x_max": 200,
                            "y_max": 200,
                        },
                        "support_surfaces": [],
                        "confidence": 0.95,
                        "visible_cues": ["unique object"],
                    },
                    {
                        "object_id": "b",
                        "status": "VISIBLE",
                        "region_source": "vlm_bbox",
                        "bbox": {
                            "x_min": 100,
                            "y_min": (100 if self.duplicate_regions else 200),
                            "x_max": 200,
                            "y_max": (200 if self.duplicate_regions else 300),
                        },
                        "support_surfaces": [],
                        "confidence": 0.95,
                        "visible_cues": ["unique object"],
                    },
                    {
                        "object_id": "table",
                        "status": "VISIBLE",
                        "region_source": "vlm_bbox",
                        "bbox": {
                            "x_min": 0,
                            "y_min": 300,
                            "x_max": 1000,
                            "y_max": 900,
                        },
                        "support_surfaces": [
                            {
                                "start": {"x": 0, "y": 300},
                                "end": {"x": 1000, "y": 300},
                            }
                        ],
                        "confidence": 0.95,
                        "visible_cues": ["visible work surface"],
                    },
                ],
                "floor_surfaces": [],
            }
        )


class _HiddenInstructionAgent:
    """Observe the drawer while leaving its instruction-bound content hidden."""

    model = "hidden-instruction-region-model"
    _kwargs = {"temperature": 0.0}

    def __init__(self):
        self.calls = 0

    def call(self, prompt, image_path_list=None, n=1):
        assert image_path_list and len(image_path_list) == 1
        assert n == 1
        self.calls += 1
        sha = re.search(r'"sha256": "([0-9a-f]{64})"', prompt).group(1)
        width = int(re.search(r'"width": (\d+)', prompt).group(1))
        height = int(re.search(r'"height": (\d+)', prompt).group(1))
        return json.dumps(
            {
                "schema_version": (
                    "unidomain-visual-grounding-observation-draft-v1"
                ),
                "image": {
                    "sha256": sha,
                    "width": width,
                    "height": height,
                },
                "gravity_axis": "positive_y",
                "entities": [
                    {
                        "object_id": "drawer_yellow",
                        "status": "VISIBLE",
                        "region_source": "vlm_bbox",
                        "bbox": {
                            "x_min": 100,
                            "y_min": 100,
                            "x_max": 500,
                            "y_max": 500,
                        },
                        "support_surfaces": [],
                        "confidence": 0.95,
                        "visible_cues": ["unique yellow drawer"],
                    },
                    {
                        "object_id": "tissue1",
                        "status": "NOT_VISIBLE",
                        "region_source": None,
                        "bbox": None,
                        "support_surfaces": [],
                        "confidence": 0.95,
                        "visible_cues": ["occluded by closed drawer"],
                    },
                ],
                "floor_surfaces": [],
            }
        )


class _GuessingBlockAgent:
    """Return deliberately bad block boxes but a usable table observation."""

    model = "guessing-block-region-model"
    _kwargs = {"temperature": 0.0}

    def __init__(self):
        self.calls = 0

    def call(self, prompt, image_path_list=None, n=1):
        assert image_path_list and len(image_path_list) == 1
        assert n == 1
        self.calls += 1
        if "unidomain-relation-graph-observation-draft-v1" in prompt:
            marker = "FROZEN EDGE-FREE ENTITY REQUEST:\n"
            payload = prompt.split(marker, 1)[1].split(
                "\n\nOUTPUT JSON SCHEMA:",
                1,
            )[0]
            request = json.loads(payload)
            parents = {
                "block_yellow": "block_purple",
                "block_purple": "block_green",
                "block_green": "table1",
                "block_red": "block_orange",
                "block_orange": "block_blue",
                "block_blue": "table1",
            }
            assignments = []
            for entity in request["entities"]:
                object_id = entity["object_id"]
                parent = parents.get(object_id)
                assignments.append(
                    {
                        "child_id": object_id,
                        "status": (
                            "RESOLVED"
                            if parent is not None
                            else "UNOBSERVED"
                        ),
                        "parent_id": parent,
                        "relation_kind": (
                            "direct_support"
                            if parent is not None
                            else None
                        ),
                        "evidence_kind": (
                            "visible_contact"
                            if parent is not None
                            else None
                        ),
                        "confidence": 0.97,
                        "evidence_cues": (
                            ["visible gravity-bearing contact"]
                            if parent is not None
                            else []
                        ),
                        "competing_parent_ids": [],
                    }
                )
            return json.dumps(
                {
                    "schema_version": (
                        "unidomain-relation-graph-observation-draft-v1"
                    ),
                    "image": request["image"],
                    "gravity_axis": request["gravity_axis"],
                    "assignments": assignments,
                }
            )
        marker = "FROZEN ENTITY-ONLY REQUEST:\n"
        payload = prompt.split(marker, 1)[1].split(
            "\n\nOUTPUT JSON SCHEMA:",
            1,
        )[0]
        request = json.loads(payload)
        entities = []
        for entity in request["entities"]:
            is_table = "table" in entity["type_predicates"]
            entities.append(
                {
                    "object_id": entity["object_id"],
                    "status": "VISIBLE",
                    "region_source": "vlm_bbox",
                    "bbox": (
                        {
                            "x_min": 0,
                            "y_min": 800,
                            "x_max": 1000,
                            "y_max": 1000,
                        }
                        if is_table
                        else {
                            "x_min": 10,
                            "y_min": 10,
                            "x_max": 30,
                            "y_max": 30,
                        }
                    ),
                    "support_surfaces": [],
                    "confidence": 0.95,
                    "visible_cues": ["model guessed one region"],
                }
            )
        return json.dumps(
            {
                "schema_version": ("unidomain-visual-grounding-observation-draft-v1"),
                "image": request["image"],
                "gravity_axis": request["gravity_axis"],
                "entities": entities,
                "floor_surfaces": [],
            }
        )


class _RackRegionAndRelationAgent:
    model = "fake-independent-visual-model"
    _kwargs = {"temperature": 0.0}

    def __init__(self, *, bowl_outside_rack=False):
        self.bowl_outside_rack = bowl_outside_rack
        self.calls = 0

    def call(self, prompt, image_path_list=None, n=1):
        assert image_path_list and len(image_path_list) == 1
        assert n == 1
        self.calls += 1
        sha = re.search(r'"sha256": "([0-9a-f]{64})"', prompt).group(1)
        width = int(re.search(r'"width": (\d+)', prompt).group(1))
        height = int(re.search(r'"height": (\d+)', prompt).group(1))
        image = {"sha256": sha, "width": width, "height": height}
        if "unidomain-relation-graph-observation-draft-v1" in prompt:
            return json.dumps(
                {
                    "schema_version": ("unidomain-relation-graph-observation-draft-v1"),
                    "image": image,
                    "gravity_axis": "positive_y",
                    "assignments": [
                        {
                            "child_id": "bowl1",
                            "status": "RESOLVED",
                            "parent_id": "rack1",
                            "relation_kind": "rack_membership",
                            "evidence_kind": "rack_slot",
                            "confidence": 0.97,
                            "evidence_cues": ["front rail visibly brackets the bowl slot"],
                            "competing_parent_ids": [],
                        },
                        {
                            "child_id": "rack1",
                            "status": "UNOBSERVED",
                            "parent_id": None,
                            "relation_kind": None,
                            "evidence_kind": None,
                            "confidence": 0.9,
                            "evidence_cues": ["rack has no requested physical parent"],
                            "competing_parent_ids": [],
                        },
                    ],
                }
            )
        bowl_box = (
            {
                "x_min": 0,
                "y_min": 100,
                "x_max": 50,
                "y_max": 200,
            }
            if self.bowl_outside_rack
            else {
                "x_min": 200,
                "y_min": 100,
                "x_max": 400,
                "y_max": 350,
            }
        )
        return json.dumps(
            {
                "schema_version": ("unidomain-visual-grounding-observation-draft-v1"),
                "image": image,
                "gravity_axis": "positive_y",
                "entities": [
                    {
                        "object_id": "bowl1",
                        "status": "VISIBLE",
                        "region_source": "vlm_bbox",
                        "bbox": bowl_box,
                        "support_surfaces": [],
                        "confidence": 0.95,
                        "visible_cues": ["one uniquely visible bowl"],
                    },
                    {
                        "object_id": "rack1",
                        "status": "VISIBLE",
                        "region_source": "vlm_bbox",
                        "bbox": {
                            "x_min": 100,
                            "y_min": 250,
                            "x_max": 900,
                            "y_max": 700,
                        },
                        "support_surfaces": [],
                        "confidence": 0.95,
                        "visible_cues": ["one uniquely visible rack"],
                    },
                ],
                "floor_surfaces": [],
            }
        )


def test_normalization_is_deterministic_and_metadata_free(tmp_path):
    source = _image(tmp_path / "source.jpg")

    first = normalize_visual_image(
        source_path=source,
        output_path=tmp_path / "first.png",
    )
    second = normalize_visual_image(
        source_path=source,
        output_path=tmp_path / "second.png",
    )

    assert first == second
    assert (tmp_path / "first.png").read_bytes() == (tmp_path / "second.png").read_bytes()
    with Image.open(tmp_path / "first.png") as image:
        assert image.mode == "RGB"
        assert not image.getexif()


def test_region_model_never_sees_candidate_support_edges(tmp_path):
    agent = _RegionAgent()

    result = run_visual_grounding_stage(
        problem=_problem(),
        plan=parse_plan_text("(unstack robot a b)"),
        contract=CONTRACT,
        policy=POLICY,
        source_image_path=_image(tmp_path / "scene.png"),
        agent=agent,
        output_directory=tmp_path / "visual",
    )

    assert result.certificate.status == "PASS"
    assert result.observation is not None
    assert result.observation.producer == agent.model
    assert result.vlm_observation == result.observation
    assert result.adaptive_color_regions is not None
    assert result.adaptive_color_regions.status == "ABSTAINED"
    assert result.adaptive_color_regions.entities == []
    assert result.adaptive_fixture_surfaces is not None
    assert result.adaptive_fixture_surfaces.status == "ABSTAINED"
    assert result.actual_vlm_calls == 1
    assert agent.calls == 1
    assert "relation:on:a:b" not in agent.prompts[0]
    assert "candidate_initial" not in agent.prompts[0]
    region_request = json.loads((tmp_path / "visual/region_request.json").read_text(encoding="utf-8"))
    assert "claims" not in region_request
    assert {entity["object_id"] for entity in region_request["entities"]} == {"a", "b", "table"}
    raw = json.loads((tmp_path / "visual/vlm_observation.json").read_text(encoding="utf-8"))
    final = json.loads((tmp_path / "visual/observation.json").read_text(encoding="utf-8"))
    adaptive = json.loads((tmp_path / "visual/adaptive_color_regions.json").read_text(encoding="utf-8"))
    assert raw == final
    assert adaptive["status"] == "ABSTAINED"


def test_recertification_binds_revised_claims_without_another_vlm_call(
    tmp_path,
):
    agent = _RegionAgent()
    first = run_visual_grounding_stage(
        problem=_floor_root_problem(),
        plan=parse_plan_text("(unstack robot a b)"),
        contract=CONTRACT,
        policy=POLICY,
        source_image_path=_image(tmp_path / "scene.png"),
        agent=agent,
        output_directory=tmp_path / "visual",
    )

    assert first.observation is not None
    calls_before = agent.calls
    superset_observation = first.observation.model_copy(
        update={
            "entities": [
                *first.observation.entities,
                VisualEntityObservation(
                    object_id="unused_context",
                    status="VISIBLE",
                    region_source="detector_bbox",
                    bbox=NormalizedBox(
                        x_min=800,
                        y_min=50,
                        x_max=900,
                        y_max=150,
                    ),
                    confidence=0.99,
                ),
            ]
        }
    )
    revised = recertify_visual_grounding_observation(
        problem=_problem(),
        plan=parse_plan_text("(unstack robot a b)"),
        contract=CONTRACT,
        policy=POLICY,
        observation=superset_observation,
    )

    assert agent.calls == calls_before
    assert revised.evidence_certificate.status == "PASS"
    assert "relation:on_table:b:table" in {
        claim.claim_id for claim in revised.full_request.claims
    }
    assert revised.full_request != first.full_request


def test_recertification_rejects_stale_quality_context(tmp_path):
    first = run_visual_grounding_stage(
        problem=_problem(),
        plan=parse_plan_text("(unstack robot a b)"),
        contract=CONTRACT,
        policy=POLICY,
        source_image_path=_image(tmp_path / "scene.png"),
        agent=_RegionAgent(),
        output_directory=tmp_path / "visual",
    )
    assert first.observation is not None
    assert first.relation_review_quality is not None
    stale_quality = first.relation_review_quality.model_copy(
        update={"observation_semantic_sha256": "0" * 64}
    )

    with pytest.raises(
        ValueError,
        match="quality context targets another observation",
    ):
        recertify_visual_grounding_observation(
            problem=_problem(),
            plan=parse_plan_text("(unstack robot a b)"),
            contract=CONTRACT,
            policy=POLICY,
            observation=first.observation,
            quality_context=stale_quality,
        )


def test_relation_fusion_rejects_a_different_recertification_observation(
    tmp_path,
):
    first = run_visual_grounding_stage(
        problem=_problem(),
        plan=parse_plan_text("(unstack robot a b)"),
        contract=CONTRACT,
        policy=POLICY,
        source_image_path=_image(tmp_path / "scene.png"),
        agent=_RegionAgent(),
        output_directory=tmp_path / "visual",
        run_relation_review=False,
    )
    assert first.observation is not None
    assert first.relation_review_quality is not None
    recertification = recertify_visual_grounding_observation(
        problem=_problem(),
        plan=parse_plan_text("(unstack robot a b)"),
        contract=CONTRACT,
        policy=POLICY,
        observation=first.observation,
        quality_context=first.relation_review_quality,
    )
    different_observation = first.observation.model_copy(
        update={"producer": "different-observer"}
    )
    different_quality = RelationReviewQualityContext(
        schema_version="unidomain-relation-review-quality-v1",
        observation_semantic_sha256=semantic_sha256(
            different_observation
        ),
        strong_bbox_entity_ids=[],
        strong_surface_entity_ids=[],
        evidence_basis={},
    )

    with pytest.raises(
        ValueError,
        match="observation differs from recertification source",
    ):
        fuse_visual_recertification_relation(
            recertification=recertification,
            observation=different_observation,
            quality_context=different_quality,
            relation_observation=object(),
            policy=POLICY,
        )


def test_instruction_projection_cannot_replace_full_visual_release_certificate():
    receipt = VisualImageReceipt(
        sha256="f" * 64,
        width=1000,
        height=800,
    )
    observation = VisualGroundingObservation(
        schema_version=(
            "unidomain-visual-grounding-observation-v1"
        ),
        image=receipt,
        gravity_axis="positive_y",
        producer="hidden-object-test-observer",
        entities=[
            VisualEntityObservation(
                object_id="drawer_yellow",
                status="VISIBLE",
                region_source="vlm_bbox",
                bbox=NormalizedBox(
                    x_min=100,
                    y_min=100,
                    x_max=500,
                    y_max=500,
                ),
                confidence=0.95,
            ),
            VisualEntityObservation(
                object_id="tissue1",
                status="NOT_VISIBLE",
                confidence=0.95,
            ),
        ],
    )

    result = recertify_visual_grounding_observation(
        problem=_hidden_instruction_problem(),
        plan=[],
        contract=CONTRACT,
        policy=POLICY,
        observation=observation,
        instruction=(
            "There is a tissue in the yellow drawer."
        ),
    )

    assert result.full_geometry_certificate.status == "UNKNOWN"
    assert result.projected_certificate.status == "PASS"
    assert result.evidence_certificate.status == "PASS"
    assert result.certificate.status == "UNKNOWN"
    assert (
        result.relation_review_eligibility
        .should_run_relation_review
        is False
    )


def test_accounting_status_tracks_strict_full_visual_certificate(tmp_path):
    scene = tmp_path / "scene.png"
    image = Image.new("RGB", (64, 48), (238, 238, 232))
    ImageDraw.Draw(image).rectangle(
        (6, 5, 32, 30),
        fill=BASIC_COLOR_RGB["yellow"],
    )
    image.save(scene)
    result = run_visual_grounding_stage(
        problem=_hidden_instruction_problem(),
        plan=[],
        contract=CONTRACT,
        policy=POLICY,
        source_image_path=scene,
        agent=_HiddenInstructionAgent(),
        output_directory=tmp_path / "visual",
        instruction=(
            "There is a tissue in the yellow drawer."
        ),
    )
    accounting = json.loads(
        (tmp_path / "visual/call_accounting.json").read_text(
            encoding="utf-8"
        )
    )

    assert result.certificate.status == "UNKNOWN"
    assert result.projected_certificate.status == "PASS"
    assert result.evidence_certificate.status == "PASS"
    assert accounting["certificate_status"] == "UNKNOWN"
    assert accounting["visual_certificate_status"] == "UNKNOWN"
    assert accounting["projected_visual_certificate_status"] == "PASS"
    assert accounting["evidence_certificate_status"] == "PASS"


def test_schema_exhaustion_becomes_auditable_unknown(tmp_path):
    agent = _RegionAgent(invalid=True)

    result = run_visual_grounding_stage(
        problem=_problem(),
        plan=parse_plan_text("(unstack robot a b)"),
        contract=CONTRACT,
        policy=POLICY,
        source_image_path=_image(tmp_path / "scene.png"),
        agent=agent,
        output_directory=tmp_path / "visual",
        max_attempts=2,
    )

    assert result.observation is None
    assert result.vlm_observation is None
    assert result.adaptive_color_regions is None
    assert result.adaptive_fixture_surfaces is None
    assert result.certificate.status == "UNKNOWN"
    assert result.actual_vlm_calls == 2
    accounting = json.loads((tmp_path / "visual/call_accounting.json").read_text(encoding="utf-8"))
    assert accounting["actual_vlm_calls"] == 2
    assert accounting["semantic_review_vlm_calls_included"] is False


def test_same_type_duplicate_regions_are_rejected(tmp_path):
    image = _image(tmp_path / "scene.png")
    receipt = image_receipt(image)
    request = VisualRegionRequest(
        schema_version="unidomain-visual-region-request-v1",
        image=receipt,
        gravity_axis="positive_y",
        entities=[
            VisualRegionEntitySpec(
                object_id=object_id,
                type_predicates=["book"],
                evidence_role="required",
            )
            for object_id in ("book_first", "book_second")
        ],
    )
    box = NormalizedBox(
        x_min=100,
        y_min=100,
        x_max=300,
        y_max=300,
    )
    observation = VisualGroundingObservationDraft(
        schema_version="unidomain-visual-grounding-observation-draft-v1",
        image=receipt,
        gravity_axis="positive_y",
        entities=[
            VisualEntityObservation(
                object_id=object_id,
                status="VISIBLE",
                region_source="vlm_bbox",
                bbox=box,
                confidence=0.95,
            )
            for object_id in ("book_first", "book_second")
        ],
    )
    errors = validate_visual_observation_context(
        request=request,
        observation=observation,
    )

    assert any("near-identical region" in error for error in errors)


def test_pixel_owned_duplicate_regions_are_deferred_to_fail_closed_merge(
    tmp_path,
):
    image = _image(tmp_path / "scene.png")
    receipt = image_receipt(image)
    object_ids = ("bowl_white", "bowl_yellow")
    request = VisualRegionRequest(
        schema_version="unidomain-visual-region-request-v1",
        image=receipt,
        gravity_axis="positive_y",
        entities=[
            VisualRegionEntitySpec(
                object_id=object_id,
                type_predicates=["bowl"],
                evidence_role="required",
            )
            for object_id in object_ids
        ],
    )
    box = NormalizedBox(
        x_min=100,
        y_min=100,
        x_max=300,
        y_max=300,
    )
    observation = VisualGroundingObservationDraft(
        schema_version="unidomain-visual-grounding-observation-draft-v1",
        image=receipt,
        gravity_axis="positive_y",
        entities=[
            VisualEntityObservation(
                object_id=object_id,
                status="VISIBLE",
                region_source="vlm_bbox",
                bbox=box,
                confidence=0.95,
            )
            for object_id in object_ids
        ],
    )

    assert (
        validate_visual_observation_context(
            request=request,
            observation=observation,
        )
        == []
    )


def test_coordinate_grid_is_only_the_vlm_inference_copy(tmp_path):
    agent = _RegionAgent()
    source = _image(tmp_path / "scene.png")
    result = run_visual_grounding_stage(
        problem=_problem(),
        plan=parse_plan_text("(unstack robot a b)"),
        contract=CONTRACT,
        policy=POLICY,
        source_image_path=source,
        agent=agent,
        output_directory=tmp_path / "visual",
        coordinate_grid=True,
    )

    assert result.certificate.status == "PASS"
    assert result.inference_image_path.name == "coordinate_grid.png"
    assert result.normalized_image_path.name == "normalized_image.png"
    assert result.inference_image_path != result.normalized_image_path
    assert agent.image_paths == [result.inference_image_path]
    assert "Cyan vertical lines" in agent.prompts[0]
    request = json.loads((tmp_path / "visual/request.json").read_text(encoding="utf-8"))
    assert request["image"]["sha256"] != (__import__("hashlib").sha256(result.inference_image_path.read_bytes()).hexdigest())
    accounting = json.loads((tmp_path / "visual/call_accounting.json").read_text(encoding="utf-8"))
    assert accounting["coordinate_grid_used"] is True
    derivation = accounting["image_derivation"]
    assert derivation["source_image_sha256"] == (__import__("hashlib").sha256(source.read_bytes()).hexdigest())
    assert derivation["normalized_image"] == request["image"]
    assert derivation["inference_image"]["sha256"] == (
        __import__("hashlib").sha256(result.inference_image_path.read_bytes()).hexdigest()
    )
    assert derivation["coordinate_grid_source_normalized_sha256"] == request["image"]["sha256"]
    assert set(accounting["region_stage_artifacts"]) == {
        "inference_view",
        "prompt",
        "schema",
        "stage_manifest",
    }


def test_adaptive_pixels_override_boxes_but_workspace_needs_relation_binding(
    tmp_path,
):
    agent = _GuessingBlockAgent()
    result = run_visual_grounding_stage(
        problem=_block_problem(),
        plan=parse_plan_text("(unstack robot block_yellow block_purple)\n(unstack robot block_red block_orange)"),
        contract=CONTRACT,
        policy=POLICY,
        source_image_path=_block_image(tmp_path / "blocks.png"),
        agent=agent,
        output_directory=tmp_path / "visual",
    )

    assert result.vlm_observation is not None
    assert result.adaptive_color_regions is not None
    assert result.adaptive_color_regions.status == "RESOLVED"
    assert result.adaptive_fixture_surfaces is not None
    assert result.adaptive_fixture_surfaces.status == "ABSTAINED"
    assert result.observation is not None
    raw_red = next(entity for entity in result.vlm_observation.entities if entity.object_id == "block_red")
    final_red = next(entity for entity in result.observation.entities if entity.object_id == "block_red")
    assert raw_red.region_source == "vlm_bbox"
    assert final_red.region_source == "mask_bbox"
    assert raw_red.bbox != final_red.bbox
    table = next(entity for entity in result.observation.entities if entity.object_id == "table1")
    assert table.support_surfaces == []
    assert result.relation_graph_result is not None
    assert result.relation_fusion is not None
    assert result.certificate.status == "PASS"
    assert result.actual_vlm_calls == 2

    raw = json.loads((tmp_path / "visual/vlm_observation.json").read_text(encoding="utf-8"))
    final = json.loads((tmp_path / "visual/observation.json").read_text(encoding="utf-8"))
    adaptive = json.loads((tmp_path / "visual/adaptive_color_regions.json").read_text(encoding="utf-8"))
    assert next(entity for entity in raw["entities"] if entity["object_id"] == "block_red")["region_source"] == "vlm_bbox"
    assert next(entity for entity in final["entities"] if entity["object_id"] == "block_red")["region_source"] == "mask_bbox"
    assert adaptive["status"] == "RESOLVED"


def test_adaptive_ambiguity_fail_closed_over_vlm_guess(tmp_path):
    agent = _GuessingBlockAgent()
    result = run_visual_grounding_stage(
        problem=_block_problem(),
        plan=parse_plan_text("(unstack robot block_yellow block_purple)\n(unstack robot block_red block_orange)"),
        contract=CONTRACT,
        policy=POLICY,
        source_image_path=_block_image(
            tmp_path / "ambiguous.png",
            duplicate_right_tower=True,
        ),
        agent=agent,
        output_directory=tmp_path / "visual",
    )

    assert result.vlm_observation is not None
    assert result.adaptive_color_regions is not None
    assert result.adaptive_color_regions.status == "PARTIAL"
    assert result.observation is not None
    raw_blue = next(entity for entity in result.vlm_observation.entities if entity.object_id == "block_blue")
    final_blue = next(entity for entity in result.observation.entities if entity.object_id == "block_blue")
    assert raw_blue.status == "VISIBLE"
    assert raw_blue.bbox is not None
    assert final_blue.status == "AMBIGUOUS"
    assert final_blue.bbox is None
    assert result.certificate.status == "UNKNOWN"


def test_rack_depth_unknown_selectively_runs_relation_review_and_fuses(
    tmp_path,
):
    agent = _RackRegionAndRelationAgent()

    result = run_visual_grounding_stage(
        problem=_rack_problem(),
        plan=[],
        contract=CONTRACT,
        policy=POLICY,
        source_image_path=_image(tmp_path / "rack.png"),
        agent=agent,
        output_directory=tmp_path / "visual",
    )

    assert result.geometry_certificate.status == "UNKNOWN"
    assert result.relation_review_eligibility.should_run_relation_review
    assert result.relation_graph_result is not None
    assert result.relation_graph_result.observation is not None
    assert result.relation_fusion is not None
    assert result.relation_fusion.upgraded_claim_ids == ["relation:on_rack:bowl1:rack1"]
    assert result.certificate.status == "PASS"
    assert result.region_vlm_calls == 1
    assert result.relation_graph_vlm_calls == 1
    assert result.actual_vlm_calls == 2
    assert agent.calls == 2
    assert (tmp_path / "visual/geometry_certificate.json").is_file()
    assert (tmp_path / "visual/relation_fusion.json").is_file()
    accounting = json.loads((tmp_path / "visual/call_accounting.json").read_text(encoding="utf-8"))
    assert accounting["region_vlm_calls"] == 1
    assert accounting["relation_graph_vlm_calls"] == 1
    assert accounting["relation_fusion_applied"] is True


def test_relation_review_can_be_deferred_without_losing_eligibility(
    tmp_path,
):
    agent = _RackRegionAndRelationAgent()

    result = run_visual_grounding_stage(
        problem=_rack_problem(),
        plan=[],
        contract=CONTRACT,
        policy=POLICY,
        source_image_path=_image(tmp_path / "rack.png"),
        agent=agent,
        output_directory=tmp_path / "visual",
        run_relation_review=False,
    )

    assert result.geometry_certificate.status == "UNKNOWN"
    assert (
        result.relation_review_eligibility
        .should_run_relation_review
    )
    assert result.relation_graph_result is None
    assert result.relation_fusion is None
    assert result.certificate.status == "UNKNOWN"
    assert result.region_vlm_calls == 1
    assert result.relation_graph_vlm_calls == 0
    assert result.actual_vlm_calls == 1
    assert agent.calls == 1
    accounting = json.loads(
        (tmp_path / "visual/call_accounting.json").read_text(
            encoding="utf-8"
        )
    )
    assert accounting["relation_review_deferred"] is True
    assert accounting["relation_fusion_applied"] is False


def test_weak_vlm_rack_geometry_can_trigger_relation_review(tmp_path):
    agent = _RackRegionAndRelationAgent(bowl_outside_rack=True)

    result = run_visual_grounding_stage(
        problem=_rack_problem(),
        plan=[],
        contract=CONTRACT,
        policy=POLICY,
        source_image_path=_image(tmp_path / "rack.png"),
        agent=agent,
        output_directory=tmp_path / "visual",
    )

    assert result.geometry_certificate.status == "FAIL"
    assert result.relation_review_eligibility.should_run_relation_review
    assert result.relation_graph_result is not None
    assert result.relation_fusion is not None
    assert result.certificate.status == "PASS"
    assert result.region_vlm_calls == 1
    assert result.relation_graph_vlm_calls == 1
    assert result.actual_vlm_calls == 2
    assert agent.calls == 2
    assert (tmp_path / "visual/relation_review_quality.json").is_file()
