"""Tests for the edge-blind canonical colored-object proposer."""

from dataclasses import replace
from pathlib import Path

import pytest
from physemrepair.color_regions import (
    BASIC_COLOR_RGB,
    DEFAULT_CONFIG,
    AdaptiveColorRegionResult,
    is_adaptive_color_entity_id,
    merge_adaptive_color_observation,
    propose_adaptive_color_regions,
)
from physemrepair.visual_evidence_stage import (
    VisualRegionEntitySpec,
    VisualRegionRequest,
    build_visual_region_request,
)
from physemrepair.visual_grounding_verifier import (
    NormalizedBox,
    NormalizedPoint,
    NormalizedSupportSegment,
    VisualEntityObservation,
    VisualEntitySpec,
    VisualGroundingClaim,
    VisualGroundingObservation,
    VisualGroundingRequest,
    image_receipt,
)
from PIL import Image, ImageDraw, ImageEnhance
from pydantic import ValidationError

BLOCK_IDS = [
    "block_yellow",
    "block_purple",
    "block_green",
    "block_red",
    "block_orange",
    "block_blue",
]


def _draw_scene(*, extra_blue=False, omit_green=False):
    image = Image.new("RGB", (320, 240), (238, 238, 232))
    draw = ImageDraw.Draw(image)
    # Same-color distractors: taking the largest component would select these.
    draw.rounded_rectangle(
        (10, 35, 100, 95),
        radius=4,
        fill=BASIC_COLOR_RGB["yellow"],
    )
    draw.ellipse(
        (230, 35, 305, 100),
        fill=BASIC_COLOR_RGB["orange"],
    )
    # Two independent three-block towers on a common workspace baseline.
    rows = {
        "yellow": (120, 145),
        "purple": (145, 170),
        "green": (170, 195),
        "red": (120, 145),
        "orange": (145, 170),
        "blue": (170, 195),
    }
    for color in ("yellow", "purple", "green"):
        if color == "green" and omit_green:
            continue
        top, bottom = rows[color]
        draw.rectangle((120, top, 150, bottom), fill=BASIC_COLOR_RGB[color])
    for color in ("red", "orange", "blue"):
        top, bottom = rows[color]
        draw.rectangle((180, top, 210, bottom), fill=BASIC_COLOR_RGB[color])
    if extra_blue:
        # A second equally plausible colored tower must not be forced onto the
        # one symbolic red/orange/blue identity tuple.
        for color in ("red", "orange", "blue"):
            top, bottom = rows[color]
            draw.rectangle(
                (250, top, 280, bottom),
                fill=BASIC_COLOR_RGB[color],
            )
    return image


def _request(path: Path):
    return VisualRegionRequest(
        schema_version="unidomain-visual-region-request-v1",
        image=image_receipt(path),
        gravity_axis="positive_y",
        entities=[
            *[
                VisualRegionEntitySpec(
                    object_id=object_id,
                    evidence_role="required",
                )
                for object_id in BLOCK_IDS
            ],
            VisualRegionEntitySpec(
                object_id="table1",
                type_predicates=["table"],
                evidence_role="required",
                request_support_surfaces=True,
            ),
        ],
    )


def _save(path, image):
    image.save(path, format="PNG")
    return path


def _entity(result, object_id):
    return next(entity for entity in result.entities if entity.object_id == object_id)


def _family_request(path: Path, object_ids):
    return VisualRegionRequest(
        schema_version="unidomain-visual-region-request-v1",
        image=image_receipt(path),
        gravity_axis="positive_y",
        entities=[
            VisualRegionEntitySpec(
                object_id=object_id,
                type_predicates=[object_id.split("_", 1)[0]],
                evidence_role="required",
            )
            for object_id in object_ids
        ],
    )


def _draw_family_scene(
    *,
    extra_yellow_bowl=False,
    pale_white_bowls=0,
    short_orange_bowl=False,
):
    image = Image.new("RGB", (480, 320), (238, 238, 232))
    draw = ImageDraw.Draw(image)
    # Large elongated drawers.
    draw.rounded_rectangle(
        (20, 25, 170, 75),
        radius=5,
        fill=BASIC_COLOR_RGB["yellow"],
    )
    draw.rounded_rectangle(
        (20, 82, 170, 132),
        radius=5,
        fill=BASIC_COLOR_RGB["green"],
    )
    # A compact horizontal bowl row.
    draw.ellipse(
        (230, 35, 270, 70),
        fill=BASIC_COLOR_RGB["yellow"],
    )
    orange_box = (295, 45, 335, 60) if short_orange_bowl else (295, 35, 335, 70)
    draw.ellipse(orange_box, fill=BASIC_COLOR_RGB["orange"])
    draw.ellipse(
        (360, 35, 400, 70),
        fill=BASIC_COLOR_RGB["green"],
    )
    pale_locations = [(415, 35, 455, 70), (180, 35, 220, 70)]
    for box in pale_locations[:pale_white_bowls]:
        draw.ellipse(box, fill=(185, 215, 215))
    if extra_yellow_bowl:
        draw.ellipse(
            (415, 35, 455, 70),
            fill=BASIC_COLOR_RGB["yellow"],
        )
    # Two compact three-block towers.  Yellow and green now occur in all
    # three families, so color alone cannot solve identity.
    rows = {
        "yellow": (205, 230),
        "purple": (230, 255),
        "green": (255, 280),
        "red": (205, 230),
        "orange": (230, 255),
        "blue": (255, 280),
    }
    for color in ("yellow", "purple", "green"):
        top, bottom = rows[color]
        draw.rectangle((235, top, 265, bottom), fill=BASIC_COLOR_RGB[color])
    for color in ("red", "orange", "blue"):
        top, bottom = rows[color]
        draw.rectangle((330, top, 360, bottom), fill=BASIC_COLOR_RGB[color])
    return image


FAMILY_IDS = [
    *BLOCK_IDS,
    "bowl_yellow",
    "bowl_orange",
    "bowl_green",
    "drawer_yellow",
    "drawer_green",
]


def test_adaptive_components_ignore_large_same_color_distractors(tmp_path):
    path = _save(tmp_path / "scene.png", _draw_scene())
    result = propose_adaptive_color_regions(
        image=path,
        request=_request(path),
    )

    assert result.status == "RESOLVED"
    assert {entity.object_id for entity in result.entities} == set(BLOCK_IDS)
    assert all(entity.status == "VISIBLE" for entity in result.entities)
    assert all(entity.region_source == "mask_bbox" for entity in result.entities)
    yellow = _entity(result, "block_yellow")
    assert yellow.bbox is not None
    # The small tower block is around x=[375,469], not the large left drawer.
    assert 350 < yellow.bbox.x_min < 400
    assert 450 < yellow.bbox.x_max < 490
    assert result.workspace_support is not None
    assert 800 < result.workspace_support.start.y < 830
    assert result.workspace_support.start.y == result.workspace_support.end.y


def test_result_records_valid_deterministic_config_receipt(tmp_path):
    path = _save(tmp_path / "scene.png", _draw_scene())
    request = _request(path)

    first = propose_adaptive_color_regions(image=path, request=request)
    repeated = propose_adaptive_color_regions(image=path, request=request)
    changed = propose_adaptive_color_regions(
        image=path,
        request=request,
        config=replace(
            DEFAULT_CONFIG,
            max_candidates_per_color=(DEFAULT_CONFIG.max_candidates_per_color + 1),
        ),
    )

    assert len(first.config_sha256) == 64
    assert first.config_sha256 == repeated.config_sha256
    assert first.config_sha256 != changed.config_sha256


def test_result_rejects_malformed_config_receipt(tmp_path):
    path = _save(tmp_path / "scene.png", _draw_scene())
    result = propose_adaptive_color_regions(
        image=path,
        request=_request(path),
    )
    payload = result.model_dump(mode="json")
    payload["config_sha256"] = "not-a-sha256"

    with pytest.raises(
        ValidationError,
        match="config_sha256 must be lowercase hexadecimal",
    ):
        AdaptiveColorRegionResult.model_validate(payload)


def test_global_brightness_change_keeps_resolved_boxes(tmp_path):
    original = _draw_scene()
    darker = ImageEnhance.Brightness(original).enhance(0.65)
    first_path = _save(tmp_path / "first.png", original)
    second_path = _save(tmp_path / "second.png", darker)

    first = propose_adaptive_color_regions(
        image=first_path,
        request=_request(first_path),
    )
    second = propose_adaptive_color_regions(
        image=second_path,
        request=_request(second_path),
    )

    assert first.status == second.status == "RESOLVED"
    first_boxes = {entity.object_id: entity.bbox for entity in first.entities}
    second_boxes = {entity.object_id: entity.bbox for entity in second.entities}
    assert first_boxes == second_boxes


def test_same_color_objects_resolve_to_independent_family_shapes(tmp_path):
    path = _save(tmp_path / "families.png", _draw_family_scene())
    mixed_request = _family_request(path, FAMILY_IDS)
    block_request = _family_request(path, BLOCK_IDS)

    mixed = propose_adaptive_color_regions(
        image=path,
        request=mixed_request,
    )
    blocks_only = propose_adaptive_color_regions(
        image=path,
        request=block_request,
    )

    assert mixed.status == "RESOLVED"
    assert all(entity.status == "VISIBLE" for entity in mixed.entities)
    yellow_block = _entity(mixed, "block_yellow").bbox
    yellow_bowl = _entity(mixed, "bowl_yellow").bbox
    yellow_drawer = _entity(mixed, "drawer_yellow").bbox
    assert yellow_block is not None
    assert yellow_bowl is not None
    assert yellow_drawer is not None
    assert yellow_drawer.x_max < yellow_bowl.x_min
    assert yellow_bowl.y_max < yellow_block.y_min
    assert yellow_drawer.x_max - yellow_drawer.x_min > 250
    assert yellow_bowl.x_max - yellow_bowl.x_min < 100
    assert yellow_block.x_max - yellow_block.x_min < 100
    # Bowls and drawers must never move the inferred table baseline.
    assert mixed.workspace_support == blocks_only.workspace_support
    assert mixed.workspace_support is not None


def test_family_models_are_stable_under_global_brightness(tmp_path):
    original = _draw_family_scene()
    darker = ImageEnhance.Brightness(original).enhance(0.62)
    first_path = _save(tmp_path / "families.png", original)
    second_path = _save(tmp_path / "families-dark.png", darker)

    first = propose_adaptive_color_regions(
        image=first_path,
        request=_family_request(first_path, FAMILY_IDS),
    )
    second = propose_adaptive_color_regions(
        image=second_path,
        request=_family_request(second_path, FAMILY_IDS),
    )

    assert first.status == second.status == "RESOLVED"
    assert {entity.object_id: entity.bbox for entity in first.entities} == {
        entity.object_id: entity.bbox for entity in second.entities
    }


def test_unique_low_saturation_component_completes_bowl_family(tmp_path):
    original = _draw_family_scene(pale_white_bowls=1)
    darker = ImageEnhance.Brightness(original).enhance(0.65)
    first_path = _save(tmp_path / "white-bowl.png", original)
    second_path = _save(tmp_path / "white-bowl-dark.png", darker)
    object_ids = [*FAMILY_IDS, "bowl_white"]

    first = propose_adaptive_color_regions(
        image=first_path,
        request=_family_request(first_path, object_ids),
    )
    second = propose_adaptive_color_regions(
        image=second_path,
        request=_family_request(second_path, object_ids),
    )

    assert first.status == second.status == "RESOLVED"
    first_white = _entity(first, "bowl_white")
    second_white = _entity(second, "bowl_white")
    assert first_white.status == second_white.status == "VISIBLE"
    assert first_white.bbox == second_white.bbox
    diagnostic = next(row for row in first.diagnostics if row.object_id == "bowl_white")
    assert diagnostic.candidate_count == 1
    assert "nested-Otsu low-saturation" in diagnostic.explanation


def test_multiple_low_saturation_family_completions_stay_ambiguous(tmp_path):
    path = _save(
        tmp_path / "two-pale-bowls.png",
        _draw_family_scene(pale_white_bowls=2),
    )
    object_ids = [*FAMILY_IDS, "bowl_white"]
    result = propose_adaptive_color_regions(
        image=path,
        request=_family_request(path, object_ids),
    )

    white = _entity(result, "bowl_white")
    assert result.status == "PARTIAL"
    assert white.status == "AMBIGUOUS"
    assert white.bbox is None
    diagnostic = next(row for row in result.diagnostics if row.object_id == "bowl_white")
    assert diagnostic.candidate_count == 2
    assert "More than one" in diagnostic.explanation


def test_duplicate_same_family_color_remains_ambiguous(tmp_path):
    path = _save(
        tmp_path / "duplicate-bowl.png",
        _draw_family_scene(extra_yellow_bowl=True),
    )
    result = propose_adaptive_color_regions(
        image=path,
        request=_family_request(path, FAMILY_IDS),
    )

    yellow_bowl = _entity(result, "bowl_yellow")
    assert result.status == "PARTIAL"
    assert yellow_bowl.status == "AMBIGUOUS"
    assert yellow_bowl.bbox is None
    diagnostic = next(row for row in result.diagnostics if row.object_id == "bowl_yellow")
    assert diagnostic.semantic_family == "bowl"
    assert diagnostic.assignment_margin == 0.0


def test_short_unique_family_component_preserves_identity_but_not_full_extent(
    tmp_path,
):
    path = _save(
        tmp_path / "short-bowl.png",
        _draw_family_scene(short_orange_bowl=True),
    )
    result = propose_adaptive_color_regions(
        image=path,
        request=_family_request(path, FAMILY_IDS),
    )

    orange_bowl = _entity(result, "bowl_orange")
    assert result.status == "RESOLVED"
    assert orange_bowl.status == "PARTIALLY_VISIBLE"
    assert orange_bowl.bbox is not None
    assert orange_bowl.region_source == "mask_bbox"
    diagnostic = next(row for row in result.diagnostics if row.object_id == "bowl_orange")
    assert diagnostic.status == "RESOLVED"
    assert "physical extent remains partial" in diagnostic.explanation
    assert any(
        "full object bottom is not pixel-anchored" in cue
        for cue in orange_bowl.visible_cues
    )
    assert all(_entity(result, object_id).status == "VISIBLE" for object_id in BLOCK_IDS)
    assert result.workspace_support is not None


def test_canonical_id_helper_matches_fail_closed_ownership():
    assert is_adaptive_color_entity_id("block_red")
    assert is_adaptive_color_entity_id("bowl_white")
    assert is_adaptive_color_entity_id("drawer_gray")
    assert is_adaptive_color_entity_id("drawer_grey")
    assert not is_adaptive_color_entity_id("drawer1")
    assert not is_adaptive_color_entity_id("rack_green")
    assert not is_adaptive_color_entity_id("block_teal")
    assert not is_adaptive_color_entity_id("prefix_block_red")


def test_white_and_gray_are_explicit_ambiguity_not_unanchored_visibility(
    tmp_path,
):
    image = _draw_family_scene()
    draw = ImageDraw.Draw(image)
    draw.ellipse((410, 90, 450, 125), fill=(250, 250, 250))
    draw.rounded_rectangle(
        (20, 140, 170, 190),
        radius=5,
        fill=(128, 128, 128),
    )
    path = _save(tmp_path / "achromatic.png", image)
    object_ids = [*FAMILY_IDS, "bowl_white", "drawer_gray"]
    request = _family_request(path, object_ids)
    adaptive = propose_adaptive_color_regions(
        image=path,
        request=request,
    )

    for object_id in ("bowl_white", "drawer_gray"):
        entity = _entity(adaptive, object_id)
        assert entity.status == "AMBIGUOUS"
        assert entity.bbox is None
        assert entity.region_source is None

    base = VisualGroundingObservation(
        schema_version="unidomain-visual-grounding-observation-v1",
        image=request.image,
        gravity_axis=request.gravity_axis,
        producer="gpt-fixture-observer",
        entities=[
            VisualEntityObservation(
                object_id=object_id,
                status="VISIBLE",
                region_source="vlm_bbox",
                bbox=NormalizedBox(
                    x_min=10,
                    y_min=10,
                    x_max=20,
                    y_max=20,
                ),
                confidence=0.9,
            )
            for object_id in ("bowl_white", "drawer_gray")
        ],
    )
    merged = merge_adaptive_color_observation(
        base=base,
        adaptive=adaptive,
    )
    achromatic = [entity for entity in merged.entities if entity.object_id in {"bowl_white", "drawer_gray"}]
    assert all(entity.status == "AMBIGUOUS" for entity in achromatic)
    assert all(entity.bbox is None for entity in achromatic)


def test_equal_same_color_components_abstain_instead_of_guessing(tmp_path):
    path = _save(
        tmp_path / "ambiguous.png",
        _draw_scene(extra_blue=True),
    )
    result = propose_adaptive_color_regions(
        image=path,
        request=_request(path),
    )

    blue = _entity(result, "block_blue")
    assert result.status == "PARTIAL"
    assert blue.status == "AMBIGUOUS"
    assert blue.bbox is None
    diagnostic = next(row for row in result.diagnostics if row.object_id == "block_blue")
    assert diagnostic.status == "AMBIGUOUS"


def test_missing_color_abstains_safely(tmp_path):
    path = _save(
        tmp_path / "missing.png",
        _draw_scene(omit_green=True),
    )
    result = propose_adaptive_color_regions(
        image=path,
        request=_request(path),
    )

    green = _entity(result, "block_green")
    assert result.status == "PARTIAL"
    assert green.status == "AMBIGUOUS"
    assert green.bbox is None


def _grounding_request(path, *, reverse):
    entities = [VisualEntitySpec(object_id=object_id) for object_id in BLOCK_IDS]
    if reverse:
        subject, target = "block_purple", "block_yellow"
    else:
        subject, target = "block_yellow", "block_purple"
    return VisualGroundingRequest(
        schema_version="unidomain-visual-grounding-request-v1",
        applicability="REQUIRED",
        image=image_receipt(path),
        gravity_axis="positive_y",
        entities=entities,
        claims=[
            VisualGroundingClaim(
                claim_id=f"relation:on:{subject}:{target}",
                kind="direct_support",
                subject=subject,
                target=target,
                predicate="on",
            )
        ],
        reason="test",
    )


def test_candidate_support_edges_cannot_change_region_proposals(tmp_path):
    path = _save(tmp_path / "scene.png", _draw_scene())
    forward = build_visual_region_request(_grounding_request(path, reverse=False))
    reverse = build_visual_region_request(_grounding_request(path, reverse=True))

    assert forward == reverse
    first = propose_adaptive_color_regions(image=path, request=forward)
    second = propose_adaptive_color_regions(image=path, request=reverse)
    assert first.model_dump(mode="json") == second.model_dump(mode="json")


def test_merge_overrides_blocks_and_adds_common_workspace_surface(tmp_path):
    path = _save(tmp_path / "scene.png", _draw_scene())
    request = _request(path)
    adaptive = propose_adaptive_color_regions(image=path, request=request)
    wrong_box = NormalizedBox(
        x_min=0,
        y_min=0,
        x_max=10,
        y_max=10,
    )
    base = VisualGroundingObservation(
        schema_version="unidomain-visual-grounding-observation-v1",
        image=request.image,
        gravity_axis=request.gravity_axis,
        producer="gpt-fixture-observer",
        entities=[
            *[
                VisualEntityObservation(
                    object_id=object_id,
                    status="VISIBLE",
                    region_source="vlm_bbox",
                    bbox=wrong_box,
                    confidence=0.9,
                )
                for object_id in BLOCK_IDS
            ],
            VisualEntityObservation(
                object_id="table1",
                status="VISIBLE",
                region_source="vlm_bbox",
                bbox=NormalizedBox(
                    x_min=0,
                    y_min=800,
                    x_max=1000,
                    y_max=1000,
                ),
                support_surfaces=[
                    NormalizedSupportSegment(
                        start=NormalizedPoint(x=0, y=500),
                        end=NormalizedPoint(x=1000, y=500),
                    )
                ],
                confidence=0.95,
            ),
            VisualEntityObservation(
                object_id="bowl_yellow",
                status="VISIBLE",
                region_source="vlm_bbox",
                bbox=NormalizedBox(
                    x_min=700,
                    y_min=100,
                    x_max=850,
                    y_max=250,
                ),
                confidence=0.95,
            ),
        ],
    )

    merged = merge_adaptive_color_observation(
        base=base,
        adaptive=adaptive,
        workspace_object_id="table1",
    )

    assert len(adaptive.config_sha256) == 64
    assert next(entity for entity in merged.entities if entity.object_id == "block_red").region_source == "mask_bbox"
    table = next(entity for entity in merged.entities if entity.object_id == "table1")
    # A baseline derived from the tower bottoms is not independent evidence
    # that the table owns that plane.  It removes the free-form VLM line but
    # is passed separately to scene reconciliation as a hypothesis.
    assert table.support_surfaces == []
    bowl = next(entity for entity in merged.entities if entity.object_id == "bowl_yellow")
    assert bowl.region_source == "vlm_bbox"
