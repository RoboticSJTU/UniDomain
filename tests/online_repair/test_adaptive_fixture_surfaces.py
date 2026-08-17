"""Tests for the edge-blind NumPy/Pillow rack-rail proposer."""

import inspect
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from unidomain.online_repair.adaptive_fixture_surfaces import (
    merge_adaptive_fixture_surfaces,
    propose_adaptive_fixture_surfaces,
)
from unidomain.online_repair.visual_grounding import (
    NormalizedBox,
    NormalizedPoint,
    NormalizedSupportSegment,
    VisualEntityObservation,
    VisualGroundingObservation,
    image_receipt,
)
from unidomain.online_repair.visual_stage import (
    VisualRegionEntitySpec,
    VisualRegionRequest,
)

IMAGE_SIZE = (320, 240)
RACK_PIXELS = (20, 20, 300, 220)


def _normalized_box(box):
    left, top, right, bottom = box
    return NormalizedBox(
        x_min=1000.0 * left / IMAGE_SIZE[0],
        y_min=1000.0 * top / IMAGE_SIZE[1],
        x_max=1000.0 * right / IMAGE_SIZE[0],
        y_max=1000.0 * bottom / IMAGE_SIZE[1],
    )


def _save(path: Path, image: Image.Image) -> Path:
    image.save(path, format="PNG")
    return path


def _scene(kind: str) -> Image.Image:
    image = Image.new("RGB", IMAGE_SIZE, (232, 232, 228))
    draw = ImageDraw.Draw(image)
    if kind == "short_vertical":
        draw.rectangle((155, 45, 158, 190), fill=(22, 22, 22))
    elif kind == "solid":
        draw.rectangle((60, 55, 260, 175), fill=(22, 22, 22))
    elif kind == "two_rails":
        draw.rectangle((45, 70, 275, 73), fill=(22, 22, 22))
        draw.rectangle((45, 150, 275, 153), fill=(22, 22, 22))
        # Vertical posts are intentionally present. They must not turn the
        # whole rack into one thick connected component.
        draw.rectangle((45, 55, 48, 175), fill=(22, 22, 22))
        draw.rectangle((272, 55, 275, 175), fill=(22, 22, 22))
    elif kind == "ambiguous":
        draw.rectangle((30, 105, 135, 108), fill=(22, 22, 22))
        draw.rectangle((185, 105, 290, 108), fill=(22, 22, 22))
    elif kind == "outside":
        draw.rectangle((45, 225, 275, 228), fill=(22, 22, 22))
    else:
        raise ValueError(kind)
    return image


def _request(path: Path, *, include_table: bool = False):
    entities = [
        VisualRegionEntitySpec(
            object_id="rack1",
            type_predicates=["rack"],
            evidence_role="required",
            request_support_surfaces=True,
        )
    ]
    if include_table:
        entities.append(
            VisualRegionEntitySpec(
                object_id="table1",
                type_predicates=["table"],
                evidence_role="competitor_context",
                request_support_surfaces=True,
            )
        )
    return VisualRegionRequest(
        schema_version="unidomain-visual-region-request-v1",
        image=image_receipt(path),
        gravity_axis="positive_y",
        entities=entities,
    )


def _base(request, *, include_table: bool = False, rack_status="VISIBLE"):
    entities = []
    if rack_status == "VISIBLE":
        entities.append(
            VisualEntityObservation(
                object_id="rack1",
                status="VISIBLE",
                region_source="vlm_bbox",
                bbox=_normalized_box(RACK_PIXELS),
                support_surfaces=[
                    NormalizedSupportSegment(
                        start=NormalizedPoint(x=400, y=400),
                        end=NormalizedPoint(x=401, y=500),
                    )
                ],
                confidence=0.95,
            )
        )
    else:
        entities.append(
            VisualEntityObservation(
                object_id="rack1",
                status="AMBIGUOUS",
                confidence=0.4,
            )
        )
    if include_table:
        entities.append(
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
                        start=NormalizedPoint(x=0, y=800),
                        end=NormalizedPoint(x=1000, y=800),
                    )
                ],
                confidence=0.95,
            )
        )
    return VisualGroundingObservation(
        schema_version="unidomain-visual-grounding-observation-v1",
        image=request.image,
        gravity_axis=request.gravity_axis,
        producer="base-vlm",
        entities=entities,
    )


def _proposal(result):
    return next(
        proposal
        for proposal in result.proposals
        if proposal.object_id == "rack1"
    )


def test_interface_has_no_claim_plan_or_task_id_inputs():
    assert set(
        inspect.signature(propose_adaptive_fixture_surfaces).parameters
    ) == {"image", "request", "base", "config"}


def test_short_vertical_line_abstains_safely(tmp_path):
    path = _save(tmp_path / "vertical.png", _scene("short_vertical"))
    request = _request(path)

    result = propose_adaptive_fixture_surfaces(
        image=path,
        request=request,
        base=_base(request),
    )

    assert result.status == "ABSTAINED"
    assert _proposal(result).status == "NO_EVIDENCE"
    assert _proposal(result).support_surfaces == []
    assert len(result.config_sha256) == 64


def test_dark_solid_object_is_not_mistaken_for_a_rail(tmp_path):
    path = _save(tmp_path / "solid.png", _scene("solid"))
    request = _request(path)

    result = propose_adaptive_fixture_surfaces(
        image=path,
        request=request,
        base=_base(request),
    )

    assert result.status == "ABSTAINED"
    assert _proposal(result).status == "NO_EVIDENCE"
    diagnostic = result.diagnostics[0]
    assert diagnostic.rejected_band_counts["too_thick"] >= 1


def test_two_horizontal_rails_are_resolved_inside_fixture_bbox(tmp_path):
    path = _save(tmp_path / "rails.png", _scene("two_rails"))
    request = _request(path)

    result = propose_adaptive_fixture_surfaces(
        image=path,
        request=request,
        base=_base(request),
    )

    assert result.status == "RESOLVED"
    proposal = _proposal(result)
    assert proposal.status == "RESOLVED"
    assert len(proposal.support_surfaces) == 2
    rack = _normalized_box(RACK_PIXELS)
    assert all(
        rack.x_min <= segment.start.x < segment.end.x <= rack.x_max
        and rack.y_min <= segment.start.y == segment.end.y <= rack.y_max
        for segment in proposal.support_surfaces
    )
    ys = [segment.start.y for segment in proposal.support_surfaces]
    assert ys[0] == pytest.approx(1000.0 * 72 / IMAGE_SIZE[1], abs=8)
    assert ys[1] == pytest.approx(1000.0 * 152 / IMAGE_SIZE[1], abs=8)
    assert result.diagnostics[0].otsu_threshold is not None
    assert result.diagnostics[0].gray_dynamic_range is not None


def test_same_level_disjoint_dark_bands_are_ambiguous(tmp_path):
    path = _save(tmp_path / "ambiguous.png", _scene("ambiguous"))
    request = _request(path)

    result = propose_adaptive_fixture_surfaces(
        image=path,
        request=request,
        base=_base(request),
    )

    assert result.status == "ABSTAINED"
    assert _proposal(result).status == "AMBIGUOUS"
    assert _proposal(result).support_surfaces == []
    assert "Multiple disjoint" in result.diagnostics[0].explanation


def test_dark_line_outside_fixture_bbox_is_not_proposed(tmp_path):
    path = _save(tmp_path / "outside.png", _scene("outside"))
    request = _request(path)

    result = propose_adaptive_fixture_surfaces(
        image=path,
        request=request,
        base=_base(request),
    )

    assert result.status == "ABSTAINED"
    assert _proposal(result).status == "NO_EVIDENCE"
    assert _proposal(result).support_surfaces == []


def test_only_rack_surfaces_are_replaced_by_merge(tmp_path):
    path = _save(tmp_path / "rails.png", _scene("two_rails"))
    request = _request(path, include_table=True)
    base = _base(request, include_table=True)
    result = propose_adaptive_fixture_surfaces(
        image=path,
        request=request,
        base=base,
    )

    merged = merge_adaptive_fixture_surfaces(base=base, adaptive=result)

    rack = next(
        entity for entity in merged.entities if entity.object_id == "rack1"
    )
    table = next(
        entity for entity in merged.entities if entity.object_id == "table1"
    )
    assert rack.support_surfaces == _proposal(result).support_surfaces
    assert table.support_surfaces == next(
        entity for entity in base.entities if entity.object_id == "table1"
    ).support_surfaces
    assert merged.producer.endswith(
        "+numpy-pillow-adaptive-fixture-surfaces-v1"
    )


def test_unlocalized_rack_abstains_and_merge_is_identity(tmp_path):
    path = _save(tmp_path / "rails.png", _scene("two_rails"))
    request = _request(path)
    base = _base(request, rack_status="AMBIGUOUS")

    result = propose_adaptive_fixture_surfaces(
        image=path,
        request=request,
        base=base,
    )
    merged = merge_adaptive_fixture_surfaces(base=base, adaptive=result)

    assert result.status == "ABSTAINED"
    assert _proposal(result).status == "NOT_LOCALIZED"
    assert merged is base
