"""Edge-blind, image-adaptive rack-rail proposals using NumPy and Pillow.

This module deliberately has no access to a candidate scene graph, plan,
problem initial state, task identifier, or benchmark case number.  It consumes
only one normalized image, an entity-only ``VisualRegionRequest``, and the base
pixel observation that localizes each requested entity.

The proposer is conservative.  Within a visible rack bbox it uses an Otsu
grayscale split and relative local contrast to find long, thin, horizontally
connected dark bands.  Missing evidence, thick dark objects, short/vertical
marks, and same-height multi-segment ambiguity produce an explicit abstention.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Dict,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
)

import numpy as np
from PIL import Image, ImageOps
from pydantic import Field, field_validator, model_validator

from unidomain.online_repair.schemas import StrictModel
from unidomain.online_repair.visual_grounding import (
    NormalizedBox,
    NormalizedPoint,
    NormalizedSupportSegment,
    VisualGroundingObservation,
    VisualImageReceipt,
    image_receipt,
)

if TYPE_CHECKING:
    from unidomain.online_repair.visual_stage import VisualRegionRequest


@dataclass(frozen=True)
class AdaptiveFixtureSurfaceConfig:
    """One global, task-independent rack-rail proposal policy."""

    max_side: int = 720
    min_gray_dynamic_range: float = 0.08
    min_line_length_pixels: int = 14
    min_line_length_fraction: float = 0.22
    max_horizontal_gap_pixels: int = 2
    max_horizontal_gap_fraction: float = 0.01
    max_row_gap_pixels: int = 1
    min_adjacent_run_overlap: float = 0.40
    min_band_dark_fill: float = 0.55
    max_band_thickness_pixels: int = 14
    max_band_thickness_fraction: float = 0.10
    max_thickness_to_length: float = 0.12
    local_context_scale: float = 2.0
    min_relative_contrast: float = 0.15
    same_level_tolerance_pixels: int = 4
    max_rails_per_fixture: int = 8

    def __post_init__(self) -> None:
        positive_integers = {
            "max_side": self.max_side,
            "min_line_length_pixels": self.min_line_length_pixels,
            "max_band_thickness_pixels": self.max_band_thickness_pixels,
            "same_level_tolerance_pixels": self.same_level_tolerance_pixels,
            "max_rails_per_fixture": self.max_rails_per_fixture,
        }
        for name, value in positive_integers.items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")
        nonnegative_integers = {
            "max_horizontal_gap_pixels": self.max_horizontal_gap_pixels,
            "max_row_gap_pixels": self.max_row_gap_pixels,
        }
        for name, value in nonnegative_integers.items():
            if value < 0:
                raise ValueError(f"{name} cannot be negative")
        unit_values = {
            "min_gray_dynamic_range": self.min_gray_dynamic_range,
            "min_line_length_fraction": self.min_line_length_fraction,
            "max_horizontal_gap_fraction": self.max_horizontal_gap_fraction,
            "min_adjacent_run_overlap": self.min_adjacent_run_overlap,
            "min_band_dark_fill": self.min_band_dark_fill,
            "max_band_thickness_fraction": self.max_band_thickness_fraction,
            "max_thickness_to_length": self.max_thickness_to_length,
            "min_relative_contrast": self.min_relative_contrast,
        }
        for name, value in unit_values.items():
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        if self.local_context_scale <= 0.0:
            raise ValueError("local_context_scale must be positive")


DEFAULT_CONFIG = AdaptiveFixtureSurfaceConfig()


FixtureProposalStatus = Literal[
    "RESOLVED",
    "AMBIGUOUS",
    "NO_EVIDENCE",
    "NOT_LOCALIZED",
]


class AdaptiveFixtureSurfaceProposal(StrictModel):
    """Proposed support surfaces for one requested rack entity."""

    object_id: str
    status: FixtureProposalStatus
    support_surfaces: List[NormalizedSupportSegment] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_status(self) -> "AdaptiveFixtureSurfaceProposal":
        if self.status == "RESOLVED":
            if not self.support_surfaces:
                raise ValueError("resolved fixture proposal needs rail segments")
        elif self.support_surfaces:
            raise ValueError("abstained fixture proposals cannot assert surfaces")
        return self


class AdaptiveFixtureSurfaceDiagnostic(StrictModel):
    """Auditable image statistics and selection outcome for one rack."""

    object_id: str
    status: FixtureProposalStatus
    otsu_threshold: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    gray_dynamic_range: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )
    dark_pixel_fraction: Optional[float] = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )
    candidate_band_count: int = Field(ge=0)
    accepted_segment_count: int = Field(ge=0)
    rejected_band_counts: Dict[str, int] = Field(default_factory=dict)
    explanation: str


class AdaptiveFixtureSurfaceResult(StrictModel):
    """Task-independent rack surface proposals plus frozen diagnostics."""

    schema_version: Literal["unidomain-adaptive-fixture-surfaces-v1"]
    image: VisualImageReceipt
    gravity_axis: Literal[
        "positive_y",
        "negative_y",
        "positive_x",
        "negative_x",
    ]
    producer: Literal["numpy-pillow-adaptive-fixture-surfaces-v1"]
    config_sha256: str
    status: Literal["RESOLVED", "PARTIAL", "ABSTAINED"]
    proposals: List[AdaptiveFixtureSurfaceProposal]
    diagnostics: List[AdaptiveFixtureSurfaceDiagnostic]
    blockers: List[str] = Field(default_factory=list)

    @field_validator("config_sha256")
    @classmethod
    def validate_config_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValueError("config_sha256 must be lowercase hexadecimal")
        return value

    @model_validator(mode="after")
    def validate_result(self) -> "AdaptiveFixtureSurfaceResult":
        proposal_ids = [proposal.object_id for proposal in self.proposals]
        diagnostic_ids = [
            diagnostic.object_id for diagnostic in self.diagnostics
        ]
        if len(proposal_ids) != len(set(proposal_ids)):
            raise ValueError("fixture proposal IDs must be unique")
        if proposal_ids != diagnostic_ids:
            raise ValueError(
                "fixture diagnostics must align with proposal order"
            )
        resolved = sum(
            proposal.status == "RESOLVED" for proposal in self.proposals
        )
        if self.proposals and resolved == len(self.proposals):
            expected: Literal["RESOLVED", "PARTIAL", "ABSTAINED"] = "RESOLVED"
        elif resolved:
            expected = "PARTIAL"
        else:
            expected = "ABSTAINED"
        if self.status != expected:
            raise ValueError(f"adaptive fixture result status must be {expected}")
        return self


@dataclass(frozen=True)
class _Run:
    row: int
    start: int
    end: int

    @property
    def length(self) -> int:
        return self.end - self.start


@dataclass(frozen=True)
class _Band:
    x_start: int
    x_end: int
    y_start: int
    y_end: int
    contrast: float
    score: float

    @property
    def length(self) -> int:
        return self.x_end - self.x_start

    @property
    def thickness(self) -> int:
        return self.y_end - self.y_start

    @property
    def center_y(self) -> float:
        return (self.y_start + self.y_end) / 2.0


def _config_sha256(config: AdaptiveFixtureSurfaceConfig) -> str:
    payload = "|".join(
        f"{name}={getattr(config, name)!r}"
        for name in config.__dataclass_fields__
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _load_image(
    image: Union[str, Path, Image.Image],
    expected: VisualImageReceipt,
) -> Image.Image:
    if isinstance(image, Image.Image):
        loaded = ImageOps.exif_transpose(image).convert("RGB")
        if loaded.size != (expected.width, expected.height):
            raise ValueError("image dimensions disagree with frozen receipt")
        return loaded
    path = Path(image).expanduser().resolve()
    if image_receipt(path) != expected:
        raise ValueError("image receipt disagrees with frozen region request")
    with Image.open(path) as source:
        return ImageOps.exif_transpose(source).convert("RGB").copy()


def _proposal_image(image: Image.Image, max_side: int) -> Image.Image:
    longest = max(image.size)
    if longest <= max_side:
        return image.copy()
    scale = max_side / longest
    size = (
        max(1, round(image.width * scale)),
        max(1, round(image.height * scale)),
    )
    return image.resize(size, Image.Resampling.BILINEAR)


def _otsu_threshold(values: np.ndarray) -> Optional[float]:
    flat = np.asarray(values, dtype=np.float64).reshape(-1)
    if flat.size == 0 or float(np.ptp(flat)) <= np.finfo(float).eps:
        return None
    histogram, edges = np.histogram(flat, bins=256, range=(0.0, 1.0))
    total = int(histogram.sum())
    if total == 0:
        return None
    centers = (edges[:-1] + edges[1:]) / 2.0
    probabilities = histogram.astype(np.float64) / total
    cumulative_weight = np.cumsum(probabilities)
    cumulative_mean = np.cumsum(probabilities * centers)
    total_mean = cumulative_mean[-1]
    denominator = cumulative_weight * (1.0 - cumulative_weight)
    score = np.full_like(denominator, -1.0)
    valid = denominator > np.finfo(float).eps
    score[valid] = (
        (total_mean * cumulative_weight[valid] - cumulative_mean[valid])
        ** 2
        / denominator[valid]
    )
    return float(centers[int(np.argmax(score))])


def _pixel_crop(
    box: NormalizedBox,
    *,
    width: int,
    height: int,
) -> Tuple[int, int, int, int]:
    left = max(0, min(width - 1, math.floor(box.x_min * width / 1000.0)))
    top = max(0, min(height - 1, math.floor(box.y_min * height / 1000.0)))
    right = max(
        left + 1,
        min(width, math.ceil(box.x_max * width / 1000.0)),
    )
    bottom = max(
        top + 1,
        min(height, math.ceil(box.y_max * height / 1000.0)),
    )
    return left, top, right, bottom


def _row_runs(
    row: np.ndarray,
    *,
    max_gap: int,
) -> List[Tuple[int, int]]:
    active = np.flatnonzero(row)
    if not len(active):
        return []
    runs: List[Tuple[int, int]] = []
    start = int(active[0])
    previous = start
    for value in active[1:]:
        current = int(value)
        if current - previous - 1 > max_gap:
            runs.append((start, previous + 1))
            start = current
        previous = current
    runs.append((start, previous + 1))
    return runs


def _interval_overlap_fraction(
    first: Tuple[int, int],
    second: Tuple[int, int],
) -> float:
    overlap = max(0, min(first[1], second[1]) - max(first[0], second[0]))
    denominator = min(first[1] - first[0], second[1] - second[0])
    return overlap / denominator if denominator > 0 else 0.0


def _candidate_runs(
    *,
    dark: np.ndarray,
    config: AdaptiveFixtureSurfaceConfig,
) -> List[_Run]:
    minimum_length = max(
        config.min_line_length_pixels,
        math.ceil(dark.shape[1] * config.min_line_length_fraction),
    )
    maximum_gap = max(
        config.max_horizontal_gap_pixels,
        math.ceil(dark.shape[1] * config.max_horizontal_gap_fraction),
    )
    return [
        _Run(row=row, start=start, end=end)
        for row in range(dark.shape[0])
        for start, end in _row_runs(dark[row], max_gap=maximum_gap)
        if end - start >= minimum_length
    ]


def _group_runs(
    runs: Sequence[_Run],
    *,
    config: AdaptiveFixtureSurfaceConfig,
) -> List[List[_Run]]:
    groups: List[List[_Run]] = []
    for run in sorted(runs, key=lambda item: (item.row, item.start, item.end)):
        choices: List[Tuple[float, int]] = []
        for index, group in enumerate(groups):
            previous = group[-1]
            row_gap = run.row - previous.row - 1
            if row_gap < 0 or row_gap > config.max_row_gap_pixels:
                continue
            overlap = _interval_overlap_fraction(
                (run.start, run.end),
                (previous.start, previous.end),
            )
            if overlap >= config.min_adjacent_run_overlap:
                choices.append((overlap, index))
        if not choices:
            groups.append([run])
            continue
        _, selected = max(choices, key=lambda item: (item[0], -item[1]))
        groups[selected].append(run)
    return groups


def _context_values(
    gray: np.ndarray,
    *,
    x_start: int,
    x_end: int,
    y_start: int,
    y_end: int,
    scale: float,
) -> np.ndarray:
    thickness = y_end - y_start
    context = max(2, math.ceil(thickness * scale))
    pieces = []
    if y_start > 0:
        pieces.append(
            gray[max(0, y_start - context) : y_start, x_start:x_end]
        )
    if y_end < gray.shape[0]:
        pieces.append(
            gray[y_end : min(gray.shape[0], y_end + context), x_start:x_end]
        )
    nonempty = [piece.reshape(-1) for piece in pieces if piece.size]
    return np.concatenate(nonempty) if nonempty else np.asarray([])


def _evaluate_groups(
    *,
    groups: Sequence[Sequence[_Run]],
    gray: np.ndarray,
    dark: np.ndarray,
    dynamic_range: float,
    config: AdaptiveFixtureSurfaceConfig,
) -> Tuple[List[_Band], Dict[str, int]]:
    accepted: List[_Band] = []
    rejected = {
        "too_thick": 0,
        "insufficient_dark_fill": 0,
        "insufficient_local_contrast": 0,
    }
    for group in groups:
        starts = np.asarray([run.start for run in group], dtype=np.float64)
        ends = np.asarray([run.end for run in group], dtype=np.float64)
        x_start = int(round(float(np.median(starts))))
        x_end = int(round(float(np.median(ends))))
        y_start = min(run.row for run in group)
        y_end = max(run.row for run in group) + 1
        length = x_end - x_start
        thickness = y_end - y_start
        maximum_thickness = max(
            1,
            min(
                config.max_band_thickness_pixels,
                math.ceil(gray.shape[0] * config.max_band_thickness_fraction),
                math.ceil(length * config.max_thickness_to_length),
            ),
        )
        if thickness > maximum_thickness:
            rejected["too_thick"] += 1
            continue
        band_mask = dark[y_start:y_end, x_start:x_end]
        dark_fill = float(band_mask.mean()) if band_mask.size else 0.0
        if dark_fill < config.min_band_dark_fill:
            rejected["insufficient_dark_fill"] += 1
            continue
        context = _context_values(
            gray,
            x_start=x_start,
            x_end=x_end,
            y_start=y_start,
            y_end=y_end,
            scale=config.local_context_scale,
        )
        if not len(context):
            rejected["insufficient_local_contrast"] += 1
            continue
        line_level = float(
            np.median(gray[y_start:y_end, x_start:x_end])
        )
        context_level = float(np.median(context))
        contrast = (context_level - line_level) / max(
            dynamic_range,
            np.finfo(float).eps,
        )
        if contrast < config.min_relative_contrast:
            rejected["insufficient_local_contrast"] += 1
            continue
        score = (
            contrast
            + length / gray.shape[1]
            - thickness / max(length, 1)
        )
        accepted.append(
            _Band(
                x_start=x_start,
                x_end=x_end,
                y_start=y_start,
                y_end=y_end,
                contrast=contrast,
                score=score,
            )
        )
    return accepted, rejected


def _deduplicate_bands(
    bands: Sequence[_Band],
    *,
    config: AdaptiveFixtureSurfaceConfig,
) -> List[_Band]:
    selected: List[_Band] = []
    for band in sorted(bands, key=lambda item: item.score, reverse=True):
        duplicate = any(
            abs(band.center_y - previous.center_y)
            <= max(
                config.same_level_tolerance_pixels,
                band.thickness,
                previous.thickness,
            )
            and _interval_overlap_fraction(
                (band.x_start, band.x_end),
                (previous.x_start, previous.x_end),
            )
            >= config.min_adjacent_run_overlap
            for previous in selected
        )
        if not duplicate:
            selected.append(band)
    return sorted(selected, key=lambda item: (item.center_y, item.x_start))


def _has_same_level_ambiguity(
    bands: Sequence[_Band],
    *,
    config: AdaptiveFixtureSurfaceConfig,
) -> bool:
    for index, first in enumerate(bands):
        for second in bands[index + 1 :]:
            if (
                abs(first.center_y - second.center_y)
                <= config.same_level_tolerance_pixels
                and _interval_overlap_fraction(
                    (first.x_start, first.x_end),
                    (second.x_start, second.x_end),
                )
                < config.min_adjacent_run_overlap
            ):
                return True
    return False


def _normalized_segment(
    band: _Band,
    *,
    crop_left: int,
    crop_top: int,
    width: int,
    height: int,
    fixture_bbox: NormalizedBox,
) -> NormalizedSupportSegment:
    y = crop_top + band.center_y
    x_start = 1000.0 * (crop_left + band.x_start) / width
    x_end = 1000.0 * (crop_left + band.x_end) / width
    normalized_y = 1000.0 * y / height
    return NormalizedSupportSegment(
        start=NormalizedPoint(
            x=max(fixture_bbox.x_min, min(fixture_bbox.x_max, x_start)),
            y=max(
                fixture_bbox.y_min,
                min(fixture_bbox.y_max, normalized_y),
            ),
        ),
        end=NormalizedPoint(
            x=max(fixture_bbox.x_min, min(fixture_bbox.x_max, x_end)),
            y=max(
                fixture_bbox.y_min,
                min(fixture_bbox.y_max, normalized_y),
            ),
        ),
    )


def _not_localized(
    object_id: str,
    explanation: str,
) -> Tuple[
    AdaptiveFixtureSurfaceProposal,
    AdaptiveFixtureSurfaceDiagnostic,
]:
    return (
        AdaptiveFixtureSurfaceProposal(
            object_id=object_id,
            status="NOT_LOCALIZED",
        ),
        AdaptiveFixtureSurfaceDiagnostic(
            object_id=object_id,
            status="NOT_LOCALIZED",
            candidate_band_count=0,
            accepted_segment_count=0,
            explanation=explanation,
        ),
    )


def propose_adaptive_fixture_surfaces(
    *,
    image: Union[str, Path, Image.Image],
    request: "VisualRegionRequest",
    base: VisualGroundingObservation,
    config: AdaptiveFixtureSurfaceConfig = DEFAULT_CONFIG,
) -> AdaptiveFixtureSurfaceResult:
    """Propose visible horizontal rack rails without reading candidate edges."""

    if base.image != request.image:
        raise ValueError("base observation and region request use different images")
    if base.gravity_axis != request.gravity_axis:
        raise ValueError(
            "base observation and region request use different gravity axes"
        )
    source = _load_image(image, request.image)
    proposal_image = _proposal_image(source, config.max_side)
    config_receipt = _config_sha256(config)
    rack_specs = [
        entity
        for entity in request.entities
        if "rack" in entity.type_predicates
    ]
    if not rack_specs:
        return AdaptiveFixtureSurfaceResult(
            schema_version="unidomain-adaptive-fixture-surfaces-v1",
            image=request.image,
            gravity_axis=request.gravity_axis,
            producer="numpy-pillow-adaptive-fixture-surfaces-v1",
            config_sha256=config_receipt,
            status="ABSTAINED",
            proposals=[],
            diagnostics=[],
            blockers=["No requested entity has the rack type predicate."],
        )
    if request.gravity_axis not in {"positive_y", "negative_y"}:
        proposals = [
            AdaptiveFixtureSurfaceProposal(
                object_id=spec.object_id,
                status="NO_EVIDENCE",
            )
            for spec in rack_specs
        ]
        diagnostics = [
            AdaptiveFixtureSurfaceDiagnostic(
                object_id=spec.object_id,
                status="NO_EVIDENCE",
                candidate_band_count=0,
                accepted_segment_count=0,
                explanation=(
                    "This horizontal-rail proposer abstains when image gravity "
                    "is not vertical."
                ),
            )
            for spec in rack_specs
        ]
        return AdaptiveFixtureSurfaceResult(
            schema_version="unidomain-adaptive-fixture-surfaces-v1",
            image=request.image,
            gravity_axis=request.gravity_axis,
            producer="numpy-pillow-adaptive-fixture-surfaces-v1",
            config_sha256=config_receipt,
            status="ABSTAINED",
            proposals=proposals,
            diagnostics=diagnostics,
            blockers=["Horizontal rail geometry is inapplicable to this gravity."],
        )

    base_entities = {entity.object_id: entity for entity in base.entities}
    gray_image = (
        np.asarray(proposal_image.convert("L"), dtype=np.float64) / 255.0
    )
    proposals: List[AdaptiveFixtureSurfaceProposal] = []
    diagnostics: List[AdaptiveFixtureSurfaceDiagnostic] = []
    blockers: List[str] = []
    for spec in rack_specs:
        observation = base_entities.get(spec.object_id)
        if (
            observation is None
            or observation.status not in {"VISIBLE", "PARTIALLY_VISIBLE"}
            or observation.bbox is None
        ):
            explanation = (
                "The base observation does not uniquely localize a visible "
                "rack bbox; fixture-surface proposal abstained."
            )
            proposal, diagnostic = _not_localized(
                spec.object_id,
                explanation,
            )
            proposals.append(proposal)
            diagnostics.append(diagnostic)
            blockers.append(explanation)
            continue

        left, top, right, bottom = _pixel_crop(
            observation.bbox,
            width=proposal_image.width,
            height=proposal_image.height,
        )
        crop = gray_image[top:bottom, left:right]
        dynamic_range = float(
            np.percentile(crop, 90) - np.percentile(crop, 1)
        )
        otsu = _otsu_threshold(crop)
        if otsu is None or dynamic_range < config.min_gray_dynamic_range:
            explanation = (
                "The rack crop has no stable image-adaptive dark/light split."
            )
            proposals.append(
                AdaptiveFixtureSurfaceProposal(
                    object_id=spec.object_id,
                    status="NO_EVIDENCE",
                )
            )
            diagnostics.append(
                AdaptiveFixtureSurfaceDiagnostic(
                    object_id=spec.object_id,
                    status="NO_EVIDENCE",
                    otsu_threshold=otsu,
                    gray_dynamic_range=dynamic_range,
                    candidate_band_count=0,
                    accepted_segment_count=0,
                    explanation=explanation,
                )
            )
            blockers.append(explanation)
            continue

        dark = crop <= otsu
        dark_fraction = float(dark.mean())
        runs = _candidate_runs(dark=dark, config=config)
        groups = _group_runs(runs, config=config)
        accepted, rejected = _evaluate_groups(
            groups=groups,
            gray=crop,
            dark=dark,
            dynamic_range=dynamic_range,
            config=config,
        )
        bands = _deduplicate_bands(accepted, config=config)
        ambiguous = (
            _has_same_level_ambiguity(bands, config=config)
            or len(bands) > config.max_rails_per_fixture
        )
        if ambiguous:
            explanation = (
                "Multiple disjoint or excessive horizontal dark-band "
                "interpretations remain; rail assignment abstained."
            )
            status: FixtureProposalStatus = "AMBIGUOUS"
            surfaces: List[NormalizedSupportSegment] = []
        elif not bands:
            explanation = (
                "No long, thin, locally contrasted horizontal rack rail "
                "survived the global proposal policy."
            )
            status = "NO_EVIDENCE"
            surfaces = []
        else:
            explanation = (
                "Long, thin horizontal dark bands are uniquely supported by "
                "Otsu separation and relative local contrast inside the rack."
            )
            status = "RESOLVED"
            surfaces = [
                _normalized_segment(
                    band,
                    crop_left=left,
                    crop_top=top,
                    width=proposal_image.width,
                    height=proposal_image.height,
                    fixture_bbox=observation.bbox,
                )
                for band in bands
            ]
        proposals.append(
            AdaptiveFixtureSurfaceProposal(
                object_id=spec.object_id,
                status=status,
                support_surfaces=surfaces,
            )
        )
        diagnostics.append(
            AdaptiveFixtureSurfaceDiagnostic(
                object_id=spec.object_id,
                status=status,
                otsu_threshold=otsu,
                gray_dynamic_range=dynamic_range,
                dark_pixel_fraction=dark_fraction,
                candidate_band_count=len(groups),
                accepted_segment_count=len(surfaces),
                rejected_band_counts=rejected,
                explanation=explanation,
            )
        )
        if status != "RESOLVED":
            blockers.append(f"{spec.object_id}: {explanation}")

    resolved_count = sum(
        proposal.status == "RESOLVED" for proposal in proposals
    )
    if proposals and resolved_count == len(proposals):
        result_status: Literal["RESOLVED", "PARTIAL", "ABSTAINED"] = "RESOLVED"
    elif resolved_count:
        result_status = "PARTIAL"
    else:
        result_status = "ABSTAINED"
    return AdaptiveFixtureSurfaceResult(
        schema_version="unidomain-adaptive-fixture-surfaces-v1",
        image=request.image,
        gravity_axis=request.gravity_axis,
        producer="numpy-pillow-adaptive-fixture-surfaces-v1",
        config_sha256=config_receipt,
        status=result_status,
        proposals=proposals,
        diagnostics=diagnostics,
        blockers=list(dict.fromkeys(blockers)),
    )


def merge_adaptive_fixture_surfaces(
    *,
    base: VisualGroundingObservation,
    adaptive: AdaptiveFixtureSurfaceResult,
) -> VisualGroundingObservation:
    """Replace resolved rack surfaces while preserving all other base evidence."""

    if base.image != adaptive.image:
        raise ValueError("base and adaptive observations use different images")
    if base.gravity_axis != adaptive.gravity_axis:
        raise ValueError(
            "base and adaptive observations use different gravity axes"
        )
    resolved = {
        proposal.object_id: proposal
        for proposal in adaptive.proposals
        if proposal.status == "RESOLVED"
    }
    if not resolved:
        return base

    merged = []
    consumed: set[str] = set()
    for entity in base.entities:
        proposal = resolved.get(entity.object_id)
        if proposal is None:
            merged.append(entity)
            continue
        if (
            entity.status not in {"VISIBLE", "PARTIALLY_VISIBLE"}
            or entity.bbox is None
        ):
            raise ValueError(
                "resolved fixture proposal targets an unlocalized base entity"
            )
        merged.append(
            entity.model_copy(
                update={
                    "support_surfaces": list(proposal.support_surfaces),
                }
            )
        )
        consumed.add(entity.object_id)
    missing = set(resolved).difference(consumed)
    if missing:
        raise ValueError(
            f"resolved fixture proposals are absent from base: {sorted(missing)}"
        )
    return VisualGroundingObservation(
        schema_version="unidomain-visual-grounding-observation-v1",
        image=base.image,
        gravity_axis=base.gravity_axis,
        producer=(
            base.producer + "+numpy-pillow-adaptive-fixture-surfaces-v1"
        ),
        entities=merged,
        floor_surfaces=list(base.floor_surfaces),
    )


__all__ = [
    "AdaptiveFixtureSurfaceConfig",
    "AdaptiveFixtureSurfaceDiagnostic",
    "AdaptiveFixtureSurfaceProposal",
    "AdaptiveFixtureSurfaceResult",
    "DEFAULT_CONFIG",
    "merge_adaptive_fixture_surfaces",
    "propose_adaptive_fixture_surfaces",
]
