"""Task-ID-free canonical colored-object proposals using NumPy/Pillow only.

The proposal stage is deliberately *edge blind*.  It consumes the normalized
image and the entity-only :class:`VisualRegionRequest`, but never a candidate
support graph, plan, problem initial state, or benchmark task identifier.

Colors are not segmented with hand-written per-color HSV intervals.  Instead,
one image-wide Otsu threshold separates chromatic evidence from the background
and every surviving pixel is assigned to its nearest basic-color hue prototype.
Connected components are then selected with separate, canonical family models:
blocks use repeated compact scale and stack coherence, bowls use compact scale
and horizontal-row coherence, and drawers use their independently estimated
large elongated shape.  Ambiguous or missing assignments become explicit
``AMBIGUOUS`` observations rather than guessed boxes.

This is a conservative benchmark bootstrap, not an open-world detector.  It is
restricted to exact ``block|bowl|drawer_<basic-color>`` identifiers.  A future
detector can replace this producer without changing the deterministic visual
certificate.
"""

from __future__ import annotations

import colorsys
import hashlib
import math
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Dict,
    List,
    Literal,
    Mapping,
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
    GravityAxis,
    NormalizedBox,
    NormalizedPoint,
    NormalizedSupportSegment,
    VisualEntityObservation,
    VisualGroundingObservation,
    VisualImageReceipt,
    image_receipt,
)

if TYPE_CHECKING:
    from unidomain.online_repair.visual_stage import VisualRegionRequest


# These are semantic prototypes, not lower/upper segmentation thresholds.  One
# shared set names image-adaptive chromatic components.  Bowl and drawer
# materials may shift hue (for example, a dark green glazed bowl can look
# blue-green), so those families use one global semantic hue-distance tolerance
# after segmentation.  Blocks remain strict because their matte colors closely
# match the prototypes.
BASIC_COLOR_RGB: Mapping[str, Tuple[int, int, int]] = {
    "red": (220, 40, 40),
    "orange": (240, 130, 20),
    "yellow": (235, 210, 20),
    "green": (60, 150, 60),
    "blue": (30, 120, 200),
    "purple": (110, 60, 145),
}

_BASIC_COLOR_NAMES = tuple(BASIC_COLOR_RGB)
_BASIC_COLOR_HUES = np.asarray(
    [
        colorsys.rgb_to_hsv(
            red / 255.0,
            green / 255.0,
            blue / 255.0,
        )[0]
        for red, green, blue in BASIC_COLOR_RGB.values()
    ],
    dtype=np.float64,
)
_ACHROMATIC_COLOR_NAMES = ("white", "gray", "grey")
_CANONICAL_COLOR_NAMES = _BASIC_COLOR_NAMES + _ACHROMATIC_COLOR_NAMES
_COLORED_OBJECT_ID = re.compile(
    r"^(block|bowl|drawer)_("
    + "|".join(re.escape(color) for color in _CANONICAL_COLOR_NAMES)
    + r")$"
)
SemanticFamily = Literal["block", "bowl", "drawer"]


@dataclass(frozen=True)
class AdaptiveColorRegionConfig:
    """One global, color-independent proposal policy."""

    max_side: int = 480
    saturation_otsu_scale: float = 1.0
    min_saturation_dynamic_range: float = 0.08
    min_hue_margin: float = 0.005
    min_component_area_fraction: float = 0.0001
    dense_projection_fraction: float = 0.25
    max_candidates_per_color: int = 12
    min_family_color_count: int = 3
    max_material_hue_distance: float = 0.22
    semantic_hue_distance_weight: float = 1.0
    scale_distance_weight: float = 0.9
    stack_coherence_weight: float = 0.45
    bowl_row_coherence_weight: float = 0.80
    max_scale_log_distance: float = 0.62
    max_bowl_scale_log_distance: float = 0.95
    min_family_gravity_extent_ratio: float = 0.68
    max_achromatic_scale_log_distance: float = 0.40
    max_achromatic_row_offset_ratio: float = 0.40
    max_achromatic_saturation_ratio: float = 0.50
    max_neighbor_gap_ratio: float = 0.35
    min_neighbor_center_separation_ratio: float = 0.45
    max_row_center_offset_ratio: float = 0.70
    min_row_center_separation_ratio: float = 0.45
    min_assignment_margin: float = 0.08
    min_resolved_score: float = 0.20
    max_selected_box_iou: float = 0.25
    min_tower_overlap: float = 0.35
    min_tower_size: int = 2
    min_tower_count: int = 2
    baseline_tolerance_ratio: float = 0.30

    def __post_init__(self) -> None:
        if self.max_side <= 0:
            raise ValueError("max_side must be positive")
        unit_values = {
            "saturation_otsu_scale": self.saturation_otsu_scale,
            "min_saturation_dynamic_range": (
                self.min_saturation_dynamic_range
            ),
            "min_hue_margin": self.min_hue_margin,
            "max_material_hue_distance": self.max_material_hue_distance,
            "min_component_area_fraction": (
                self.min_component_area_fraction
            ),
            "dense_projection_fraction": self.dense_projection_fraction,
            "min_assignment_margin": self.min_assignment_margin,
            "min_family_gravity_extent_ratio": (
                self.min_family_gravity_extent_ratio
            ),
            "max_achromatic_scale_log_distance": (
                self.max_achromatic_scale_log_distance
            ),
            "max_achromatic_row_offset_ratio": (
                self.max_achromatic_row_offset_ratio
            ),
            "max_achromatic_saturation_ratio": (
                self.max_achromatic_saturation_ratio
            ),
            "max_selected_box_iou": self.max_selected_box_iou,
            "min_tower_overlap": self.min_tower_overlap,
            "baseline_tolerance_ratio": self.baseline_tolerance_ratio,
            "max_neighbor_gap_ratio": self.max_neighbor_gap_ratio,
            "min_neighbor_center_separation_ratio": (
                self.min_neighbor_center_separation_ratio
            ),
            "max_row_center_offset_ratio": (
                self.max_row_center_offset_ratio
            ),
            "min_row_center_separation_ratio": (
                self.min_row_center_separation_ratio
            ),
        }
        for name, value in unit_values.items():
            if not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        if self.max_candidates_per_color <= 0:
            raise ValueError("max_candidates_per_color must be positive")
        if self.min_family_color_count <= 0:
            raise ValueError("min_family_color_count must be positive")
        if self.scale_distance_weight <= 0.0:
            raise ValueError("scale_distance_weight must be positive")
        if self.semantic_hue_distance_weight <= 0.0:
            raise ValueError(
                "semantic_hue_distance_weight must be positive"
            )
        if self.stack_coherence_weight <= 0.0:
            raise ValueError("stack_coherence_weight must be positive")
        if self.bowl_row_coherence_weight <= 0.0:
            raise ValueError("bowl_row_coherence_weight must be positive")
        if self.max_scale_log_distance <= 0.0:
            raise ValueError("max_scale_log_distance must be positive")
        if self.max_bowl_scale_log_distance <= 0.0:
            raise ValueError(
                "max_bowl_scale_log_distance must be positive"
            )
        if self.min_resolved_score < 0.0:
            raise ValueError("min_resolved_score cannot be negative")
        if self.min_tower_size < 2 or self.min_tower_count < 2:
            raise ValueError("workspace inference needs at least two towers")


DEFAULT_CONFIG = AdaptiveColorRegionConfig()


class AdaptiveRegionDiagnostic(StrictModel):
    """Auditable selection evidence for one canonical colored object."""

    object_id: str
    semantic_family: SemanticFamily
    semantic_color: str
    status: Literal["RESOLVED", "AMBIGUOUS", "MISSING"]
    candidate_count: int = Field(ge=0)
    assignment_margin: Optional[float] = Field(default=None, ge=0.0)
    selected_score: Optional[float] = None
    explanation: str


class AdaptiveColorRegionResult(StrictModel):
    """Canonical colored-object observations ready for deterministic merge."""

    schema_version: Literal["unidomain-adaptive-color-regions-v1"]
    image: VisualImageReceipt
    gravity_axis: GravityAxis
    producer: Literal["numpy-pillow-adaptive-color-v1"]
    config_sha256: str
    status: Literal["RESOLVED", "PARTIAL", "ABSTAINED"]
    entities: List[VisualEntityObservation]
    diagnostics: List[AdaptiveRegionDiagnostic]
    workspace_support: Optional[NormalizedSupportSegment] = None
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
    def validate_result(self) -> "AdaptiveColorRegionResult":
        entity_ids = [entity.object_id for entity in self.entities]
        diagnostic_ids = [
            diagnostic.object_id for diagnostic in self.diagnostics
        ]
        if len(entity_ids) != len(set(entity_ids)):
            raise ValueError("adaptive region entity IDs must be unique")
        if entity_ids != diagnostic_ids:
            raise ValueError(
                "adaptive diagnostics must align with entity observation order"
            )
        resolved = sum(
            entity.status in {"VISIBLE", "PARTIALLY_VISIBLE"}
            for entity in self.entities
        )
        expected: Literal["RESOLVED", "PARTIAL", "ABSTAINED"]
        if self.entities and resolved == len(self.entities):
            expected = "RESOLVED"
        elif self.entities:
            expected = "PARTIAL"
        else:
            expected = "ABSTAINED"
        if self.status != expected:
            raise ValueError(f"adaptive result status must be {expected}")
        return self


@dataclass(frozen=True)
class _ColoredSpec:
    object_id: str
    family: SemanticFamily
    color: str

    @property
    def is_chromatic(self) -> bool:
        return self.color in BASIC_COLOR_RGB


@dataclass(frozen=True)
class _Component:
    color: str
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    area: int
    fill_ratio: float
    mean_saturation: float
    mean_hue: float
    mean_hue_margin: float
    touches_border: bool
    unary_score: float

    @property
    def width(self) -> int:
        return self.x_max - self.x_min

    @property
    def height(self) -> int:
        return self.y_max - self.y_min


def _config_sha256(config: AdaptiveColorRegionConfig) -> str:
    payload = "|".join(
        f"{name}={getattr(config, name)!r}"
        for name in config.__dataclass_fields__
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def is_adaptive_color_entity_id(object_id: str) -> bool:
    """Return whether this producer fail-closed owns ``object_id``."""

    return _COLORED_OBJECT_ID.fullmatch(object_id) is not None


def _parse_colored_specs(
    entities: Sequence[object],
) -> List[_ColoredSpec]:
    specs: List[_ColoredSpec] = []
    for entity in entities:
        object_id = getattr(entity, "object_id", "")
        match = _COLORED_OBJECT_ID.fullmatch(object_id)
        if match is not None:
            raw_color = match.group(2)
            specs.append(
                _ColoredSpec(
                    object_id=object_id,
                    family=match.group(1),  # type: ignore[arg-type]
                    color="gray" if raw_color == "grey" else raw_color,
                )
            )
    return specs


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


def _longest_dense_run(
    counts: np.ndarray,
    fraction: float,
) -> Tuple[int, int]:
    if counts.size == 0:
        return 0, 0
    cutoff = max(1, math.ceil(float(counts.max()) * fraction))
    active = counts >= cutoff
    runs: List[Tuple[int, int]] = []
    start: Optional[int] = None
    for index, value in enumerate(active):
        if value and start is None:
            start = index
        elif not value and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(active)))
    if not runs:
        nonzero = np.flatnonzero(counts)
        if not len(nonzero):
            return 0, 0
        return int(nonzero[0]), int(nonzero[-1] + 1)
    return max(
        runs,
        key=lambda run: (
            int(counts[run[0] : run[1]].sum()),
            run[1] - run[0],
            -run[0],
        ),
    )


def _component_score(
    *,
    width: int,
    height: int,
    fill_ratio: float,
    mean_saturation: float,
    saturation_cutoff: float,
    mean_hue_margin: float,
    min_hue_margin: float,
    touches_border: bool,
) -> float:
    aspect_score = math.exp(-abs(math.log(max(width, 1) / max(height, 1))))
    fill_score = min(1.0, max(0.0, fill_ratio))
    saturation_score = min(
        1.0,
        max(
            0.0,
            (mean_saturation - saturation_cutoff)
            / max(1.0 - saturation_cutoff, np.finfo(float).eps),
        ),
    )
    hue_score = min(
        1.0,
        mean_hue_margin / max(4.0 * min_hue_margin, np.finfo(float).eps),
    )
    score = (
        0.35 * fill_score
        + 0.30 * aspect_score
        + 0.20 * saturation_score
        + 0.15 * hue_score
    )
    if touches_border:
        score -= 0.15
    return score


def _circular_hue_mean(values: np.ndarray) -> float:
    """Return a stable mean for circular hue values in ``[0, 1)``."""

    angles = np.asarray(values, dtype=np.float64) * (2.0 * math.pi)
    vector = np.mean(np.exp(1j * angles))
    if abs(vector) <= np.finfo(float).eps:
        return float(np.asarray(values, dtype=np.float64).mean() % 1.0)
    return float((np.angle(vector) / (2.0 * math.pi)) % 1.0)


def _connected_components(
    *,
    mask: np.ndarray,
    color: str,
    hue: np.ndarray,
    saturation: np.ndarray,
    hue_margin: np.ndarray,
    saturation_cutoff: float,
    config: AdaptiveColorRegionConfig,
) -> List[_Component]:
    height, width = mask.shape
    visited = np.zeros(mask.shape, dtype=bool)
    minimum_area = max(
        9,
        math.ceil(height * width * config.min_component_area_fraction),
    )
    components: List[_Component] = []
    offsets = (
        (-1, -1),
        (-1, 0),
        (-1, 1),
        (0, -1),
        (0, 1),
        (1, -1),
        (1, 0),
        (1, 1),
    )
    for source_y, source_x in zip(*np.where(mask)):
        if visited[source_y, source_x]:
            continue
        queue = deque([(int(source_y), int(source_x))])
        visited[source_y, source_x] = True
        pixels_y: List[int] = []
        pixels_x: List[int] = []
        while queue:
            current_y, current_x = queue.pop()
            pixels_y.append(current_y)
            pixels_x.append(current_x)
            for delta_y, delta_x in offsets:
                next_y = current_y + delta_y
                next_x = current_x + delta_x
                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and mask[next_y, next_x]
                    and not visited[next_y, next_x]
                ):
                    visited[next_y, next_x] = True
                    queue.append((next_y, next_x))
        if len(pixels_y) < minimum_area:
            continue

        ys = np.asarray(pixels_y, dtype=np.int32)
        xs = np.asarray(pixels_x, dtype=np.int32)
        raw_y_min = int(ys.min())
        raw_y_max = int(ys.max()) + 1
        row_counts = np.bincount(
            ys - raw_y_min,
            minlength=raw_y_max - raw_y_min,
        )
        row_start, row_end = _longest_dense_run(
            row_counts,
            config.dense_projection_fraction,
        )
        y_min = raw_y_min + row_start
        y_max = raw_y_min + row_end
        in_rows = (ys >= y_min) & (ys < y_max)
        if not np.any(in_rows):
            continue

        row_xs = xs[in_rows]
        raw_x_min = int(row_xs.min())
        raw_x_max = int(row_xs.max()) + 1
        column_counts = np.bincount(
            row_xs - raw_x_min,
            minlength=raw_x_max - raw_x_min,
        )
        column_start, column_end = _longest_dense_run(
            column_counts,
            config.dense_projection_fraction,
        )
        x_min = raw_x_min + column_start
        x_max = raw_x_min + column_end
        retained = (
            in_rows
            & (xs >= x_min)
            & (xs < x_max)
        )
        area = int(np.count_nonzero(retained))
        box_width = x_max - x_min
        box_height = y_max - y_min
        if area < minimum_area or box_width < 3 or box_height < 3:
            continue
        fill_ratio = area / (box_width * box_height)
        retained_y = ys[retained]
        retained_x = xs[retained]
        mean_saturation = float(
            saturation[retained_y, retained_x].mean()
        )
        mean_hue = _circular_hue_mean(
            hue[retained_y, retained_x]
        )
        mean_margin = float(hue_margin[retained_y, retained_x].mean())
        touches_border = (
            x_min == 0
            or y_min == 0
            or x_max == width
            or y_max == height
        )
        unary_score = _component_score(
            width=box_width,
            height=box_height,
            fill_ratio=fill_ratio,
            mean_saturation=mean_saturation,
            saturation_cutoff=saturation_cutoff,
            mean_hue_margin=mean_margin,
            min_hue_margin=config.min_hue_margin,
            touches_border=touches_border,
        )
        components.append(
            _Component(
                color=color,
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                area=area,
                fill_ratio=fill_ratio,
                mean_saturation=mean_saturation,
                mean_hue=mean_hue,
                mean_hue_margin=mean_margin,
                touches_border=touches_border,
                unary_score=unary_score,
            )
        )
    return sorted(
        components,
        key=lambda component: (
            component.unary_score,
            component.area,
            -component.y_min,
            -component.x_min,
        ),
        reverse=True,
    )[: config.max_candidates_per_color]


def _scale_distance(
    component: _Component,
    reference_width: float,
    reference_height: float,
) -> float:
    return math.hypot(
        math.log(component.width / reference_width),
        math.log(component.height / reference_height),
    )


def _component_axis_intervals(
    component: _Component,
    gravity_axis: GravityAxis,
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    if gravity_axis in {"positive_y", "negative_y"}:
        return (
            (float(component.y_min), float(component.y_max)),
            (float(component.x_min), float(component.x_max)),
        )
    return (
        (float(component.x_min), float(component.x_max)),
        (float(component.y_min), float(component.y_max)),
    )


def _stack_coherence(
    *,
    source: _Component,
    candidates: Mapping[str, Sequence[_Component]],
    reference_width: float,
    reference_height: float,
    gravity_axis: GravityAxis,
    config: AdaptiveColorRegionConfig,
) -> float:
    """Return an unlabeled repeated-stack score without reading graph edges."""

    pool = [
        component
        for color_components in candidates.values()
        for component in color_components
        if _scale_distance(
            component,
            reference_width,
            reference_height,
        )
        <= config.max_scale_log_distance
    ]
    try:
        source_index = next(
            index for index, component in enumerate(pool) if component is source
        )
    except StopIteration:
        return 0.0
    gravity_reference = (
        reference_height
        if gravity_axis in {"positive_y", "negative_y"}
        else reference_width
    )
    neighbors: List[List[int]] = [[] for _ in pool]
    for first in range(len(pool)):
        first_gravity, first_perpendicular = _component_axis_intervals(
            pool[first],
            gravity_axis,
        )
        for second in range(first + 1, len(pool)):
            if pool[first].color == pool[second].color:
                continue
            second_gravity, second_perpendicular = (
                _component_axis_intervals(pool[second], gravity_axis)
            )
            if (
                _interval_overlap(first_perpendicular, second_perpendicular)
                < config.min_tower_overlap
            ):
                continue
            first_extent = first_gravity[1] - first_gravity[0]
            second_extent = second_gravity[1] - second_gravity[0]
            center_separation = abs(
                sum(first_gravity) / 2.0 - sum(second_gravity) / 2.0
            )
            if center_separation < (
                config.min_neighbor_center_separation_ratio
                * min(first_extent, second_extent)
            ):
                continue
            gap = max(
                0.0,
                max(first_gravity[0], second_gravity[0])
                - min(first_gravity[1], second_gravity[1]),
            )
            if gap > config.max_neighbor_gap_ratio * gravity_reference:
                continue
            neighbors[first].append(second)
            neighbors[second].append(first)

    visited = {source_index}
    queue = deque([source_index])
    while queue:
        current = queue.popleft()
        for neighbor in neighbors[current]:
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)
    # Three mutually adjacent colors are sufficient evidence for one observed
    # tower.  Larger components do not increase the score further.
    return min(1.0, max(0, len(visited) - 1) / 2.0)


def _hue_distance(first: float, second: float) -> float:
    difference = abs(first - second)
    return min(difference, 1.0 - difference)


def _semantic_hue_distance(
    component: _Component,
    semantic_color: str,
) -> float:
    color_index = _BASIC_COLOR_NAMES.index(semantic_color)
    return _hue_distance(
        component.mean_hue,
        float(_BASIC_COLOR_HUES[color_index]),
    )


def _family_candidate_options(
    *,
    spec: _ColoredSpec,
    components: Sequence[_Component],
    config: AdaptiveColorRegionConfig,
) -> List[_Component]:
    """Return pixel components eligible for one canonical family/color.

    Matte blocks retain strict nearest-prototype membership.  Bowl and drawer
    materials use a single global hue-distance tolerance; shape and family
    coherence still have to resolve the component uniquely.
    """

    if not spec.is_chromatic:
        return []
    if spec.family == "block":
        return [
            component
            for component in components
            if component.color == spec.color
        ]
    return [
        component
        for component in components
        if _semantic_hue_distance(component, spec.color)
        <= config.max_material_hue_distance
    ]


def _unique_components(
    components: Sequence[_Component],
) -> List[_Component]:
    return list(dict.fromkeys(components))


def _bowl_row_coherence(
    *,
    source: _Component,
    family_pool: Sequence[_Component],
    reference_width: float,
    reference_height: float,
    gravity_axis: GravityAxis,
    config: AdaptiveColorRegionConfig,
) -> float:
    """Score an unlabeled row of similarly scaled compact components."""

    source_gravity, source_perpendicular = _component_axis_intervals(
        source,
        gravity_axis,
    )
    source_gravity_center = sum(source_gravity) / 2.0
    source_perpendicular_center = sum(source_perpendicular) / 2.0
    neighbors = 0
    for component in _unique_components(family_pool):
        if component is source:
            continue
        if (
            _scale_distance(
                component,
                reference_width,
                reference_height,
            )
            > config.max_bowl_scale_log_distance
        ):
            continue
        gravity, perpendicular = _component_axis_intervals(
            component,
            gravity_axis,
        )
        gravity_extent = gravity[1] - gravity[0]
        source_gravity_extent = (
            source_gravity[1] - source_gravity[0]
        )
        if abs(sum(gravity) / 2.0 - source_gravity_center) > (
            config.max_row_center_offset_ratio
            * max(gravity_extent, source_gravity_extent)
        ):
            continue
        perpendicular_extent = perpendicular[1] - perpendicular[0]
        source_perpendicular_extent = (
            source_perpendicular[1] - source_perpendicular[0]
        )
        if abs(
            sum(perpendicular) / 2.0 - source_perpendicular_center
        ) < (
            config.min_row_center_separation_ratio
            * min(perpendicular_extent, source_perpendicular_extent)
        ):
            continue
        neighbors += 1
    # Three colored members establish the family row.  Further detections do
    # not make one individual assignment more certain.
    return min(1.0, neighbors / 2.0)


def _family_base_score(
    *,
    component: _Component,
    family: SemanticFamily,
    gravity_axis: GravityAxis,
    median_component_area: float,
) -> float:
    if family == "block":
        return component.unary_score

    aspect = max(component.width, 1) / max(component.height, 1)
    compactness = math.exp(-abs(math.log(aspect)))
    if family == "bowl":
        curved_fill = min(
            1.0,
            max(0.0, (1.0 - component.fill_ratio) / 0.50),
        )
        return (
            0.55 * component.unary_score
            + 0.15 * compactness
            + 0.20 * curved_fill
        )

    gravity, perpendicular = _component_axis_intervals(
        component,
        gravity_axis,
    )
    gravity_extent = max(1.0, gravity[1] - gravity[0])
    perpendicular_extent = max(1.0, perpendicular[1] - perpendicular[0])
    elongation = min(
        1.0,
        max(0.0, (perpendicular_extent / gravity_extent - 1.0) / 1.5),
    )
    relative_area = component.area / max(median_component_area, 1.0)
    size_score = min(
        1.0,
        max(0.0, math.log(max(relative_area, 1.0)) / math.log(8.0)),
    )
    return (
        0.20 * component.unary_score
        + 0.65 * elongation
        + 0.65 * size_score
    )


def _family_component_score(
    *,
    component: _Component,
    spec: _ColoredSpec,
    reference_width: float,
    reference_height: float,
    candidates: Mapping[str, Sequence[_Component]],
    family_pool: Sequence[_Component],
    median_component_area: float,
    gravity_axis: GravityAxis,
    config: AdaptiveColorRegionConfig,
) -> Tuple[float, float]:
    scale_distance = _scale_distance(
        component,
        reference_width,
        reference_height,
    )
    score = _family_base_score(
        component=component,
        family=spec.family,
        gravity_axis=gravity_axis,
        median_component_area=median_component_area,
    )
    if spec.family == "block":
        score -= config.scale_distance_weight * scale_distance
        score += config.stack_coherence_weight * _stack_coherence(
            source=component,
            candidates=candidates,
            reference_width=reference_width,
            reference_height=reference_height,
            gravity_axis=gravity_axis,
            config=config,
        )
    elif spec.family == "bowl":
        score -= 0.75 * config.scale_distance_weight * scale_distance
        score += (
            config.bowl_row_coherence_weight
            * _bowl_row_coherence(
                source=component,
                family_pool=family_pool,
                reference_width=reference_width,
                reference_height=reference_height,
                gravity_axis=gravity_axis,
                config=config,
            )
        )
    else:
        # A one-member drawer family has no cross-color scale reference.
        # Shape and relative image scale therefore dominate; when multiple
        # drawers are requested this gentle term still rewards consistency.
        score -= 0.15 * config.scale_distance_weight * scale_distance
    score -= (
        config.semantic_hue_distance_weight
        * _semantic_hue_distance(component, spec.color)
    )
    return score, scale_distance


def _family_reference(
    *,
    family: SemanticFamily,
    specs: Sequence[_ColoredSpec],
    options: Mapping[str, Sequence[_Component]],
    candidates: Mapping[str, Sequence[_Component]],
    median_component_area: float,
    gravity_axis: GravityAxis,
    config: AdaptiveColorRegionConfig,
) -> Optional[Tuple[float, float]]:
    """Estimate scale separately for one semantic family."""

    populated = [
        spec for spec in specs if options.get(spec.object_id)
    ]
    minimum = 1 if family == "drawer" else config.min_family_color_count
    if len({spec.color for spec in populated}) < minimum:
        return None
    family_pool = _unique_components(
        [
            component
            for spec in populated
            for component in options[spec.object_id]
        ]
    )
    best_score = -math.inf
    best_selection: Optional[List[_Component]] = None
    for seed in family_pool:
        ranked_by_spec: Dict[
            str,
            List[Tuple[float, float, float, _Component]],
        ] = {}
        for spec in populated:
            rows: List[Tuple[float, float, float, _Component]] = []
            for component in options[spec.object_id]:
                score, distance = _family_component_score(
                    component=component,
                    spec=spec,
                    reference_width=seed.width,
                    reference_height=seed.height,
                    candidates=candidates,
                    family_pool=family_pool,
                    median_component_area=median_component_area,
                    gravity_axis=gravity_axis,
                    config=config,
                )
                rows.append(
                    (
                        score,
                        distance,
                        _semantic_hue_distance(component, spec.color),
                        component,
                    )
                )
            rows.sort(
                key=lambda row: (
                    row[0],
                    row[3].area,
                    -row[3].y_min,
                    -row[3].x_min,
                ),
                reverse=True,
            )
            ranked_by_spec[spec.object_id] = rows

        # Exact-color, high-margin identities claim their component first.
        # This makes the family palette a one-to-one assignment without using
        # symbolic graph edges or scene slots.
        assignment_order = sorted(
            populated,
            key=lambda spec: (
                ranked_by_spec[spec.object_id][0][2],
                -(
                    ranked_by_spec[spec.object_id][0][0]
                    - (
                        ranked_by_spec[spec.object_id][1][0]
                        if len(ranked_by_spec[spec.object_id]) > 1
                        else -math.inf
                    )
                ),
                spec.object_id,
            ),
        )
        used: set[_Component] = set()
        selection: List[_Component] = []
        total = 0.0
        for spec in assignment_order:
            available = [
                row
                for row in ranked_by_spec[spec.object_id]
                if row[3] not in used
            ]
            if not available:
                selection = []
                break
            row = available[0]
            used.add(row[3])
            selection.append(row[3])
            total += row[0]
        if not selection:
            continue
        widths = np.asarray(
            [component.width for component in selection],
            dtype=np.float64,
        )
        heights = np.asarray(
            [component.height for component in selection],
            dtype=np.float64,
        )
        dispersion = float(
            np.median(np.abs(np.log(widths / np.median(widths))))
            + np.median(np.abs(np.log(heights / np.median(heights))))
        )
        total -= dispersion
        if total > best_score:
            best_score = total
            best_selection = selection
    if best_selection is None:
        return None
    return (
        float(np.median([component.width for component in best_selection])),
        float(np.median([component.height for component in best_selection])),
    )


def _normalized_box(
    component: _Component,
    *,
    width: int,
    height: int,
) -> NormalizedBox:
    return NormalizedBox(
        x_min=1000.0 * component.x_min / width,
        y_min=1000.0 * component.y_min / height,
        x_max=1000.0 * component.x_max / width,
        y_max=1000.0 * component.y_max / height,
    )


def _box_iou(first: NormalizedBox, second: NormalizedBox) -> float:
    overlap_width = max(
        0.0,
        min(first.x_max, second.x_max) - max(first.x_min, second.x_min),
    )
    overlap_height = max(
        0.0,
        min(first.y_max, second.y_max) - max(first.y_min, second.y_min),
    )
    intersection = overlap_width * overlap_height
    first_area = (
        (first.x_max - first.x_min) * (first.y_max - first.y_min)
    )
    second_area = (
        (second.x_max - second.x_min) * (second.y_max - second.y_min)
    )
    union = first_area + second_area - intersection
    return intersection / union if union > 0.0 else 0.0


def _component_iou(first: _Component, second: _Component) -> float:
    overlap_width = max(
        0,
        min(first.x_max, second.x_max) - max(first.x_min, second.x_min),
    )
    overlap_height = max(
        0,
        min(first.y_max, second.y_max) - max(first.y_min, second.y_min),
    )
    intersection = overlap_width * overlap_height
    first_area = first.width * first.height
    second_area = second.width * second.height
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _ambiguous_observation(
    object_id: str,
    *,
    reason: str,
) -> VisualEntityObservation:
    return VisualEntityObservation(
        object_id=object_id,
        status="AMBIGUOUS",
        confidence=0.0,
        visible_cues=[reason],
    )


def _perpendicular_interval(
    box: NormalizedBox,
    gravity_axis: GravityAxis,
) -> Tuple[float, float]:
    if gravity_axis in {"positive_y", "negative_y"}:
        return box.x_min, box.x_max
    return box.y_min, box.y_max


def _gravity_interval(
    box: NormalizedBox,
    gravity_axis: GravityAxis,
) -> Tuple[float, float]:
    if gravity_axis == "positive_y":
        return box.y_min, box.y_max
    if gravity_axis == "negative_y":
        return -box.y_max, -box.y_min
    if gravity_axis == "positive_x":
        return box.x_min, box.x_max
    return -box.x_max, -box.x_min


def _interval_overlap(
    first: Tuple[float, float],
    second: Tuple[float, float],
) -> float:
    overlap = max(0.0, min(first[1], second[1]) - max(first[0], second[0]))
    denominator = min(first[1] - first[0], second[1] - second[0])
    return overlap / denominator if denominator > 0.0 else 0.0


def infer_common_workspace_support(
    entities: Sequence[VisualEntityObservation],
    *,
    gravity_axis: GravityAxis,
    config: AdaptiveColorRegionConfig = DEFAULT_CONFIG,
) -> Optional[NormalizedSupportSegment]:
    """Infer a common workspace baseline from at least two visible towers.

    Tower membership and bottom boxes are inferred only from region geometry.
    No candidate support edge or symbolic initial-state relation is consumed.
    """

    boxes = [
        entity.bbox
        for entity in entities
        if entity.status in {"VISIBLE", "PARTIALLY_VISIBLE"}
        and entity.bbox is not None
    ]
    if len(boxes) < config.min_tower_size * config.min_tower_count:
        return None

    parents = list(range(len(boxes)))

    def find(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def union(first: int, second: int) -> None:
        first_root = find(first)
        second_root = find(second)
        if first_root != second_root:
            parents[second_root] = first_root

    for first in range(len(boxes)):
        for second in range(first + 1, len(boxes)):
            overlap = _interval_overlap(
                _perpendicular_interval(boxes[first], gravity_axis),
                _perpendicular_interval(boxes[second], gravity_axis),
            )
            if overlap >= config.min_tower_overlap:
                union(first, second)

    groups: Dict[int, List[NormalizedBox]] = {}
    for index, box in enumerate(boxes):
        groups.setdefault(find(index), []).append(box)
    tower_groups = [
        group
        for group in groups.values()
        if len(group) >= config.min_tower_size
    ]
    if (
        len(tower_groups) < config.min_tower_count
        or sum(map(len, tower_groups)) != len(boxes)
    ):
        return None

    bottoms: List[NormalizedBox] = []
    for group in tower_groups:
        bottoms.append(
            max(group, key=lambda box: _gravity_interval(box, gravity_axis)[1])
        )
    baselines = np.asarray(
        [_gravity_interval(box, gravity_axis)[1] for box in bottoms],
        dtype=np.float64,
    )
    extents = np.asarray(
        [
            _gravity_interval(box, gravity_axis)[1]
            - _gravity_interval(box, gravity_axis)[0]
            for box in boxes
        ],
        dtype=np.float64,
    )
    tolerance = config.baseline_tolerance_ratio * float(np.median(extents))
    if float(np.ptp(baselines)) > tolerance:
        return None

    baseline = float(np.median(baselines))
    perpendicular_min = min(
        _perpendicular_interval(box, gravity_axis)[0] for box in bottoms
    )
    perpendicular_max = max(
        _perpendicular_interval(box, gravity_axis)[1] for box in bottoms
    )
    if gravity_axis == "positive_y":
        return NormalizedSupportSegment(
            start=NormalizedPoint(x=perpendicular_min, y=baseline),
            end=NormalizedPoint(x=perpendicular_max, y=baseline),
        )
    if gravity_axis == "negative_y":
        image_y = -baseline
        return NormalizedSupportSegment(
            start=NormalizedPoint(x=perpendicular_min, y=image_y),
            end=NormalizedPoint(x=perpendicular_max, y=image_y),
        )
    if gravity_axis == "positive_x":
        return NormalizedSupportSegment(
            start=NormalizedPoint(x=baseline, y=perpendicular_min),
            end=NormalizedPoint(x=baseline, y=perpendicular_max),
        )
    image_x = -baseline
    return NormalizedSupportSegment(
        start=NormalizedPoint(x=image_x, y=perpendicular_min),
        end=NormalizedPoint(x=image_x, y=perpendicular_max),
    )


def propose_adaptive_color_regions(
    *,
    image: Union[str, Path, Image.Image],
    request: "VisualRegionRequest",
    config: AdaptiveColorRegionConfig = DEFAULT_CONFIG,
) -> AdaptiveColorRegionResult:
    """Localize canonical colored block, bowl, and drawer entities."""

    source = _load_image(image, request.image)
    proposal = _proposal_image(source, config.max_side)
    specs = _parse_colored_specs(request.entities)
    config_receipt = _config_sha256(config)
    if not specs:
        return AdaptiveColorRegionResult(
            schema_version="unidomain-adaptive-color-regions-v1",
            image=request.image,
            gravity_axis=request.gravity_axis,
            producer="numpy-pillow-adaptive-color-v1",
            config_sha256=config_receipt,
            status="ABSTAINED",
            entities=[],
            diagnostics=[],
            blockers=[
                "No entity matched the canonical "
                "(block|bowl|drawer)_<basic-color> roster under config "
                f"{config_receipt}."
            ],
        )

    chromatic_specs = [spec for spec in specs if spec.is_chromatic]
    candidates: Dict[str, List[_Component]] = {
        color: [] for color in _BASIC_COLOR_NAMES
    }
    achromatic_candidates: List[_Component] = []
    chromatic_failure_reason: Optional[str] = None
    if chromatic_specs:
        hsv = np.asarray(
            proposal.convert("HSV"),
            dtype=np.float64,
        ) / 255.0
        hue = hsv[..., 0]
        saturation = hsv[..., 1]
        saturation_range = float(
            np.percentile(saturation, 99)
            - np.percentile(saturation, 50)
        )
        otsu = _otsu_threshold(saturation)
        if (
            otsu is None
            or saturation_range < config.min_saturation_dynamic_range
        ):
            chromatic_failure_reason = (
                "Image lacks a stable image-adaptive chromatic foreground; "
                "color-only localization abstained."
            )
        else:
            saturation_cutoff = config.saturation_otsu_scale * otsu
            hue_distance = np.minimum(
                np.abs(hue[..., np.newaxis] - _BASIC_COLOR_HUES),
                1.0
                - np.abs(hue[..., np.newaxis] - _BASIC_COLOR_HUES),
            )
            hue_order = np.argsort(hue_distance, axis=-1)
            nearest = hue_order[..., 0]
            best_distance = np.take_along_axis(
                hue_distance,
                hue_order[..., :1],
                axis=-1,
            )[..., 0]
            second_distance = np.take_along_axis(
                hue_distance,
                hue_order[..., 1:2],
                axis=-1,
            )[..., 0]
            hue_margin = second_distance - best_distance
            chromatic = (
                (saturation > saturation_cutoff)
                & (hue_margin >= config.min_hue_margin)
            )
            for color_index, color in enumerate(_BASIC_COLOR_NAMES):
                candidates[color] = _connected_components(
                    mask=chromatic & (nearest == color_index),
                    color=color,
                    hue=hue,
                    saturation=saturation,
                    hue_margin=hue_margin,
                    saturation_cutoff=saturation_cutoff,
                    config=config,
                )
            lower_saturation_values = saturation[
                saturation <= saturation_cutoff
            ]
            lower_saturation_cutoff = _otsu_threshold(
                lower_saturation_values
            )
            if (
                lower_saturation_cutoff is not None
                and lower_saturation_cutoff < saturation_cutoff
            ):
                # A second image-adaptive split isolates pale material from
                # the near-neutral background.  It is never sufficient on
                # its own: family geometry below must leave exactly one
                # non-overlapping candidate.
                achromatic_candidates = _connected_components(
                    mask=(
                        (saturation > lower_saturation_cutoff)
                        & (saturation <= saturation_cutoff)
                    ),
                    color="achromatic",
                    hue=hue,
                    saturation=saturation,
                    hue_margin=np.ones_like(saturation),
                    saturation_cutoff=lower_saturation_cutoff,
                    config=config,
                )

    all_components = _unique_components(
        [
            component
            for color in _BASIC_COLOR_NAMES
            for component in candidates[color]
        ]
    )
    options: Dict[str, List[_Component]] = {
        spec.object_id: _family_candidate_options(
            spec=spec,
            components=all_components,
            config=config,
        )
        for spec in chromatic_specs
    }
    median_component_area = (
        float(np.median([component.area for component in all_components]))
        if all_components
        else 1.0
    )
    family_references: Dict[
        SemanticFamily,
        Optional[Tuple[float, float]],
    ] = {}
    family_pools: Dict[SemanticFamily, List[_Component]] = {}
    for family in ("block", "bowl", "drawer"):
        family_specs = [
            spec
            for spec in chromatic_specs
            if spec.family == family
        ]
        if not family_specs:
            continue
        family_pools[family] = _unique_components(
            [
                component
                for spec in family_specs
                for component in options[spec.object_id]
            ]
        )
        family_references[family] = _family_reference(
            family=family,
            specs=family_specs,
            options=options,
            candidates=candidates,
            median_component_area=median_component_area,
            gravity_axis=request.gravity_axis,
            config=config,
        )

    resolved: Dict[
        str,
        Tuple[_Component, float, float, float],
    ] = {}
    failed_assignments: Dict[
        str,
        Tuple[str, Optional[float], Optional[float]],
    ] = {}
    incomplete_family_components: Dict[str, _Component] = {}
    for family in ("block", "bowl", "drawer"):
        family_specs = [
            spec
            for spec in chromatic_specs
            if spec.family == family
            and options.get(spec.object_id)
        ]
        reference = family_references.get(family)
        if not family_specs or reference is None:
            continue
        reference_width, reference_height = reference
        ranked_by_spec: Dict[
            str,
            List[Tuple[float, float, float, _Component]],
        ] = {}
        for spec in family_specs:
            rows: List[Tuple[float, float, float, _Component]] = []
            for component in options[spec.object_id]:
                score, distance = _family_component_score(
                    component=component,
                    spec=spec,
                    reference_width=reference_width,
                    reference_height=reference_height,
                    candidates=candidates,
                    family_pool=family_pools[family],
                    median_component_area=median_component_area,
                    gravity_axis=request.gravity_axis,
                    config=config,
                )
                rows.append(
                    (
                        score,
                        distance,
                        _semantic_hue_distance(component, spec.color),
                        component,
                    )
                )
            rows.sort(
                key=lambda row: (
                    row[0],
                    row[3].area,
                    -row[3].y_min,
                    -row[3].x_min,
                ),
                reverse=True,
            )
            ranked_by_spec[spec.object_id] = rows

        assignment_order = sorted(
            family_specs,
            key=lambda spec: (
                ranked_by_spec[spec.object_id][0][2],
                -(
                    ranked_by_spec[spec.object_id][0][0]
                    - (
                        ranked_by_spec[spec.object_id][1][0]
                        if len(ranked_by_spec[spec.object_id]) > 1
                        else -math.inf
                    )
                ),
                spec.object_id,
            ),
        )
        used: set[_Component] = set()
        chosen: Dict[
            str,
            Tuple[float, float, float, _Component],
        ] = {}
        for spec in assignment_order:
            available = [
                row
                for row in ranked_by_spec[spec.object_id]
                if row[3] not in used
            ]
            if not available:
                failed_assignments[spec.object_id] = (
                    (
                        f"{spec.object_id} has no component left after "
                        f"one-to-one {family} family binding."
                    ),
                    None,
                    None,
                )
                continue
            chosen[spec.object_id] = available[0]
            component = available[0][3]
            used.add(component)

        for spec in assignment_order:
            choice = chosen.get(spec.object_id)
            if choice is None:
                continue
            best_score, best_scale_distance, _, component = choice
            # Components claimed by another semantic color are not valid
            # alternatives for this identity.  Unclaimed components remain
            # genuine competitors, so duplicate same-color objects still
            # produce a zero margin and fail closed.
            alternatives = [
                row
                for row in ranked_by_spec[spec.object_id]
                if row[3] is not component and row[3] not in used
            ]
            second_score = (
                alternatives[0][0] if alternatives else -math.inf
            )
            assignment_margin = (
                best_score - second_score
                if math.isfinite(second_score)
                else 1.0
            )
            max_scale_distance = (
                config.max_bowl_scale_log_distance
                if family in {"bowl", "drawer"}
                else config.max_scale_log_distance
            )
            component_gravity, _ = _component_axis_intervals(
                component,
                request.gravity_axis,
            )
            reference_gravity_extent = (
                reference_height
                if request.gravity_axis in {"positive_y", "negative_y"}
                else reference_width
            )
            gravity_extent_ratio = (
                (component_gravity[1] - component_gravity[0])
                / reference_gravity_extent
            )
            if (
                best_scale_distance > max_scale_distance
                or best_score < config.min_resolved_score
                or assignment_margin < config.min_assignment_margin
            ):
                failed_assignments[spec.object_id] = (
                    (
                        f"{spec.object_id} has no unique component at the "
                        f"independently estimated {family} scale and shape."
                    ),
                    max(0.0, assignment_margin),
                    best_score,
                )
                continue
            if (
                gravity_extent_ratio
                < config.min_family_gravity_extent_ratio
            ):
                incomplete_family_components[spec.object_id] = component
                failed_assignments[spec.object_id] = (
                    (
                        f"{spec.object_id} has a unique {family} color "
                        "component, but its gravity-axis extent is only "
                        f"{gravity_extent_ratio:.2f} of the family reference; "
                        "the full object bottom is not pixel-anchored."
                    ),
                    max(0.0, assignment_margin),
                    best_score,
                )
                continue
            resolved[spec.object_id] = (
                component,
                best_score,
                assignment_margin,
                best_scale_distance,
            )

    completed_achromatic: Dict[str, str] = {}
    achromatic_failure_reasons: Dict[str, str] = {}
    achromatic_bowls = [
        spec
        for spec in specs
        if spec.family == "bowl" and not spec.is_chromatic
    ]
    if len(achromatic_bowls) == 1:
        achromatic_spec = achromatic_bowls[0]
        if achromatic_spec.color == "white":
            reference = family_references.get("bowl")
            chromatic_bowls = [
                spec
                for spec in chromatic_specs
                if spec.family == "bowl"
            ]
            family_members = [
                (
                    spec,
                    resolved[spec.object_id][0]
                    if spec.object_id in resolved
                    else incomplete_family_components.get(spec.object_id),
                )
                for spec in chromatic_bowls
            ]
            family_members = [
                (spec, component)
                for spec, component in family_members
                if component is not None
            ]
            if (
                reference is not None
                and len({spec.color for spec, _ in family_members})
                >= config.min_family_color_count
            ):
                reference_width, reference_height = reference
                support_components = [
                    component
                    for _, component in family_members
                    if component is not None
                ]
                median_family_saturation = float(
                    np.median(
                        [
                            component.mean_saturation
                            for component in support_components
                        ]
                    )
                )
                family_gravity_centers = [
                    sum(
                        _component_axis_intervals(
                            component,
                            request.gravity_axis,
                        )[0]
                    )
                    / 2.0
                    for component in support_components
                ]
                family_gravity_center = float(
                    np.median(family_gravity_centers)
                )
                reference_gravity_extent = (
                    reference_height
                    if request.gravity_axis
                    in {"positive_y", "negative_y"}
                    else reference_width
                )
                occupied_components = _unique_components(
                    [
                        assignment[0]
                        for assignment in resolved.values()
                    ]
                    + list(incomplete_family_components.values())
                )
                qualified: List[
                    Tuple[_Component, float, float, float]
                ] = []
                for component in achromatic_candidates:
                    if component.touches_border:
                        continue
                    scale_distance = _scale_distance(
                        component,
                        reference_width,
                        reference_height,
                    )
                    if (
                        scale_distance
                        > config.max_achromatic_scale_log_distance
                    ):
                        continue
                    gravity, _ = _component_axis_intervals(
                        component,
                        request.gravity_axis,
                    )
                    gravity_extent = gravity[1] - gravity[0]
                    if (
                        gravity_extent / reference_gravity_extent
                        < config.min_family_gravity_extent_ratio
                    ):
                        continue
                    row_offset = (
                        abs(sum(gravity) / 2.0 - family_gravity_center)
                        / max(reference_gravity_extent, gravity_extent)
                    )
                    if (
                        row_offset
                        > config.max_achromatic_row_offset_ratio
                    ):
                        continue
                    saturation_ratio = (
                        component.mean_saturation
                        / median_family_saturation
                    )
                    if (
                        saturation_ratio
                        > config.max_achromatic_saturation_ratio
                    ):
                        continue
                    if any(
                        _component_iou(component, occupied)
                        > config.max_selected_box_iou
                        for occupied in occupied_components
                    ):
                        continue
                    coherence = _bowl_row_coherence(
                        source=component,
                        family_pool=[
                            *support_components,
                            component,
                        ],
                        reference_width=reference_width,
                        reference_height=reference_height,
                        gravity_axis=request.gravity_axis,
                        config=config,
                    )
                    if coherence < 1.0:
                        continue
                    qualified.append(
                        (
                            component,
                            scale_distance,
                            row_offset,
                            saturation_ratio,
                        )
                    )
                options[achromatic_spec.object_id] = [
                    component
                    for component, _, _, _ in qualified
                ]
                if len(qualified) == 1:
                    (
                        component,
                        scale_distance,
                        row_offset,
                        saturation_ratio,
                    ) = qualified[0]
                    score = (
                        1.0
                        - 0.25 * scale_distance
                        - 0.25 * saturation_ratio
                    )
                    resolved[achromatic_spec.object_id] = (
                        component,
                        score,
                        1.0,
                        scale_distance,
                    )
                    completed_achromatic[achromatic_spec.object_id] = (
                        "Exactly one unused nested-Otsu low-saturation "
                        "component completes the resolved bowl row "
                        f"(scale_log={scale_distance:.3f}, "
                        f"row_offset={row_offset:.3f}, "
                        f"saturation_ratio={saturation_ratio:.3f})."
                    )
                elif qualified:
                    achromatic_failure_reasons[
                        achromatic_spec.object_id
                    ] = (
                        "More than one unused low-saturation component "
                        "matches the resolved bowl family scale and row."
                    )
                else:
                    achromatic_failure_reasons[
                        achromatic_spec.object_id
                    ] = (
                        "No unique nested-Otsu low-saturation component "
                        "completes the resolved bowl family scale and row."
                    )
            else:
                achromatic_failure_reasons[achromatic_spec.object_id] = (
                    "Fewer than three uniquely bound chromatic bowl "
                    "components establish the family scale and row."
                )
    elif achromatic_bowls:
        reason = (
            "Multiple achromatic bowls are requested; family layout cannot "
            "bind their white/gray identities uniquely."
        )
        for spec in achromatic_bowls:
            achromatic_failure_reasons[spec.object_id] = reason

    observations: List[VisualEntityObservation] = []
    diagnostics: List[AdaptiveRegionDiagnostic] = []
    selected: Dict[str, Tuple[_Component, NormalizedBox, float, float]] = {}
    blockers: List[str] = []

    for spec in specs:
        spec_options = options.get(spec.object_id, [])
        completion_explanation = completed_achromatic.get(spec.object_id)
        if not spec.is_chromatic and completion_explanation is None:
            reason = (
                achromatic_failure_reasons.get(spec.object_id)
                or (
                    f"{spec.object_id} uses achromatic color {spec.color!r}; "
                    "the low-saturation image background prevents a unique "
                    "pixel anchor, so VLM visibility is overridden safely."
                )
            )
            observations.append(
                _ambiguous_observation(spec.object_id, reason=reason)
            )
            diagnostics.append(
                AdaptiveRegionDiagnostic(
                    object_id=spec.object_id,
                    semantic_family=spec.family,
                    semantic_color=spec.color,
                    status="AMBIGUOUS",
                    candidate_count=len(spec_options),
                    explanation=reason,
                )
            )
            blockers.append(reason)
            continue
        if not spec_options:
            reason = (
                chromatic_failure_reason
                or (
                    "No stable adaptive chromatic component within the "
                    f"canonical {spec.family}/{spec.color} model was found "
                    f"for {spec.object_id}."
                )
            )
            observations.append(
                _ambiguous_observation(spec.object_id, reason=reason)
            )
            diagnostics.append(
                AdaptiveRegionDiagnostic(
                    object_id=spec.object_id,
                    semantic_family=spec.family,
                    semantic_color=spec.color,
                    status="MISSING",
                    candidate_count=0,
                    explanation=reason,
                )
            )
            blockers.append(reason)
            continue
        reference = family_references.get(spec.family)
        if reference is None:
            reason = (
                f"Too few distinct colored components establish an "
                f"independent {spec.family} scale/shape model; "
                "localization abstained."
            )
            observations.append(
                _ambiguous_observation(spec.object_id, reason=reason)
            )
            diagnostics.append(
                AdaptiveRegionDiagnostic(
                    object_id=spec.object_id,
                    semantic_family=spec.family,
                    semantic_color=spec.color,
                    status="AMBIGUOUS",
                    candidate_count=len(spec_options),
                    explanation=reason,
                )
            )
            blockers.append(reason)
            continue
        failure = failed_assignments.get(spec.object_id)
        if failure is not None:
            reason, assignment_margin, best_score = failure
            observations.append(
                _ambiguous_observation(spec.object_id, reason=reason)
            )
            diagnostics.append(
                AdaptiveRegionDiagnostic(
                    object_id=spec.object_id,
                    semantic_family=spec.family,
                    semantic_color=spec.color,
                    status="AMBIGUOUS",
                    candidate_count=len(spec_options),
                    assignment_margin=assignment_margin,
                    selected_score=best_score,
                    explanation=reason,
                )
            )
            blockers.append(reason)
            continue
        assignment = resolved.get(spec.object_id)
        if assignment is None:
            reason = (
                f"{spec.object_id} could not be bound uniquely within its "
                f"{spec.family} family."
            )
            observations.append(
                _ambiguous_observation(spec.object_id, reason=reason)
            )
            diagnostics.append(
                AdaptiveRegionDiagnostic(
                    object_id=spec.object_id,
                    semantic_family=spec.family,
                    semantic_color=spec.color,
                    status="AMBIGUOUS",
                    candidate_count=len(spec_options),
                    explanation=reason,
                )
            )
            blockers.append(reason)
            continue
        (
            component,
            best_score,
            assignment_margin,
            _,
        ) = assignment
        box = _normalized_box(
            component,
            width=proposal.width,
            height=proposal.height,
        )
        selected[spec.object_id] = (
            component,
            box,
            best_score,
            assignment_margin,
        )
        observations.append(
            VisualEntityObservation(
                object_id=spec.object_id,
                status=(
                    "PARTIALLY_VISIBLE"
                    if component.touches_border
                    else "VISIBLE"
                ),
                region_source="mask_bbox",
                bbox=box,
                confidence=min(
                    0.99,
                    0.82 + 0.15 * math.tanh(assignment_margin),
                ),
                visible_cues=[
                    (
                        completion_explanation
                        or (
                            "Image-adaptive saturation separation and nearest "
                            f"basic-color evidence resolved {spec.color}."
                        )
                    ),
                    (
                        "The selected component agrees with the independently "
                        f"estimated {spec.family} scale, shape, and family "
                        "layout."
                    ),
                ],
            )
        )
        diagnostics.append(
            AdaptiveRegionDiagnostic(
                object_id=spec.object_id,
                semantic_family=spec.family,
                semantic_color=spec.color,
                status="RESOLVED",
                candidate_count=len(spec_options),
                assignment_margin=assignment_margin,
                selected_score=best_score,
                explanation=(
                    completion_explanation
                    or (
                        "Unique adaptive color component under the "
                        f"independent {spec.family} family model."
                    )
                ),
            )
        )

    # A color-only assignment must not resolve two symbolic objects to nearly
    # the same image region.  Replace both with explicit ambiguity.
    collisions: set[str] = set()
    selected_items = list(selected.items())
    for first_index, (first_id, (_, first_box, _, _)) in enumerate(
        selected_items
    ):
        for second_id, (_, second_box, _, _) in selected_items[
            first_index + 1 :
        ]:
            if _box_iou(first_box, second_box) > config.max_selected_box_iou:
                collisions.update({first_id, second_id})
    if collisions:
        for index, observation in enumerate(observations):
            if observation.object_id not in collisions:
                continue
            reason = (
                "Selected color components overlap too strongly for unique "
                "object identities."
            )
            observations[index] = _ambiguous_observation(
                observation.object_id,
                reason=reason,
            )
            previous = diagnostics[index]
            diagnostics[index] = AdaptiveRegionDiagnostic(
                object_id=previous.object_id,
                semantic_family=previous.semantic_family,
                semantic_color=previous.semantic_color,
                status="AMBIGUOUS",
                candidate_count=previous.candidate_count,
                assignment_margin=previous.assignment_margin,
                selected_score=previous.selected_score,
                explanation=reason,
            )
            blockers.append(reason)

    block_ids = {
        spec.object_id for spec in specs if spec.family == "block"
    }
    workspace_support = infer_common_workspace_support(
        [
            observation
            for observation in observations
            if observation.object_id in block_ids
        ],
        gravity_axis=request.gravity_axis,
        config=config,
    )
    resolved_count = sum(
        entity.status in {"VISIBLE", "PARTIALLY_VISIBLE"}
        for entity in observations
    )
    if observations and resolved_count == len(observations):
        status: Literal["RESOLVED", "PARTIAL", "ABSTAINED"] = "RESOLVED"
    elif observations:
        status = "PARTIAL"
    else:
        status = "ABSTAINED"
    return AdaptiveColorRegionResult(
        schema_version="unidomain-adaptive-color-regions-v1",
        image=request.image,
        gravity_axis=request.gravity_axis,
        producer="numpy-pillow-adaptive-color-v1",
        config_sha256=config_receipt,
        status=status,
        entities=observations,
        diagnostics=diagnostics,
        workspace_support=workspace_support,
        blockers=list(dict.fromkeys(blockers)),
    )


def merge_adaptive_color_observation(
    *,
    base: VisualGroundingObservation,
    adaptive: AdaptiveColorRegionResult,
    workspace_object_id: Optional[str] = None,
) -> VisualGroundingObservation:
    """Override anchored colored objects and retain unrelated VLM evidence."""

    if base.image != adaptive.image:
        raise ValueError("base and adaptive observations use different images")
    if base.gravity_axis != adaptive.gravity_axis:
        raise ValueError(
            "base and adaptive observations use different gravity axes"
        )
    replacements = {
        entity.object_id: entity for entity in adaptive.entities
    }
    merged: List[VisualEntityObservation] = []
    consumed: set[str] = set()
    for entity in base.entities:
        replacement = replacements.get(entity.object_id)
        if replacement is None:
            merged.append(entity)
        else:
            merged.append(replacement)
            consumed.add(entity.object_id)
    merged.extend(
        entity
        for entity in adaptive.entities
        if entity.object_id not in consumed
    )

    if workspace_object_id is not None:
        indexes = [
            index
            for index, entity in enumerate(merged)
            if entity.object_id == workspace_object_id
        ]
        if len(indexes) != 1:
            raise ValueError(
                "workspace_object_id must identify exactly one observation"
            )
        if adaptive.workspace_support is not None:
            index = indexes[0]
            workspace = merged[index]
            if workspace.status in {"VISIBLE", "PARTIALLY_VISIBLE"}:
                surfaces = list(workspace.support_surfaces)
                if adaptive.workspace_support not in surfaces:
                    surfaces.append(adaptive.workspace_support)
                merged[index] = workspace.model_copy(
                    update={"support_surfaces": surfaces}
                )

    return VisualGroundingObservation(
        schema_version="unidomain-visual-grounding-observation-v1",
        image=base.image,
        gravity_axis=base.gravity_axis,
        producer=(
            base.producer + "+numpy-pillow-adaptive-color-v1"
        ),
        entities=merged,
        floor_surfaces=list(base.floor_surfaces),
    )


__all__ = [
    "AdaptiveColorRegionConfig",
    "AdaptiveColorRegionResult",
    "AdaptiveRegionDiagnostic",
    "BASIC_COLOR_RGB",
    "DEFAULT_CONFIG",
    "infer_common_workspace_support",
    "is_adaptive_color_entity_id",
    "merge_adaptive_color_observation",
    "propose_adaptive_color_regions",
]
