"""Pixel-grounded certificates for action-critical physical relations.

The symbolic graph certificate proves that a candidate is internally
consistent.  This module asks a different question: are the candidate's
action-critical *initial* relations supported by regions in the exact task
image?

The implementation is deliberately detector-independent.  A VLM, a local
detector, or a future segmentation model may produce the region observation,
but only deterministic geometry produces the certificate.  Missing or
ambiguous region evidence is ``UNKNOWN`` rather than an implicit pass.

Coordinates are normalized to ``[0, 1000]``.  The physical-graph convention is
the same as :mod:`unidomain.online_repair.graph_certificate`:
``child -> direct physical parent``.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict, deque
from importlib import resources
from pathlib import Path
from typing import (
    Dict,
    Iterable,
    List,
    Literal,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from pydantic import Field, field_validator, model_validator

from unidomain.online_repair.contract import PhysicalSemanticContract
from unidomain.online_repair.graph_certificate import (
    FLOOR_ROOT,
    PhysicalGraphEdge,
    build_typed_physical_graph,
)
from unidomain.online_repair.schemas import PlanStep, ProblemView, StrictModel

VisualCertificateStatus = Literal[
    "PASS",
    "FAIL",
    "UNKNOWN",
    "NOT_APPLICABLE",
]
VisualClaimStatus = Literal["PASS", "FAIL", "UNKNOWN"]
VisualClaimKind = Literal[
    "object_identity",
    "direct_support",
    "inside",
    "held",
    "floor_support",
]
VisualObservationStatus = Literal[
    "VISIBLE",
    "PARTIALLY_VISIBLE",
    "NOT_VISIBLE",
    "AMBIGUOUS",
]
GravityAxis = Literal["positive_y", "negative_y", "positive_x", "negative_x"]
RegionSource = Literal["vlm_bbox", "detector_bbox", "mask_bbox"]


class VisualImageReceipt(StrictModel):
    """Identity of the normalized image consumed by the region producer."""

    sha256: str
    width: int = Field(gt=0)
    height: int = Field(gt=0)

    @field_validator("sha256")
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValueError("sha256 must be lowercase hexadecimal")
        return value


class NormalizedPoint(StrictModel):
    x: float = Field(ge=0.0, le=1000.0)
    y: float = Field(ge=0.0, le=1000.0)


class NormalizedBox(StrictModel):
    """Axis-aligned region in normalized image coordinates."""

    x_min: float = Field(ge=0.0, le=1000.0)
    y_min: float = Field(ge=0.0, le=1000.0)
    x_max: float = Field(ge=0.0, le=1000.0)
    y_max: float = Field(ge=0.0, le=1000.0)

    @model_validator(mode="after")
    def validate_extent(self) -> "NormalizedBox":
        if self.x_min >= self.x_max or self.y_min >= self.y_max:
            raise ValueError("normalized box must have positive width and height")
        return self


class NormalizedSupportSegment(StrictModel):
    """One visible contact surface, normally perpendicular to gravity."""

    start: NormalizedPoint
    end: NormalizedPoint

    @model_validator(mode="after")
    def validate_extent(self) -> "NormalizedSupportSegment":
        if self.start == self.end:
            raise ValueError("support segment endpoints must be distinct")
        return self


class VisualEntitySpec(StrictModel):
    object_id: str
    type_predicates: List[str] = Field(default_factory=list)
    is_fixture: bool = False
    is_stable_root: bool = False
    required_identity: bool = True
    can_directly_support: bool = False

    @field_validator("type_predicates")
    @classmethod
    def unique_types(cls, value: List[str]) -> List[str]:
        if len(value) != len(set(value)):
            raise ValueError("type_predicates must be unique")
        return value


class VisualGroundingClaim(StrictModel):
    """One identity or physical-relation claim requiring image evidence."""

    claim_id: str
    kind: VisualClaimKind
    subject: str
    target: Optional[str] = None
    predicate: Optional[str] = None
    provenance: Literal[
        "candidate_initial",
        "support_projection",
        "physical_review",
        "goal_review",
    ] = "candidate_initial"

    @model_validator(mode="after")
    def validate_shape(self) -> "VisualGroundingClaim":
        if self.kind == "object_identity":
            if self.target is not None or self.predicate is not None:
                raise ValueError("identity claims cannot have target or predicate")
            return self
        if self.predicate is None:
            raise ValueError("physical relation claims require a predicate")
        if self.kind == "floor_support":
            if self.target is not None:
                raise ValueError("floor support has no symbolic target")
        elif self.target is None:
            raise ValueError(f"{self.kind} claims require a target")
        return self


class VisualGroundingRequest(StrictModel):
    """Frozen, task-ID-free visual query derived from a candidate plan."""

    schema_version: Literal["unidomain-visual-grounding-request-v1"]
    applicability: Literal["REQUIRED", "NOT_APPLICABLE"]
    image: Optional[VisualImageReceipt] = None
    gravity_axis: Optional[GravityAxis] = None
    entities: List[VisualEntitySpec] = Field(default_factory=list)
    claims: List[VisualGroundingClaim] = Field(default_factory=list)
    reason: str

    @model_validator(mode="after")
    def validate_request(self) -> "VisualGroundingRequest":
        entity_ids = [entity.object_id for entity in self.entities]
        claim_ids = [claim.claim_id for claim in self.claims]
        if len(entity_ids) != len(set(entity_ids)):
            raise ValueError("request entity IDs must be unique")
        if len(claim_ids) != len(set(claim_ids)):
            raise ValueError("request claim IDs must be unique")
        if self.applicability == "NOT_APPLICABLE":
            if (
                self.image is not None
                or self.gravity_axis is not None
                or self.entities
                or self.claims
            ):
                raise ValueError(
                    "NOT_APPLICABLE requests cannot contain image work"
                )
            return self
        if self.image is None or self.gravity_axis is None:
            raise ValueError("REQUIRED requests need an image and gravity axis")
        if not self.entities or not self.claims:
            raise ValueError("REQUIRED requests need entities and claims")
        roster = set(entity_ids)
        for claim in self.claims:
            if claim.subject not in roster:
                raise ValueError(f"unknown claim subject: {claim.subject}")
            if claim.target is not None and claim.target not in roster:
                raise ValueError(f"unknown claim target: {claim.target}")
        return self


class VisualEntityObservation(StrictModel):
    """Pixel-region evidence for one requested symbolic entity."""

    object_id: str
    status: VisualObservationStatus
    region_source: Optional[RegionSource] = None
    bbox: Optional[NormalizedBox] = None
    support_surfaces: List[NormalizedSupportSegment] = Field(
        default_factory=list
    )
    confidence: float = Field(ge=0.0, le=1.0)
    visible_cues: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_region(self) -> "VisualEntityObservation":
        has_region = self.status in {"VISIBLE", "PARTIALLY_VISIBLE"}
        if has_region and (self.bbox is None or self.region_source is None):
            raise ValueError(
                "visible observations require a sourced pixel bounding box"
            )
        if not has_region and (
            self.bbox is not None
            or self.region_source is not None
            or self.support_surfaces
        ):
            raise ValueError(
                "not-visible or ambiguous observations cannot assert regions"
            )
        return self


class VisualGroundingObservation(StrictModel):
    """Region producer output tied to one exact normalized image."""

    schema_version: Literal["unidomain-visual-grounding-observation-v1"]
    image: VisualImageReceipt
    gravity_axis: GravityAxis
    producer: str
    entities: List[VisualEntityObservation]
    floor_surfaces: List[NormalizedSupportSegment] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_entities(self) -> "VisualGroundingObservation":
        entity_ids = [entity.object_id for entity in self.entities]
        if len(entity_ids) != len(set(entity_ids)):
            raise ValueError("observation entity IDs must be unique")
        return self


class VisualGroundingPolicy(StrictModel):
    """Frozen geometry thresholds, independent of benchmark task IDs."""

    schema_version: Literal["unidomain-visual-grounding-policy-v1"]
    policy_id: str
    min_identity_confidence: float = Field(ge=0.0, le=1.0)
    min_orthogonal_overlap: float = Field(gt=0.0, le=1.0)
    max_contact_gap: float = Field(ge=0.0, le=1000.0)
    max_surface_tilt: float = Field(ge=0.0, lt=90.0)
    min_surface_length_pixels: float = Field(default=8.0, gt=0.0)
    min_surface_length_normalized: float = Field(default=20.0, gt=0.0)
    min_surface_orthogonal_projection_pixels: float = Field(
        default=8.0,
        gt=0.0,
    )
    min_surface_orthogonal_projection_normalized: float = Field(
        default=20.0,
        gt=0.0,
    )
    direction_margin: float = Field(ge=0.0, le=1000.0)
    inside_center_margin: float = Field(ge=0.0, le=500.0)
    min_inside_subject_overlap: float = Field(gt=0.0, le=1.0)
    min_rack_subject_overlap: float = Field(gt=0.0, le=1.0)
    competitor_gap_margin: float = Field(ge=0.0, le=1000.0)


class VisualGroundingIssue(StrictModel):
    code: str
    verdict: Literal["FAIL", "UNKNOWN"]
    explanation: str
    claim_id: Optional[str] = None
    subjects: List[str] = Field(default_factory=list)
    measurements: Dict[str, float] = Field(default_factory=dict)


class VisualClaimResult(StrictModel):
    claim_id: str
    status: VisualClaimStatus
    issues: List[VisualGroundingIssue] = Field(default_factory=list)
    measurements: Dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_status(self) -> "VisualClaimResult":
        expected: VisualClaimStatus = "PASS"
        if any(issue.verdict == "FAIL" for issue in self.issues):
            expected = "FAIL"
        elif self.issues:
            expected = "UNKNOWN"
        if self.status != expected:
            raise ValueError(f"claim status must be {expected}")
        return self


class VisualGroundingCertificate(StrictModel):
    """Fourth acceptance certificate for repaired/non-passthrough plans."""

    schema_version: Literal[
        "unidomain-visual-grounding-certificate-v1",
        "unidomain-visual-grounding-certificate-v2",
    ]
    status: VisualCertificateStatus
    applicability: Literal["REQUIRED", "NOT_APPLICABLE"]
    policy_id: str
    request_sha256: str
    image_receipt: Optional[VisualImageReceipt] = None
    policy_sha256: str
    claim_ids: List[str] = Field(default_factory=list)
    checked_claim_count: int = Field(ge=0)
    claim_results: List[VisualClaimResult] = Field(default_factory=list)
    issues: List[VisualGroundingIssue] = Field(default_factory=list)
    relation_observation_semantic_sha256: Optional[str] = None
    relation_upgraded_claim_ids: List[str] = Field(default_factory=list)

    @field_validator("request_sha256", "policy_sha256")
    @classmethod
    def validate_binding_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValueError("binding SHA256 must be lowercase hexadecimal")
        return value

    @field_validator("relation_observation_semantic_sha256")
    @classmethod
    def validate_optional_relation_sha256(
        cls,
        value: Optional[str],
    ) -> Optional[str]:
        if value is not None and (
            len(value) != 64
            or any(
                character not in "0123456789abcdef"
                for character in value
            )
        ):
            raise ValueError(
                "relation observation SHA256 must be lowercase hexadecimal"
            )
        return value

    @model_validator(mode="after")
    def validate_status(self) -> "VisualGroundingCertificate":
        if len(self.claim_ids) != len(set(self.claim_ids)):
            raise ValueError("certificate claim IDs must be unique")
        result_ids = [result.claim_id for result in self.claim_results]
        if len(result_ids) != len(set(result_ids)):
            raise ValueError("certificate claim results must be unique")
        if self.applicability == "NOT_APPLICABLE":
            if (
                self.status != "NOT_APPLICABLE"
                or self.image_receipt is not None
                or self.claim_ids
                or self.checked_claim_count != 0
                or self.claim_results
                or self.issues
                or self.relation_observation_semantic_sha256 is not None
                or self.relation_upgraded_claim_ids
            ):
                raise ValueError("invalid NOT_APPLICABLE certificate")
            return self
        if len(self.relation_upgraded_claim_ids) != len(
            set(self.relation_upgraded_claim_ids)
        ):
            raise ValueError("relation-upgraded claim IDs must be unique")
        relation_bound = (
            self.relation_observation_semantic_sha256 is not None
            or bool(self.relation_upgraded_claim_ids)
        )
        if self.schema_version.endswith("-v1") and relation_bound:
            raise ValueError(
                "v1 certificates cannot contain relation-graph upgrades"
            )
        if self.schema_version.endswith("-v2") and (
            self.relation_observation_semantic_sha256 is None
            or not self.relation_upgraded_claim_ids
        ):
            raise ValueError(
                "v2 certificates require a relation observation and "
                "upgraded claim IDs"
            )
        if self.image_receipt is None:
            raise ValueError("REQUIRED certificates need an image receipt")
        if self.checked_claim_count == 0 or not self.claim_results:
            raise ValueError("REQUIRED certificates need checked claim results")
        if set(result_ids) != set(self.claim_ids):
            raise ValueError(
                "certificate claim results do not match frozen request claim IDs"
            )
        if not set(self.relation_upgraded_claim_ids).issubset(
            set(self.claim_ids)
        ):
            raise ValueError(
                "relation-upgraded claim IDs are outside the frozen request"
            )
        expected: VisualCertificateStatus = "PASS"
        statuses = [result.status for result in self.claim_results]
        verdicts = [issue.verdict for issue in self.issues]
        if "FAIL" in statuses or "FAIL" in verdicts:
            expected = "FAIL"
        elif "UNKNOWN" in statuses or "UNKNOWN" in verdicts:
            expected = "UNKNOWN"
        if self.status != expected:
            raise ValueError(f"certificate status must be {expected}")
        if self.checked_claim_count != len(self.claim_results):
            raise ValueError("checked_claim_count disagrees with claim results")
        if self.checked_claim_count != len(self.claim_ids):
            raise ValueError("checked_claim_count disagrees with claim IDs")
        for result in self.claim_results:
            if any(
                issue.claim_id not in {None, result.claim_id}
                for issue in result.issues
            ):
                raise ValueError(
                    "claim-result issue is bound to a different claim ID"
                )
        if any(
            issue.claim_id is not None
            and issue.claim_id not in set(self.claim_ids)
            for issue in self.issues
        ):
            raise ValueError("certificate issue references an unknown claim ID")
        return self

    def is_bound_to(
        self,
        *,
        request: VisualGroundingRequest,
        policy: VisualGroundingPolicy,
    ) -> bool:
        """Verify this artifact against the exact request and policy models."""

        request_claim_ids = [claim.claim_id for claim in request.claims]
        return (
            self.applicability == request.applicability
            and self.request_sha256 == _semantic_sha256(request)
            and self.image_receipt == request.image
            and self.policy_id == policy.policy_id
            and self.policy_sha256 == _semantic_sha256(policy)
            and len(self.claim_ids) == len(request_claim_ids)
            and set(self.claim_ids) == set(request_claim_ids)
        )

    def is_bound_to_relation_observation(
        self,
        observation: StrictModel,
    ) -> bool:
        """Verify the exact relation observation used by a v2 certificate."""

        return (
            self.schema_version
            == "unidomain-visual-grounding-certificate-v2"
            and self.relation_observation_semantic_sha256
            == _semantic_sha256(observation)
        )


def _semantic_sha256(value: StrictModel) -> str:
    """Hash one strict model's canonical semantic JSON representation."""

    content = json.dumps(
        value.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(content).hexdigest()


def image_receipt(path: Path) -> VisualImageReceipt:
    """Hash an already normalized image without changing it."""

    from PIL import Image

    content = path.read_bytes()
    with Image.open(path) as image:
        width, height = image.size
    return VisualImageReceipt(
        sha256=hashlib.sha256(content).hexdigest(),
        width=width,
        height=height,
    )


def load_visual_grounding_policy(
    path: Optional[Union[str, Path]] = None,
) -> VisualGroundingPolicy:
    """Load the packaged frozen policy or an explicit policy artifact."""

    if path is None:
        content = resources.files("unidomain.online_repair").joinpath(
            "visual_grounding_policy_v1.json"
        ).read_text(encoding="utf-8")
    else:
        content = (
            Path(path)
            .expanduser()
            .resolve()
            .read_text(encoding="utf-8")
        )
    return VisualGroundingPolicy.model_validate_json(content)


def not_applicable_visual_request(
    *,
    reason: str = "verified byte-exact passthrough",
) -> VisualGroundingRequest:
    """Create an explicit zero-image, zero-call passthrough request."""

    return VisualGroundingRequest(
        schema_version="unidomain-visual-grounding-request-v1",
        applicability="NOT_APPLICABLE",
        reason=reason,
    )


def _object_types(
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> Dict[str, Set[str]]:
    result: Dict[str, Set[str]] = {
        object_id: set() for object_id in problem.objects
    }
    for atom in problem.init:
        if (
            not atom.negated
            and len(atom.arguments) == 1
            and atom.arguments[0] in result
            and atom.predicate in contract.known_type_predicates
        ):
            result[atom.arguments[0]].add(atom.predicate)
    return result


def _action_critical_edges(
    *,
    problem: ProblemView,
    plan: Sequence[PlanStep],
    contract: PhysicalSemanticContract,
) -> Tuple[List[PhysicalGraphEdge], Dict[str, Set[str]], Set[str]]:
    """Select the physical component around movable plan/goal arguments.

    Stable roots stop graph expansion.  This is important because seeding the
    table argument from every pick action would otherwise pull every unrelated
    tabletop object into the visual request.
    """

    snapshot = build_typed_physical_graph(problem, contract)
    types = _object_types(problem, contract)
    stable_types = set(contract.stable_root_type_predicates)
    stable_objects = {
        object_id
        for object_id, object_types in types.items()
        if object_types.intersection(stable_types)
    }
    robot_like = {
        atom.arguments[0]
        for atom in problem.init
        if (
            not atom.negated
            and atom.predicate == "hand_free"
            and len(atom.arguments) == 1
        )
    }
    for edge in snapshot.edges:
        if edge.mode == "held" and edge.parent != FLOOR_ROOT:
            robot_like.add(edge.parent)
    objects = set(problem.objects)
    seeds = {
        argument
        for step in plan
        for argument in step.arguments
        if (
            argument in objects
            and argument not in robot_like
        )
    }
    seeds.update(
        argument
        for atom in problem.goal
        for argument in atom.arguments
        if (
            argument in objects
            and argument not in robot_like
        )
    )

    by_child: Dict[str, List[PhysicalGraphEdge]] = defaultdict(list)
    by_parent: Dict[str, List[PhysicalGraphEdge]] = defaultdict(list)
    for edge in snapshot.edges:
        by_child[edge.child].append(edge)
        if edge.parent != FLOOR_ROOT:
            by_parent[edge.parent].append(edge)

    relevant = set(seeds)
    queue = deque(sorted(seeds.difference(stable_objects)))
    selected: List[PhysicalGraphEdge] = []
    selected_keys: Set[Tuple[str, str, str]] = set()
    while queue:
        current = queue.popleft()
        candidates = [*by_child.get(current, []), *by_parent.get(current, [])]
        for edge in candidates:
            if edge.child in stable_objects:
                continue
            key = (edge.child, edge.parent, edge.predicate)
            if key not in selected_keys:
                selected.append(edge)
                selected_keys.add(key)
            for neighbour in (edge.child, edge.parent):
                if (
                    neighbour != FLOOR_ROOT
                    and neighbour not in relevant
                ):
                    relevant.add(neighbour)
                    if neighbour not in stable_objects:
                        queue.append(neighbour)
    return selected, types, seeds


def build_visual_grounding_request(
    *,
    problem: ProblemView,
    plan: Sequence[PlanStep],
    contract: PhysicalSemanticContract,
    image: VisualImageReceipt,
    gravity_axis: GravityAxis = "positive_y",
) -> VisualGroundingRequest:
    """Extract identity and direct-location claims without using a task ID."""

    edges, object_types, seeds = _action_critical_edges(
        problem=problem,
        plan=plan,
        contract=contract,
    )
    # Always expose every typed fixture in the candidate roster, even when a
    # candidate edge omits it.  This prevents a wrong on_table edge from hiding
    # an already-declared competing rack simply by leaving rack out of the plan.
    required_entity_ids = set(seeds)
    for edge in edges:
        required_entity_ids.add(edge.child)
        if edge.parent != FLOOR_ROOT:
            required_entity_ids.add(edge.parent)
    fixture_types = set(contract.fixture_type_predicates)
    direct_support_target_types = {
        target_type
        for rule in contract.location_predicates.values()
        if rule.mode == "direct_support"
        for target_type in rule.allowed_target_types
    }
    generic_support_exclusions = set(
        contract.generic_stack_excluded_target_types
    )
    entity_ids = set(required_entity_ids)
    entity_ids.update(
        object_id
        for object_id, types in object_types.items()
        if types.intersection(fixture_types)
    )
    entities = [
        VisualEntitySpec(
            object_id=object_id,
            type_predicates=sorted(object_types.get(object_id, set())),
            is_fixture=bool(
                object_types.get(object_id, set()).intersection(
                    contract.fixture_type_predicates
                )
            ),
            is_stable_root=bool(
                object_types.get(object_id, set()).intersection(
                    contract.stable_root_type_predicates
                )
            ),
            required_identity=object_id in required_entity_ids,
            can_directly_support=bool(
                object_types.get(object_id, set()).intersection(
                    direct_support_target_types
                )
                or (
                    object_types.get(object_id, set())
                    and not object_types.get(object_id, set()).intersection(
                        generic_support_exclusions
                    )
                )
            ),
        )
        for object_id in sorted(entity_ids)
    ]
    claims = [
        VisualGroundingClaim(
            claim_id=f"identity:{object_id}",
            kind="object_identity",
            subject=object_id,
        )
        for object_id in sorted(required_entity_ids)
    ]
    for edge in sorted(
        edges,
        key=lambda item: (item.child, item.parent, item.predicate),
    ):
        kind: VisualClaimKind
        target: Optional[str] = edge.parent
        if edge.parent == FLOOR_ROOT:
            kind = "floor_support"
            target = None
        elif edge.mode == "inside":
            kind = "inside"
        elif edge.mode == "held":
            kind = "held"
        else:
            kind = "direct_support"
        claims.append(
            VisualGroundingClaim(
                claim_id=(
                    f"relation:{edge.predicate}:{edge.child}:{edge.parent}"
                ),
                kind=kind,
                subject=edge.child,
                target=target,
                predicate=edge.predicate,
            )
        )
    if not claims:
        raise ValueError(
            "candidate has no action/goal entity that can be visually grounded"
        )
    return VisualGroundingRequest(
        schema_version="unidomain-visual-grounding-request-v1",
        applicability="REQUIRED",
        image=image,
        gravity_axis=gravity_axis,
        entities=entities,
        claims=claims,
        reason=(
            "non-passthrough candidate requires pixel evidence for "
            "action-critical initial relations"
        ),
    )


def _axis_vectors(axis: GravityAxis) -> Tuple[Tuple[float, float], ...]:
    gravity = {
        "positive_y": (0.0, 1.0),
        "negative_y": (0.0, -1.0),
        "positive_x": (1.0, 0.0),
        "negative_x": (-1.0, 0.0),
    }[axis]
    perpendicular = (-gravity[1], gravity[0])
    return gravity, perpendicular


def _project_point(
    point: Tuple[float, float],
    axis: Tuple[float, float],
) -> float:
    return point[0] * axis[0] + point[1] * axis[1]


def _box_interval(
    box: NormalizedBox,
    axis: Tuple[float, float],
) -> Tuple[float, float]:
    values = [
        _project_point(point, axis)
        for point in (
            (box.x_min, box.y_min),
            (box.x_min, box.y_max),
            (box.x_max, box.y_min),
            (box.x_max, box.y_max),
        )
    ]
    return min(values), max(values)


def _segment_intervals(
    segment: NormalizedSupportSegment,
    gravity: Tuple[float, float],
    perpendicular: Tuple[float, float],
) -> Tuple[Tuple[float, float], Tuple[float, float]]:
    points = (
        (segment.start.x, segment.start.y),
        (segment.end.x, segment.end.y),
    )
    gravity_values = [_project_point(point, gravity) for point in points]
    perpendicular_values = [
        _project_point(point, perpendicular) for point in points
    ]
    return (
        (min(gravity_values), max(gravity_values)),
        (min(perpendicular_values), max(perpendicular_values)),
    )


def _support_segment_geometry(
    *,
    segment: NormalizedSupportSegment,
    image: VisualImageReceipt,
    gravity: Tuple[float, float],
    perpendicular: Tuple[float, float],
) -> Dict[str, float]:
    """Measure a normalized segment in both normalized and source-pixel space.

    Normalized x/y coordinates independently span ``[0, 1000]``.  Angles
    measured directly in that square are therefore wrong for non-square images.
    Restoring the source aspect ratio before measuring tilt prevents a short,
    almost vertical annotation from masquerading as a horizontal support.
    """

    delta_normalized = (
        segment.end.x - segment.start.x,
        segment.end.y - segment.start.y,
    )
    delta_pixels = (
        delta_normalized[0] * image.width / 1000.0,
        delta_normalized[1] * image.height / 1000.0,
    )
    length_normalized = math.hypot(*delta_normalized)
    length_pixels = math.hypot(*delta_pixels)
    gravity_projection_pixels = abs(
        _project_point(delta_pixels, gravity)
    )
    perpendicular_projection_pixels = abs(
        _project_point(delta_pixels, perpendicular)
    )
    perpendicular_projection_normalized = abs(
        _project_point(delta_normalized, perpendicular)
    )
    tilt_degrees = math.degrees(
        math.atan2(
            gravity_projection_pixels,
            perpendicular_projection_pixels,
        )
    )
    return {
        "surface_length_pixels": length_pixels,
        "surface_length_normalized": length_normalized,
        "surface_orthogonal_projection_pixels": (
            perpendicular_projection_pixels
        ),
        "surface_orthogonal_projection_normalized": (
            perpendicular_projection_normalized
        ),
        "surface_tilt_degrees": tilt_degrees,
    }


def _support_segment_is_usable(
    *,
    segment: NormalizedSupportSegment,
    image: VisualImageReceipt,
    gravity: Tuple[float, float],
    perpendicular: Tuple[float, float],
    policy: VisualGroundingPolicy,
) -> bool:
    measurements = _support_segment_geometry(
        segment=segment,
        image=image,
        gravity=gravity,
        perpendicular=perpendicular,
    )
    return (
        measurements["surface_length_pixels"]
        >= policy.min_surface_length_pixels
        and measurements["surface_length_normalized"]
        >= policy.min_surface_length_normalized
        and measurements["surface_orthogonal_projection_pixels"]
        >= policy.min_surface_orthogonal_projection_pixels
        and measurements["surface_orthogonal_projection_normalized"]
        >= policy.min_surface_orthogonal_projection_normalized
        and measurements["surface_tilt_degrees"]
        <= policy.max_surface_tilt
    )


def _first_interval_coverage(
    first: Tuple[float, float],
    second: Tuple[float, float],
) -> float:
    """Fraction of the first interval covered by the second interval."""

    overlap = max(0.0, min(first[1], second[1]) - max(first[0], second[0]))
    denominator = first[1] - first[0]
    return 0.0 if denominator <= 0.0 else overlap / denominator


def _issue(
    *,
    code: str,
    verdict: Literal["FAIL", "UNKNOWN"],
    explanation: str,
    claim_id: Optional[str] = None,
    subjects: Iterable[str] = (),
    measurements: Optional[Dict[str, float]] = None,
) -> VisualGroundingIssue:
    return VisualGroundingIssue(
        code=code,
        verdict=verdict,
        explanation=explanation,
        claim_id=claim_id,
        subjects=list(subjects),
        measurements={} if measurements is None else measurements,
    )


def _result(
    claim: VisualGroundingClaim,
    issues: Sequence[VisualGroundingIssue],
    measurements: Optional[Dict[str, float]] = None,
) -> VisualClaimResult:
    status: VisualClaimStatus = "PASS"
    if any(issue.verdict == "FAIL" for issue in issues):
        status = "FAIL"
    elif issues:
        status = "UNKNOWN"
    return VisualClaimResult(
        claim_id=claim.claim_id,
        status=status,
        issues=list(issues),
        measurements={} if measurements is None else measurements,
    )


def _identity_issues(
    *,
    claim: VisualGroundingClaim,
    observation: Optional[VisualEntityObservation],
    policy: VisualGroundingPolicy,
) -> List[VisualGroundingIssue]:
    if observation is None:
        return [
            _issue(
                code="missing_entity_observation",
                verdict="UNKNOWN",
                explanation="No pixel-region observation was supplied.",
                claim_id=claim.claim_id,
                subjects=[claim.subject],
            )
        ]
    if observation.status == "NOT_VISIBLE":
        return [
            _issue(
                code="entity_not_visible",
                verdict="UNKNOWN",
                explanation=(
                    "An occluded entity cannot be certified from this image."
                ),
                claim_id=claim.claim_id,
                subjects=[claim.subject],
            )
        ]
    if observation.status == "AMBIGUOUS":
        return [
            _issue(
                code="entity_identity_ambiguous",
                verdict="UNKNOWN",
                explanation=(
                    "The region producer could not bind one unique region "
                    "to the symbolic entity."
                ),
                claim_id=claim.claim_id,
                subjects=[claim.subject],
            )
        ]
    if observation.bbox is None or observation.region_source is None:
        return [
            _issue(
                code="missing_pixel_region",
                verdict="UNKNOWN",
                explanation=(
                    "Textual confidence is not a substitute for a pixel region."
                ),
                claim_id=claim.claim_id,
                subjects=[claim.subject],
            )
        ]
    if observation.confidence < policy.min_identity_confidence:
        return [
            _issue(
                code="identity_confidence_below_policy",
                verdict="UNKNOWN",
                explanation="Entity-to-region identity is below the frozen policy.",
                claim_id=claim.claim_id,
                subjects=[claim.subject],
                measurements={
                    "confidence": observation.confidence,
                    "minimum": policy.min_identity_confidence,
                },
            )
        ]
    return []


def _surface_candidates(
    *,
    target: VisualEntityObservation,
    target_is_fixture: bool,
    image: VisualImageReceipt,
    gravity: Tuple[float, float],
    perpendicular: Tuple[float, float],
    policy: VisualGroundingPolicy,
) -> Tuple[List[Tuple[float, Tuple[float, float]]], List[VisualGroundingIssue]]:
    surfaces: List[Tuple[float, Tuple[float, float]]] = []
    issues: List[VisualGroundingIssue] = []
    if target_is_fixture:
        if not target.support_surfaces:
            issues.append(
                _issue(
                    code="fixture_support_surface_missing",
                    verdict="UNKNOWN",
                    explanation=(
                        "A broad fixture bbox does not identify the table top "
                        "or rack shelf that directly supports the object."
                    ),
                    subjects=[target.object_id],
                )
            )
            return surfaces, issues
        for segment in target.support_surfaces:
            if target.bbox is not None and not all(
                (
                    target.bbox.x_min <= point.x <= target.bbox.x_max
                    and target.bbox.y_min <= point.y <= target.bbox.y_max
                )
                for point in (segment.start, segment.end)
            ):
                continue
            gravity_interval, perpendicular_interval = _segment_intervals(
                segment,
                gravity,
                perpendicular,
            )
            if _support_segment_is_usable(
                segment=segment,
                image=image,
                gravity=gravity,
                perpendicular=perpendicular,
                policy=policy,
            ):
                surfaces.append(
                    (
                        sum(gravity_interval) / 2.0,
                        perpendicular_interval,
                    )
                )
        if not surfaces:
            issues.append(
                _issue(
                    code="fixture_support_surface_unusable",
                    verdict="UNKNOWN",
                    explanation=(
                        "No supplied fixture surface has enough visible length "
                        "and orthogonal projection at a safe angle to gravity."
                    ),
                    subjects=[target.object_id],
                )
            )
        return surfaces, issues
    if target.bbox is None:
        return surfaces, issues
    target_gravity = _box_interval(target.bbox, gravity)
    target_perpendicular = _box_interval(target.bbox, perpendicular)
    surfaces.append((target_gravity[0], target_perpendicular))
    return surfaces, issues


def _competing_parent_issues(
    *,
    claim: VisualGroundingClaim,
    child: VisualEntityObservation,
    observations: Dict[str, VisualEntityObservation],
    fixture_entities: Set[str],
    rack_entities: Set[str],
    support_context_entities: Set[str],
    image: VisualImageReceipt,
    gravity: Tuple[float, float],
    perpendicular: Tuple[float, float],
    claimed_gap: float,
    policy: VisualGroundingPolicy,
) -> List[VisualGroundingIssue]:
    """Look for a closer or equally plausible direct parent in the roster."""

    assert child.bbox is not None
    child_g = _box_interval(child.bbox, gravity)
    child_p = _box_interval(child.bbox, perpendicular)
    child_center_g = sum(child_g) / 2.0
    issues: List[VisualGroundingIssue] = []
    for object_id in sorted(
        support_context_entities.difference(
            {claim.subject, claim.target or ""}
        )
    ):
        candidate = observations.get(object_id)
        if candidate is None or candidate.status in {
            "AMBIGUOUS",
            "NOT_VISIBLE",
        }:
            issues.append(
                _issue(
                    code="competing_support_context_unlocalized",
                    verdict="UNKNOWN",
                    explanation=(
                        "A declared support-capable fixture could not be "
                        "localized, so direct-parent exclusivity is unproved."
                    ),
                    claim_id=claim.claim_id,
                    subjects=[
                        claim.subject,
                        claim.target or "",
                        object_id,
                    ],
                )
            )
    for object_id, candidate in observations.items():
        if object_id in {claim.subject, claim.target}:
            continue
        if (
            candidate.status not in {"VISIBLE", "PARTIALLY_VISIBLE"}
            or candidate.bbox is None
            or candidate.confidence < policy.min_identity_confidence
        ):
            continue

        candidate_g = _box_interval(candidate.bbox, gravity)
        candidate_p = _box_interval(candidate.bbox, perpendicular)
        if object_id in fixture_entities:
            if object_id not in support_context_entities:
                continue
            # A visible rack overlapping the subject is an unresolved depth
            # competitor even when a flat contact line is unavailable.
            overlap_g = max(
                0.0,
                min(child_g[1], candidate_g[1])
                - max(child_g[0], candidate_g[0]),
            )
            overlap_p = max(
                0.0,
                min(child_p[1], candidate_p[1])
                - max(child_p[0], candidate_p[0]),
            )
            child_area = (
                (child_g[1] - child_g[0])
                * (child_p[1] - child_p[0])
            )
            overlap_fraction = (
                0.0
                if child_area <= 0.0
                else overlap_g * overlap_p / child_area
            )
            child_center_p = sum(child_p) / 2.0
            if (
                object_id in rack_entities
                and candidate_p[0] <= child_center_p <= candidate_p[1]
                and overlap_fraction >= policy.min_rack_subject_overlap
            ):
                issues.append(
                    _issue(
                        code="competing_rack_membership_unresolved",
                        verdict="UNKNOWN",
                        explanation=(
                            "A visible rack is a plausible competing parent; "
                            "2D evidence cannot prove the candidate's direct "
                            "parent is exclusive."
                        ),
                        claim_id=claim.claim_id,
                        subjects=[
                            claim.subject,
                            claim.target or "",
                            object_id,
                        ],
                        measurements={
                            "competing_rack_overlap": overlap_fraction
                        },
                    )
                )
                continue
            surfaces, _ = _surface_candidates(
                target=candidate,
                target_is_fixture=True,
                image=image,
                gravity=gravity,
                perpendicular=perpendicular,
                policy=policy,
            )
        else:
            surfaces = [(candidate_g[0], candidate_p)]

        for surface_coordinate, surface_interval in surfaces:
            coverage = _first_interval_coverage(child_p, surface_interval)
            gap = abs(surface_coordinate - child_g[1])
            direction_delta = surface_coordinate - child_center_g
            if (
                coverage < policy.min_orthogonal_overlap
                or gap > policy.max_contact_gap
                or direction_delta <= policy.direction_margin
            ):
                continue
            measurements = {
                "claimed_contact_gap": claimed_gap,
                "competing_contact_gap": gap,
                "competing_contact_coverage": coverage,
            }
            if gap + policy.competitor_gap_margin < claimed_gap:
                issues.append(
                    _issue(
                        code="closer_competing_physical_parent",
                        verdict="FAIL",
                        explanation=(
                            "Another localized entity provides a visibly "
                            "closer direct support than the claimed parent."
                        ),
                        claim_id=claim.claim_id,
                        subjects=[
                            claim.subject,
                            claim.target or "",
                            object_id,
                        ],
                        measurements=measurements,
                    )
                )
            else:
                issues.append(
                    _issue(
                        code="nonexclusive_physical_parent",
                        verdict="UNKNOWN",
                        explanation=(
                            "More than one localized entity is geometrically "
                            "consistent with direct support."
                        ),
                        claim_id=claim.claim_id,
                        subjects=[
                            claim.subject,
                            claim.target or "",
                            object_id,
                        ],
                        measurements=measurements,
                    )
                )
    return issues


def _direct_support_result(
    *,
    claim: VisualGroundingClaim,
    observations: Dict[str, VisualEntityObservation],
    fixture_entities: Set[str],
    rack_entities: Set[str],
    support_context_entities: Set[str],
    image: VisualImageReceipt,
    gravity: Tuple[float, float],
    perpendicular: Tuple[float, float],
    policy: VisualGroundingPolicy,
) -> VisualClaimResult:
    child = observations.get(claim.subject)
    parent = observations.get(claim.target or "")
    identity_issues = [
        *_identity_issues(
            claim=VisualGroundingClaim(
                claim_id=claim.claim_id,
                kind="object_identity",
                subject=claim.subject,
            ),
            observation=child,
            policy=policy,
        ),
        *_identity_issues(
            claim=VisualGroundingClaim(
                claim_id=claim.claim_id,
                kind="object_identity",
                subject=claim.target or "",
            ),
            observation=parent,
            policy=policy,
        ),
    ]
    if identity_issues:
        return _result(claim, identity_issues)
    assert child is not None and child.bbox is not None
    assert parent is not None and parent.bbox is not None
    if (
        child.status == "PARTIALLY_VISIBLE"
        or parent.status == "PARTIALLY_VISIBLE"
    ):
        return _result(
            claim,
            [
                _issue(
                    code="contact_extent_incomplete",
                    verdict="UNKNOWN",
                    explanation=(
                        "Direct contact cannot be proved when the subject or "
                        "support extent is clipped or occluded."
                    ),
                    claim_id=claim.claim_id,
                    subjects=[claim.subject, claim.target or ""],
                )
            ],
        )

    child_gravity = _box_interval(child.bbox, gravity)
    child_perpendicular = _box_interval(child.bbox, perpendicular)
    parent_gravity = _box_interval(parent.bbox, gravity)
    child_center = sum(child_gravity) / 2.0
    parent_center = sum(parent_gravity) / 2.0
    target_is_fixture = (claim.target or "") in fixture_entities
    surfaces, surface_issues = _surface_candidates(
        target=parent,
        target_is_fixture=target_is_fixture,
        image=image,
        gravity=gravity,
        perpendicular=perpendicular,
        policy=policy,
    )
    if surface_issues:
        return _result(
            claim,
            [
                issue.model_copy(
                    update={
                        "claim_id": claim.claim_id,
                        "subjects": [claim.subject, claim.target or ""],
                    }
                )
                for issue in surface_issues
            ],
        )

    candidates = []
    for surface_coordinate, surface_interval in surfaces:
        overlap = _first_interval_coverage(
            child_perpendicular,
            surface_interval,
        )
        gap = abs(surface_coordinate - child_gravity[1])
        candidates.append((gap, overlap, surface_coordinate))
    if not candidates:
        return _result(
            claim,
            [
                _issue(
                    code="support_geometry_unavailable",
                    verdict="UNKNOWN",
                    explanation="No usable supporting boundary was available.",
                    claim_id=claim.claim_id,
                    subjects=[claim.subject, claim.target or ""],
                )
            ],
        )
    gap, overlap, surface_coordinate = min(
        candidates,
        key=lambda item: (item[0], -item[1]),
    )
    direction_reference = (
        surface_coordinate if target_is_fixture else parent_center
    )
    direction_delta = direction_reference - child_center
    measurements = {
        "direction_delta": direction_delta,
        "contact_gap": gap,
        "orthogonal_overlap": overlap,
    }
    if direction_delta <= policy.direction_margin:
        issue = _issue(
            code="support_direction_reversed",
            verdict="FAIL",
            explanation=(
                "The claimed child is not visibly above its direct parent "
                "or fixture support surface along the declared gravity axis."
            ),
            claim_id=claim.claim_id,
            subjects=[claim.subject, claim.target or ""],
            measurements=measurements,
        )
        return _result(claim, [issue], measurements)
    issues: List[VisualGroundingIssue] = []
    if overlap < policy.min_orthogonal_overlap:
        issues.append(
            _issue(
                code="support_projection_disjoint",
                verdict="FAIL",
                explanation=(
                    "The claimed child and support do not overlap enough "
                    "perpendicular to gravity."
                ),
                claim_id=claim.claim_id,
                subjects=[claim.subject, claim.target or ""],
                measurements=measurements,
            )
        )
    if gap > policy.max_contact_gap:
        issues.append(
            _issue(
                code="support_contact_gap_too_large",
                verdict="FAIL",
                explanation=(
                    "The visible child boundary is too far from the claimed "
                    "direct support surface."
                ),
                claim_id=claim.claim_id,
                subjects=[claim.subject, claim.target or ""],
                measurements=measurements,
            )
        )
    if not issues:
        issues.extend(
            _competing_parent_issues(
                claim=claim,
                child=child,
                observations=observations,
                fixture_entities=fixture_entities,
                rack_entities=rack_entities,
                support_context_entities=support_context_entities,
                image=image,
                gravity=gravity,
                perpendicular=perpendicular,
                claimed_gap=gap,
                policy=policy,
            )
        )
    return _result(claim, issues, measurements)


def _inside_result(
    *,
    claim: VisualGroundingClaim,
    observations: Dict[str, VisualEntityObservation],
    gravity: Tuple[float, float],
    perpendicular: Tuple[float, float],
    policy: VisualGroundingPolicy,
) -> VisualClaimResult:
    child = observations.get(claim.subject)
    parent = observations.get(claim.target or "")
    identity_issues = [
        *_identity_issues(
            claim=VisualGroundingClaim(
                claim_id=claim.claim_id,
                kind="object_identity",
                subject=claim.subject,
            ),
            observation=child,
            policy=policy,
        ),
        *_identity_issues(
            claim=VisualGroundingClaim(
                claim_id=claim.claim_id,
                kind="object_identity",
                subject=claim.target or "",
            ),
            observation=parent,
            policy=policy,
        ),
    ]
    if identity_issues:
        return _result(claim, identity_issues)
    assert child is not None and child.bbox is not None
    assert parent is not None and parent.bbox is not None
    if (
        child.status == "PARTIALLY_VISIBLE"
        or parent.status == "PARTIALLY_VISIBLE"
    ):
        return _result(
            claim,
            [
                _issue(
                    code="containment_extent_incomplete",
                    verdict="UNKNOWN",
                    explanation=(
                        "Containment cannot be proved from a partially visible "
                        "subject or container."
                    ),
                    claim_id=claim.claim_id,
                    subjects=[claim.subject, claim.target or ""],
                )
            ],
        )

    child_g = _box_interval(child.bbox, gravity)
    child_p = _box_interval(child.bbox, perpendicular)
    parent_g = _box_interval(parent.bbox, gravity)
    parent_p = _box_interval(parent.bbox, perpendicular)
    child_center_g = sum(child_g) / 2.0
    child_center_p = sum(child_p) / 2.0
    margin = policy.inside_center_margin
    inside_g = parent_g[0] + margin <= child_center_g <= parent_g[1] - margin
    inside_p = parent_p[0] + margin <= child_center_p <= parent_p[1] - margin
    measurements = {
        "child_center_gravity": child_center_g,
        "child_center_perpendicular": child_center_p,
    }
    overlap_g = max(
        0.0,
        min(child_g[1], parent_g[1]) - max(child_g[0], parent_g[0]),
    )
    overlap_p = max(
        0.0,
        min(child_p[1], parent_p[1]) - max(child_p[0], parent_p[0]),
    )
    child_area = (child_g[1] - child_g[0]) * (child_p[1] - child_p[0])
    overlap_fraction = (
        0.0 if child_area <= 0.0 else overlap_g * overlap_p / child_area
    )
    measurements["inside_subject_overlap"] = overlap_fraction
    if (
        inside_g
        and inside_p
        and overlap_fraction >= policy.min_inside_subject_overlap
    ):
        return _result(
            claim,
            [
                _issue(
                    code="containment_depth_unverified",
                    verdict="UNKNOWN",
                    explanation=(
                        "2D bounding-box containment cannot distinguish an "
                        "object inside the container from one projected in "
                        "front of it."
                    ),
                    claim_id=claim.claim_id,
                    subjects=[claim.subject, claim.target or ""],
                    measurements=measurements,
                )
            ],
            measurements,
        )
    return _result(
        claim,
        [
            _issue(
                code="containment_center_outside",
                verdict="FAIL",
                explanation=(
                    "The subject's visible center lies outside the claimed "
                    "container region or is not substantially contained by it."
                ),
                claim_id=claim.claim_id,
                subjects=[claim.subject, claim.target or ""],
                measurements=measurements,
            )
        ],
        measurements,
    )


def _rack_membership_result(
    *,
    claim: VisualGroundingClaim,
    observations: Dict[str, VisualEntityObservation],
    fixture_entities: Set[str],
    rack_entities: Set[str],
    support_context_entities: Set[str],
    image: VisualImageReceipt,
    gravity: Tuple[float, float],
    perpendicular: Tuple[float, float],
    policy: VisualGroundingPolicy,
) -> VisualClaimResult:
    """Verify rack occupancy without pretending a wire rack is a flat table."""

    child = observations.get(claim.subject)
    rack = observations.get(claim.target or "")
    identity_issues = [
        *_identity_issues(
            claim=VisualGroundingClaim(
                claim_id=claim.claim_id,
                kind="object_identity",
                subject=claim.subject,
            ),
            observation=child,
            policy=policy,
        ),
        *_identity_issues(
            claim=VisualGroundingClaim(
                claim_id=claim.claim_id,
                kind="object_identity",
                subject=claim.target or "",
            ),
            observation=rack,
            policy=policy,
        ),
    ]
    if identity_issues:
        return _result(claim, identity_issues)
    assert child is not None and child.bbox is not None
    assert rack is not None and rack.bbox is not None
    if (
        child.status == "PARTIALLY_VISIBLE"
        or rack.status == "PARTIALLY_VISIBLE"
    ):
        return _result(
            claim,
            [
                _issue(
                    code="contact_extent_incomplete",
                    verdict="UNKNOWN",
                    explanation=(
                        "Rack contact or membership cannot be proved when the "
                        "subject or rack extent is clipped or occluded."
                    ),
                    claim_id=claim.claim_id,
                    subjects=[claim.subject, claim.target or ""],
                )
            ],
        )

    child_g = _box_interval(child.bbox, gravity)
    child_p = _box_interval(child.bbox, perpendicular)
    rack_g = _box_interval(rack.bbox, gravity)
    rack_p = _box_interval(rack.bbox, perpendicular)
    overlap_g = max(0.0, min(child_g[1], rack_g[1]) - max(child_g[0], rack_g[0]))
    overlap_p = max(0.0, min(child_p[1], rack_p[1]) - max(child_p[0], rack_p[0]))
    child_area = (child_g[1] - child_g[0]) * (child_p[1] - child_p[0])
    overlap_fraction = (
        0.0 if child_area <= 0.0 else overlap_g * overlap_p / child_area
    )
    child_center_p = sum(child_p) / 2.0
    horizontal_membership = rack_p[0] <= child_center_p <= rack_p[1]
    measurements = {
        "rack_subject_overlap": overlap_fraction,
        "rack_orthogonal_center_inside": float(horizontal_membership),
    }
    issues: List[VisualGroundingIssue] = []
    if not horizontal_membership:
        issues.append(
            _issue(
                code="rack_orthogonal_membership_failed",
                verdict="FAIL",
                explanation=(
                    "The subject center lies outside the rack span "
                    "perpendicular to gravity."
                ),
                claim_id=claim.claim_id,
                subjects=[claim.subject, claim.target or ""],
                measurements=measurements,
            )
        )
    if issues:
        return _result(claim, issues, measurements)
    if not rack.support_surfaces:
        return _result(
            claim,
            [
                _issue(
                    code="rack_depth_or_contact_unverified",
                    verdict="UNKNOWN",
                    explanation=(
                        "2D rack-region overlap alone cannot distinguish an "
                        "object in the rack from one in front of it."
                    ),
                    claim_id=claim.claim_id,
                    subjects=[claim.subject, claim.target or ""],
                    measurements=measurements,
                )
            ],
            measurements,
        )
    child_bottom = child_g[1]
    contact_candidates = []
    for segment in rack.support_surfaces:
        if not all(
            (
                rack.bbox.x_min <= point.x <= rack.bbox.x_max
                and rack.bbox.y_min <= point.y <= rack.bbox.y_max
            )
            for point in (segment.start, segment.end)
        ):
            continue
        segment_g, segment_p = _segment_intervals(
            segment,
            gravity,
            perpendicular,
        )
        if not _support_segment_is_usable(
            segment=segment,
            image=image,
            gravity=gravity,
            perpendicular=perpendicular,
            policy=policy,
        ):
            continue
        contact_candidates.append(
            (
                abs(sum(segment_g) / 2.0 - child_bottom),
                _first_interval_coverage(child_p, segment_p),
            )
        )
    if contact_candidates:
        gap, coverage = min(
            contact_candidates,
            key=lambda item: (item[0], -item[1]),
        )
        measurements.update(
            {
                "rack_contact_gap": gap,
                "rack_contact_coverage": coverage,
            }
        )
        if (
            gap <= policy.max_contact_gap
            and coverage >= policy.min_orthogonal_overlap
        ):
            competition = _competing_parent_issues(
                claim=claim,
                child=child,
                observations=observations,
                fixture_entities=fixture_entities,
                rack_entities=rack_entities,
                support_context_entities=support_context_entities,
                image=image,
                gravity=gravity,
                perpendicular=perpendicular,
                claimed_gap=gap,
                policy=policy,
            )
            return _result(claim, competition, measurements)
    if overlap_fraction < policy.min_rack_subject_overlap:
        return _result(
            claim,
            [
                _issue(
                    code="rack_region_overlap_too_small",
                    verdict="FAIL",
                    explanation=(
                        "The subject neither overlaps the rack region enough "
                        "nor has a verified local boundary contact."
                    ),
                    claim_id=claim.claim_id,
                    subjects=[claim.subject, claim.target or ""],
                    measurements=measurements,
                )
            ],
            measurements,
        )
    return _result(
        claim,
        [
            _issue(
                code="rack_depth_or_contact_unverified",
                verdict="UNKNOWN",
                explanation=(
                    "The visible regions do not provide local rack-contact or "
                    "occlusion evidence for depth membership."
                ),
                claim_id=claim.claim_id,
                subjects=[claim.subject, claim.target or ""],
                measurements=measurements,
            )
        ],
        measurements,
    )


def _floor_support_result(
    *,
    claim: VisualGroundingClaim,
    observations: Dict[str, VisualEntityObservation],
    floor_surfaces: Sequence[NormalizedSupportSegment],
    image: VisualImageReceipt,
    gravity: Tuple[float, float],
    perpendicular: Tuple[float, float],
    policy: VisualGroundingPolicy,
) -> VisualClaimResult:
    child = observations.get(claim.subject)
    identity_issues = _identity_issues(
        claim=VisualGroundingClaim(
            claim_id=claim.claim_id,
            kind="object_identity",
            subject=claim.subject,
        ),
        observation=child,
        policy=policy,
    )
    if identity_issues:
        return _result(claim, identity_issues)
    if not floor_surfaces:
        return _result(
            claim,
            [
                _issue(
                    code="floor_surface_missing",
                    verdict="UNKNOWN",
                    explanation=(
                        "The image observation did not identify a visible floor "
                        "contact surface."
                    ),
                    claim_id=claim.claim_id,
                    subjects=[claim.subject],
                )
            ],
        )
    assert child is not None and child.bbox is not None
    if child.status == "PARTIALLY_VISIBLE":
        return _result(
            claim,
            [
                _issue(
                    code="contact_extent_incomplete",
                    verdict="UNKNOWN",
                    explanation=(
                        "Floor contact cannot be proved from an object's "
                        "clipped or occluded visible extent."
                    ),
                    claim_id=claim.claim_id,
                    subjects=[claim.subject],
                )
            ],
        )
    child_gravity = _box_interval(child.bbox, gravity)
    child_perpendicular = _box_interval(child.bbox, perpendicular)
    child_center = sum(child_gravity) / 2.0
    candidates = []
    for segment in floor_surfaces:
        gravity_interval, perpendicular_interval = _segment_intervals(
            segment,
            gravity,
            perpendicular,
        )
        if not _support_segment_is_usable(
            segment=segment,
            image=image,
            gravity=gravity,
            perpendicular=perpendicular,
            policy=policy,
        ):
            continue
        surface = sum(gravity_interval) / 2.0
        candidates.append(
            (
                surface - child_gravity[1],
                _first_interval_coverage(
                    child_perpendicular,
                    perpendicular_interval,
                ),
                surface - child_center,
            )
        )
    if not candidates:
        return _result(
            claim,
            [
                _issue(
                    code="floor_surface_unusable",
                    verdict="UNKNOWN",
                    explanation=(
                        "No floor segment has enough visible length and "
                        "orthogonal projection at a safe angle to gravity."
                    ),
                    claim_id=claim.claim_id,
                    subjects=[claim.subject],
                )
            ],
        )
    overlapping = [
        candidate
        for candidate in candidates
        if candidate[1] >= policy.min_orthogonal_overlap
    ]
    selection_pool = overlapping or candidates
    forward = [candidate for candidate in selection_pool if candidate[0] >= 0.0]
    if forward:
        signed_gap, overlap, direction_delta = min(
            forward,
            key=lambda item: (item[0], -item[1]),
        )
    else:
        signed_gap, overlap, direction_delta = max(
            selection_pool,
            key=lambda item: (item[0], item[1]),
        )
    measurements = {
        "signed_contact_gap": signed_gap,
        "direction_delta": direction_delta,
        "orthogonal_overlap": overlap,
    }
    issues = []
    if signed_gap < 0.0:
        issues.append(
            _issue(
                code="floor_support_direction_reversed",
                verdict="FAIL",
                explanation=(
                    "The claimed floor surface lies above the object's visible "
                    "bottom along the declared gravity direction."
                ),
                claim_id=claim.claim_id,
                subjects=[claim.subject],
                measurements=measurements,
            )
        )
    if overlap < policy.min_orthogonal_overlap:
        issues.append(
            _issue(
                code="floor_projection_disjoint",
                verdict="FAIL",
                explanation="The object does not overlap the floor segment.",
                claim_id=claim.claim_id,
                subjects=[claim.subject],
                measurements=measurements,
            )
        )
    if signed_gap > policy.max_contact_gap:
        issues.append(
            _issue(
                code="floor_contact_gap_too_large",
                verdict="FAIL",
                explanation="The object does not visibly contact the floor.",
                claim_id=claim.claim_id,
                subjects=[claim.subject],
                measurements=measurements,
            )
        )
    return _result(claim, issues, measurements)


def certify_visual_grounding(
    *,
    request: VisualGroundingRequest,
    observation: Optional[VisualGroundingObservation],
    policy: VisualGroundingPolicy,
) -> VisualGroundingCertificate:
    """Produce a deterministic fourth certificate.

    ``FAIL`` has priority over ``UNKNOWN``.  A missing observation never
    becomes a pass.  Passthrough requests do not inspect or decode an image.
    """

    request_sha256 = _semantic_sha256(request)
    policy_sha256 = _semantic_sha256(policy)
    request_claim_ids = [claim.claim_id for claim in request.claims]
    if request.applicability == "NOT_APPLICABLE":
        if observation is not None:
            raise ValueError("NOT_APPLICABLE request cannot consume observation")
        return VisualGroundingCertificate(
            schema_version="unidomain-visual-grounding-certificate-v1",
            status="NOT_APPLICABLE",
            applicability="NOT_APPLICABLE",
            policy_id=policy.policy_id,
            request_sha256=request_sha256,
            image_receipt=None,
            policy_sha256=policy_sha256,
            claim_ids=[],
            checked_claim_count=0,
        )

    request_issues: List[VisualGroundingIssue] = []
    if observation is None:
        request_issues.append(
            _issue(
                code="visual_observation_missing",
                verdict="UNKNOWN",
                explanation=(
                    "A repaired candidate cannot be accepted without a "
                    "pixel-region observation."
                ),
            )
        )
        observations: Dict[str, VisualEntityObservation] = {}
        floor_surfaces: Sequence[NormalizedSupportSegment] = []
    else:
        observations = {
            entity.object_id: entity for entity in observation.entities
        }
        floor_surfaces = observation.floor_surfaces
        requested_ids = {entity.object_id for entity in request.entities}
        extra_ids = set(observations).difference(requested_ids)
        if extra_ids:
            request_issues.append(
                _issue(
                    code="unexpected_entity_observation",
                    verdict="UNKNOWN",
                    explanation=(
                        "The observation contains entities outside the frozen "
                        "request roster."
                    ),
                    subjects=sorted(extra_ids),
                )
            )
        if observation.image != request.image:
            request_issues.append(
                _issue(
                    code="image_receipt_mismatch",
                    verdict="UNKNOWN",
                    explanation=(
                        "Region evidence was not produced from the exact "
                        "normalized task image."
                    ),
                )
            )
        if observation.gravity_axis != request.gravity_axis:
            request_issues.append(
                _issue(
                    code="gravity_axis_mismatch",
                    verdict="UNKNOWN",
                    explanation=(
                        "Observation and request disagree about image gravity."
                    ),
                )
            )

    assert request.gravity_axis is not None
    assert request.image is not None
    gravity, perpendicular = _axis_vectors(request.gravity_axis)
    fixture_entities = {
        entity.object_id for entity in request.entities if entity.is_fixture
    }
    rack_entities = {
        entity.object_id
        for entity in request.entities
        if "rack" in entity.type_predicates
    }
    support_context_entities = {
        entity.object_id
        for entity in request.entities
        if entity.is_stable_root and entity.can_directly_support
    }
    support_context_entities.update(
        claim.target
        for claim in request.claims
        if claim.kind == "direct_support" and claim.target is not None
    )

    results: List[VisualClaimResult] = []
    for claim in request.claims:
        if claim.kind == "object_identity":
            issues = _identity_issues(
                claim=claim,
                observation=observations.get(claim.subject),
                policy=policy,
            )
            results.append(_result(claim, issues))
        elif claim.kind == "direct_support":
            if claim.predicate == "on_rack":
                results.append(
                    _rack_membership_result(
                        claim=claim,
                        observations=observations,
                        fixture_entities=fixture_entities,
                        rack_entities=rack_entities,
                        support_context_entities=support_context_entities,
                        image=request.image,
                        gravity=gravity,
                        perpendicular=perpendicular,
                        policy=policy,
                    )
                )
            else:
                results.append(
                    _direct_support_result(
                        claim=claim,
                        observations=observations,
                        fixture_entities=fixture_entities,
                        rack_entities=rack_entities,
                        support_context_entities=support_context_entities,
                        image=request.image,
                        gravity=gravity,
                        perpendicular=perpendicular,
                        policy=policy,
                    )
                )
        elif claim.kind == "inside":
            results.append(
                _inside_result(
                    claim=claim,
                    observations=observations,
                    gravity=gravity,
                    perpendicular=perpendicular,
                    policy=policy,
                )
            )
        elif claim.kind == "floor_support":
            results.append(
                _floor_support_result(
                    claim=claim,
                    observations=observations,
                    floor_surfaces=floor_surfaces,
                    image=request.image,
                    gravity=gravity,
                    perpendicular=perpendicular,
                    policy=policy,
                )
            )
        else:
            results.append(
                _result(
                    claim,
                    [
                        _issue(
                            code="held_relation_not_observable",
                            verdict="UNKNOWN",
                            explanation=(
                                "A held relation needs gripper/contact evidence "
                                "not represented by bbox geometry."
                            ),
                            claim_id=claim.claim_id,
                            subjects=[
                                claim.subject,
                                claim.target or "",
                            ],
                        )
                    ],
                )
            )

    statuses = [result.status for result in results]
    verdicts = [issue.verdict for issue in request_issues]
    status: VisualCertificateStatus = "PASS"
    if "FAIL" in statuses or "FAIL" in verdicts:
        status = "FAIL"
    elif "UNKNOWN" in statuses or "UNKNOWN" in verdicts:
        status = "UNKNOWN"
    return VisualGroundingCertificate(
        schema_version="unidomain-visual-grounding-certificate-v1",
        status=status,
        applicability="REQUIRED",
        policy_id=policy.policy_id,
        request_sha256=request_sha256,
        image_receipt=request.image,
        policy_sha256=policy_sha256,
        claim_ids=request_claim_ids,
        checked_claim_count=len(results),
        claim_results=results,
        issues=request_issues,
    )


__all__ = [
    "GravityAxis",
    "NormalizedBox",
    "NormalizedPoint",
    "NormalizedSupportSegment",
    "VisualCertificateStatus",
    "VisualClaimResult",
    "VisualEntityObservation",
    "VisualEntitySpec",
    "VisualGroundingCertificate",
    "VisualGroundingClaim",
    "VisualGroundingIssue",
    "VisualGroundingObservation",
    "VisualGroundingPolicy",
    "VisualGroundingRequest",
    "VisualImageReceipt",
    "build_visual_grounding_request",
    "certify_visual_grounding",
    "image_receipt",
    "load_visual_grounding_policy",
    "not_applicable_visual_request",
]
