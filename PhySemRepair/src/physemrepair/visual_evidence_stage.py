"""Independent region-observation stage for the visual certificate."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import List, Literal, Optional, Sequence, Union

from PIL import Image, ImageOps
from pydantic import Field, model_validator

from physemrepair.color_regions import (
    AdaptiveColorRegionResult,
    is_adaptive_color_entity_id,
    merge_adaptive_color_observation,
    propose_adaptive_color_regions,
)
from physemrepair.coordinate_grid import (
    render_normalized_coordinate_grid,
)
from physemrepair.evidence_provenance import (
    EvidenceGroundingCertificate,
    EvidenceProjection,
    InstructionEvidenceBinding,
    InstructionInitialCompilation,
    bind_instruction_evidence,
    compile_instruction_initial_facts,
    fuse_claim_evidence,
    project_final_visual_certificate,
    project_visual_evidence,
    semantic_sha256,
)
from physemrepair.fixture_surfaces import (
    AdaptiveFixtureSurfaceResult,
    merge_adaptive_fixture_surfaces,
    propose_adaptive_fixture_surfaces,
)
from physemrepair.models import PlanStep, ProblemView, StrictModel
from physemrepair.physical_contract import PhysicalSemanticContract
from physemrepair.relation_fusion import (
    RelationReviewQualityContext,
    VisualRelationFusionEligibility,
    VisualRelationFusionResult,
    assess_visual_relation_fusion_eligibility,
    fuse_visual_relation_evidence,
)
from physemrepair.relation_graph_review import (
    RelationGraphObservation,
    RelationGraphRequest,
    RelationGraphStageResult,
    run_relation_graph_stage,
)
from physemrepair.structured_review import (
    StructuredReviewAgent,
    StructuredReviewValidationError,
    _write_text_atomic_exclusive,
    run_structured_stage,
    structured_stage_attempt_count,
)
from physemrepair.visual_grounding_verifier import (
    GravityAxis,
    NormalizedSupportSegment,
    VisualEntityObservation,
    VisualGroundingCertificate,
    VisualGroundingObservation,
    VisualGroundingPolicy,
    VisualGroundingRequest,
    VisualImageReceipt,
    build_visual_grounding_request,
    certify_visual_grounding,
    image_receipt,
)


class VisualRegionEntitySpec(StrictModel):
    """Entity-only input deliberately excluding candidate graph edges."""

    object_id: str
    type_predicates: List[str] = Field(default_factory=list)
    evidence_role: Literal["required", "competitor_context"]
    request_support_surfaces: bool = False


class VisualRegionRequest(StrictModel):
    """The only symbolic context exposed to the region-producing VLM."""

    schema_version: Literal["unidomain-visual-region-request-v1"]
    image: VisualImageReceipt
    gravity_axis: GravityAxis
    entities: List[VisualRegionEntitySpec]

    @model_validator(mode="after")
    def validate_entities(self) -> "VisualRegionRequest":
        object_ids = [entity.object_id for entity in self.entities]
        if len(object_ids) != len(set(object_ids)):
            raise ValueError("visual region request entity IDs must be unique")
        if not object_ids:
            raise ValueError("visual region request cannot be empty")
        return self


class VisualGroundingObservationDraft(StrictModel):
    """Untrusted model output before runtime-owned provenance is attached."""

    schema_version: Literal["unidomain-visual-grounding-observation-draft-v1"]
    image: VisualImageReceipt
    gravity_axis: GravityAxis
    entities: List[VisualEntityObservation]
    floor_surfaces: List[NormalizedSupportSegment] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_entities(self) -> "VisualGroundingObservationDraft":
        entity_ids = [entity.object_id for entity in self.entities]
        if len(entity_ids) != len(set(entity_ids)):
            raise ValueError("observation entity IDs must be unique")
        return self


@dataclass(frozen=True)
class VisualGroundingStageResult:
    """Auditable output of region collection plus deterministic certification."""

    full_request: VisualGroundingRequest
    request: VisualGroundingRequest
    region_request: VisualRegionRequest
    instruction_initial_compilation: InstructionInitialCompilation
    instruction_evidence_binding: InstructionEvidenceBinding
    vlm_observation: Optional[VisualGroundingObservation]
    adaptive_color_regions: Optional[AdaptiveColorRegionResult]
    adaptive_fixture_surfaces: Optional[AdaptiveFixtureSurfaceResult]
    observation: Optional[VisualGroundingObservation]
    full_geometry_certificate: VisualGroundingCertificate
    geometry_certificate: VisualGroundingCertificate
    evidence_projection: EvidenceProjection
    relation_review_quality: Optional[RelationReviewQualityContext]
    relation_review_eligibility: VisualRelationFusionEligibility
    relation_graph_result: Optional[RelationGraphStageResult]
    relation_fusion: Optional[VisualRelationFusionResult]
    projected_certificate: VisualGroundingCertificate
    certificate: VisualGroundingCertificate
    evidence_certificate: EvidenceGroundingCertificate
    normalized_image_path: Path
    inference_image_path: Path
    output_directory: Path
    region_vlm_calls: int
    relation_graph_vlm_calls: int
    actual_vlm_calls: int


@dataclass(frozen=True)
class VisualGroundingRecertificationResult:
    """Deterministic re-certification against an already collected observation.

    This result is used after a pixel-grounded state reconciliation.  It binds
    a new candidate problem and plan to the original image observation without
    spending another VLM call or reusing a certificate for stale claims.
    """

    full_request: VisualGroundingRequest
    full_geometry_certificate: VisualGroundingCertificate
    instruction_initial_compilation: InstructionInitialCompilation
    instruction_evidence_binding: InstructionEvidenceBinding
    request: VisualGroundingRequest
    geometry_certificate: VisualGroundingCertificate
    evidence_projection: EvidenceProjection
    relation_review_eligibility: VisualRelationFusionEligibility
    relation_fusion: Optional[VisualRelationFusionResult]
    projected_certificate: VisualGroundingCertificate
    certificate: VisualGroundingCertificate
    evidence_certificate: EvidenceGroundingCertificate
    source_observation_semantic_sha256: str
    source_quality_context_semantic_sha256: Optional[str]


def _canonical_json(value: object) -> str:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def _project_observation_to_request(
    *,
    observation: VisualGroundingObservation,
    request: VisualGroundingRequest,
) -> VisualGroundingObservation:
    requested_ids = {entity.object_id for entity in request.entities}
    return VisualGroundingObservation.model_validate(
        observation.model_copy(
            update={
                "entities": [
                    entity
                    for entity in observation.entities
                    if entity.object_id in requested_ids
                ]
            }
        ).model_dump(mode="json")
    )


def _project_quality_context(
    *,
    quality_context: Optional[RelationReviewQualityContext],
    source_observation: VisualGroundingObservation,
    observation: VisualGroundingObservation,
    request: VisualGroundingRequest,
) -> Optional[RelationReviewQualityContext]:
    if quality_context is None:
        return None
    if (
        quality_context.observation_semantic_sha256
        != semantic_sha256(source_observation)
    ):
        raise ValueError(
            "relation-review quality context targets another observation"
        )
    requested_ids = {entity.object_id for entity in request.entities}
    allowed_surface_ids = requested_ids | {"__physical_floor__"}
    return RelationReviewQualityContext(
        schema_version="unidomain-relation-review-quality-v1",
        observation_semantic_sha256=semantic_sha256(observation),
        strong_bbox_entity_ids=[
            object_id
            for object_id in quality_context.strong_bbox_entity_ids
            if object_id in requested_ids
        ],
        strong_surface_entity_ids=[
            object_id
            for object_id in quality_context.strong_surface_entity_ids
            if object_id in allowed_surface_ids
        ],
        evidence_basis={
            object_id: basis
            for object_id, basis in quality_context.evidence_basis.items()
            if object_id in allowed_surface_ids
        },
    )


def recertify_visual_grounding_observation(
    *,
    problem: ProblemView,
    plan: Sequence[PlanStep],
    contract: PhysicalSemanticContract,
    policy: VisualGroundingPolicy,
    observation: VisualGroundingObservation,
    quality_context: Optional[
        RelationReviewQualityContext
    ] = None,
    instruction: Optional[str] = None,
) -> VisualGroundingRecertificationResult:
    """Certify revised claims using the same candidate-edge-blind observation.

    The observation is runtime-bound to the normalized image and contains only
    entity regions/support surfaces, so rebuilding the request after a state
    change does not expose the new candidate edge to a model.  Relation-graph
    upgrades are intentionally not carried across: every newly introduced
    claim must pass deterministic geometry (or exact declarative evidence).
    """

    full_request = build_visual_grounding_request(
        problem=problem,
        plan=plan,
        contract=contract,
        image=observation.image,
        gravity_axis=observation.gravity_axis,
    )
    full_observation = _project_observation_to_request(
        observation=observation,
        request=full_request,
    )
    full_quality_context = _project_quality_context(
        quality_context=quality_context,
        source_observation=observation,
        observation=full_observation,
        request=full_request,
    )
    full_geometry_certificate = certify_visual_grounding(
        request=full_request,
        observation=full_observation,
        policy=policy,
    )
    compilation = compile_instruction_initial_facts(
        instruction="" if instruction is None else instruction,
        problem=problem,
        contract=contract,
    )
    binding = bind_instruction_evidence(
        request=full_request,
        compilation=compilation,
        problem=problem,
        contract=contract,
    )
    request, geometry_certificate, projection = project_visual_evidence(
        full_request=full_request,
        full_geometry_certificate=full_geometry_certificate,
        binding=binding,
        policy=policy,
    )
    relation_review_eligibility = (
        assess_visual_relation_fusion_eligibility(
            request=full_request,
            base_certificate=full_geometry_certificate,
            policy=policy,
            quality_context=full_quality_context,
        )
    )
    evidence_certificate = fuse_claim_evidence(
        full_request=full_request,
        full_geometry_certificate=full_geometry_certificate,
        compilation=compilation,
        binding=binding,
        visual_request=request,
        final_visual_certificate=geometry_certificate,
        projection=projection,
        relation_review_quality=full_quality_context,
    )
    return VisualGroundingRecertificationResult(
        full_request=full_request,
        full_geometry_certificate=full_geometry_certificate,
        instruction_initial_compilation=compilation,
        instruction_evidence_binding=binding,
        request=request,
        geometry_certificate=geometry_certificate,
        evidence_projection=projection,
        relation_review_eligibility=relation_review_eligibility,
        relation_fusion=None,
        projected_certificate=geometry_certificate,
        certificate=full_geometry_certificate,
        evidence_certificate=evidence_certificate,
        source_observation_semantic_sha256=(
            semantic_sha256(observation)
        ),
        source_quality_context_semantic_sha256=(
            None
            if quality_context is None
            else semantic_sha256(quality_context)
        ),
    )


def fuse_visual_recertification_relation(
    *,
    recertification: VisualGroundingRecertificationResult,
    observation: VisualGroundingObservation,
    quality_context: RelationReviewQualityContext,
    relation_observation: RelationGraphObservation,
    relation_request: Optional[RelationGraphRequest] = None,
    policy: VisualGroundingPolicy,
) -> VisualGroundingRecertificationResult:
    """Fuse a post-reconciliation relation review into bound new claims."""

    if (
        semantic_sha256(observation)
        != recertification.source_observation_semantic_sha256
    ):
        raise ValueError(
            "relation fusion observation differs from recertification source"
        )
    if (
        quality_context.observation_semantic_sha256
        != semantic_sha256(observation)
        or (
            recertification.source_quality_context_semantic_sha256
            is not None
            and semantic_sha256(quality_context)
            != recertification.source_quality_context_semantic_sha256
        )
    ):
        raise ValueError(
            "relation fusion quality context differs from recertification source"
        )
    full_observation = _project_observation_to_request(
        observation=observation,
        request=recertification.full_request,
    )
    recomputed_full_certificate = certify_visual_grounding(
        request=recertification.full_request,
        observation=full_observation,
        policy=policy,
    )
    if (
        semantic_sha256(recomputed_full_certificate)
        != semantic_sha256(
            recertification.full_geometry_certificate
        )
    ):
        raise ValueError(
            "recertification geometry certificate is not bound to observation"
        )
    full_quality_context = _project_quality_context(
        quality_context=quality_context,
        source_observation=observation,
        observation=full_observation,
        request=recertification.full_request,
    )
    assert full_quality_context is not None
    fusion = fuse_visual_relation_evidence(
        request=recertification.full_request,
        base_certificate=recertification.full_geometry_certificate,
        policy=policy,
        relation_observation=relation_observation,
        relation_request=relation_request,
        base_observation=full_observation,
        quality_context=full_quality_context,
    )
    projected_certificate = project_final_visual_certificate(
        full_request=recertification.full_request,
        full_certificate=fusion.final_certificate,
        visual_request=recertification.request,
        projection=recertification.evidence_projection,
        policy=policy,
    )
    evidence_certificate = fuse_claim_evidence(
        full_request=recertification.full_request,
        full_geometry_certificate=(
            recertification.full_geometry_certificate
        ),
        compilation=(
            recertification.instruction_initial_compilation
        ),
        binding=recertification.instruction_evidence_binding,
        visual_request=recertification.request,
        final_visual_certificate=projected_certificate,
        projection=recertification.evidence_projection,
        relation_review_quality=full_quality_context,
    )
    return replace(
        recertification,
        relation_review_eligibility=fusion.precall_eligibility,
        relation_fusion=fusion,
        projected_certificate=projected_certificate,
        certificate=fusion.final_certificate,
        evidence_certificate=evidence_certificate,
    )


def _write_model(path: Path, value: StrictModel) -> None:
    _write_text_atomic_exclusive(
        path,
        _canonical_json(value.model_dump(mode="json")),
    )


def normalize_visual_image(
    *,
    source_path: Union[str, Path],
    output_path: Union[str, Path],
) -> VisualImageReceipt:
    """Normalize orientation/color and strip metadata into a deterministic PNG."""

    source = Path(source_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output.parent,
        prefix=f".{output.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        with Image.open(source) as image:
            normalized = ImageOps.exif_transpose(image).convert("RGB")
            normalized.save(
                temporary,
                format="PNG",
                optimize=False,
                compress_level=9,
            )
        os.link(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return image_receipt(output)


def build_visual_region_request(
    request: VisualGroundingRequest,
) -> VisualRegionRequest:
    """Remove all relation claims before asking a model for regions."""

    if request.applicability != "REQUIRED":
        raise ValueError("NOT_APPLICABLE requests cannot start a region stage")
    assert request.image is not None
    assert request.gravity_axis is not None
    return VisualRegionRequest(
        schema_version="unidomain-visual-region-request-v1",
        image=request.image,
        gravity_axis=request.gravity_axis,
        entities=[
            VisualRegionEntitySpec(
                object_id=entity.object_id,
                type_predicates=list(entity.type_predicates),
                evidence_role=("required" if entity.required_identity else "competitor_context"),
                request_support_surfaces=entity.is_fixture,
            )
            for entity in request.entities
        ],
    )


def render_visual_region_prompt(
    request: VisualRegionRequest,
    *,
    coordinate_grid: bool = False,
) -> str:
    """Render an edge-blind localization prompt with an explicit output schema."""

    schema = VisualGroundingObservationDraft.model_json_schema()
    grid_note = (
        "The inference copy has a thin coordinate grid. Cyan vertical lines "
        "mark x and magenta horizontal lines mark y at 100-unit intervals; "
        "border labels use the same normalized [0,1000] coordinates. The grid "
        "is an overlay, not a scene object. Use it to anchor all coordinates "
        "to pixels.\n\n"
        if coordinate_grid
        else ""
    )
    return (
        "You are localizing requested symbolic entities in one robot task "
        "image. Return exactly one JSON object and no markdown.\n\n"
        "Independence rule: infer only object identity, visibility, bounding "
        "boxes, and visible fixture support surfaces from pixels. You are not "
        "given a candidate scene graph. Do not infer or output support arrows, "
        "task plans, hidden relations, or corrected PDDL.\n\n"
        "Coordinate rule: all x/y values are normalized to [0,1000], with "
        "(0,0) at the image top-left after normalization. A bbox must tightly "
        "cover the requested entity. Use VISIBLE only for a uniquely bound "
        "region and PARTIALLY_VISIBLE only when the identity is unique but the "
        "extent is clipped or occluded. Use AMBIGUOUS for multiple plausible "
        "regions and NOT_VISIBLE when pixels do not show the entity. AMBIGUOUS "
        "and NOT_VISIBLE must have null bbox, null region_source, and no "
        "support_surfaces. Confidence describes entity-to-region identity, not "
        "whether a proposed physical relation is plausible.\n\n"
        f"{grid_note}"
        'For every visible entity set region_source to "vlm_bbox". For an '
        "entity whose request_support_surfaces is true, list every clearly "
        "visible approximately horizontal contact segment belonging to that "
        "fixture (for example a table top or rack shelf). Do not invent a "
        "surface through an occluder. It is valid to return an empty list.\n\n"
        "Copy image, gravity_axis, and every object_id exactly from this frozen "
        "entity-only request. The runtime, not you, records producer identity. "
        "Return exactly one observation per requested entity and no extra "
        "entities.\n\n"
        "FROZEN ENTITY-ONLY REQUEST:\n"
        + request.model_dump_json(indent=2)
        + "\n\nOUTPUT JSON SCHEMA:\n"
        + json.dumps(schema, ensure_ascii=False, indent=2, sort_keys=True)
    )


def validate_visual_observation_context(
    *,
    request: VisualRegionRequest,
    observation: VisualGroundingObservationDraft,
) -> List[str]:
    """Reject receipt/roster drift while allowing honest visual abstention."""

    feedback: List[str] = []
    if observation.image != request.image:
        feedback.append("image receipt must exactly match the frozen request")
    if observation.gravity_axis != request.gravity_axis:
        feedback.append("gravity_axis must exactly match the frozen request")
    expected = {entity.object_id for entity in request.entities}
    observed = {entity.object_id for entity in observation.entities}
    missing = sorted(expected.difference(observed))
    extra = sorted(observed.difference(expected))
    if missing:
        feedback.append(f"missing requested entity observations: {missing}")
    if extra:
        feedback.append(f"unexpected entity observations: {extra}")

    requested = {entity.object_id: entity for entity in request.entities}
    localized = {
        entity.object_id: entity
        for entity in observation.entities
        if entity.status in {"VISIBLE", "PARTIALLY_VISIBLE"} and entity.bbox is not None and entity.object_id in requested
    }
    localized_ids = sorted(localized)
    for first_index, first_id in enumerate(localized_ids):
        first_spec = requested[first_id]
        if not first_spec.type_predicates:
            continue
        first_box = localized[first_id].bbox
        assert first_box is not None
        for second_id in localized_ids[first_index + 1 :]:
            second_spec = requested[second_id]
            if set(first_spec.type_predicates) != set(second_spec.type_predicates):
                continue
            if is_adaptive_color_entity_id(first_id) and is_adaptive_color_entity_id(second_id):
                continue
            second_box = localized[second_id].bbox
            assert second_box is not None
            overlap_width = max(
                0.0,
                min(first_box.x_max, second_box.x_max) - max(first_box.x_min, second_box.x_min),
            )
            overlap_height = max(
                0.0,
                min(first_box.y_max, second_box.y_max) - max(first_box.y_min, second_box.y_min),
            )
            intersection = overlap_width * overlap_height
            first_area = (first_box.x_max - first_box.x_min) * (first_box.y_max - first_box.y_min)
            second_area = (second_box.x_max - second_box.x_min) * (second_box.y_max - second_box.y_min)
            union = first_area + second_area - intersection
            iou = intersection / union if union > 0.0 else 0.0
            if iou >= 0.85:
                feedback.append(
                    f"distinct same-type entities cannot share a near-identical region: {first_id}, {second_id}, IoU={iou:.3f}"
                )
    return feedback


def _unique_table_entity(
    request: VisualRegionRequest,
) -> Optional[str]:
    """Return the sole typed table without inspecting claims or graph edges."""

    table_ids = [entity.object_id for entity in request.entities if "table" in entity.type_predicates]
    return table_ids[0] if len(table_ids) == 1 else None


def build_relation_review_quality_context(
    *,
    observation: VisualGroundingObservation,
    region_request: VisualRegionRequest,
    adaptive_color_regions: Optional[AdaptiveColorRegionResult],
    adaptive_fixture_surfaces: Optional[AdaptiveFixtureSurfaceResult],
) -> RelationReviewQualityContext:
    """Bind relation-review eligibility to independently produced geometry."""

    strong_bbox_ids = sorted(
        entity.object_id
        for entity in observation.entities
        if (
            entity.status in {"VISIBLE", "PARTIALLY_VISIBLE"}
            and entity.bbox is not None
            and entity.region_source in {"detector_bbox", "mask_bbox"}
        )
    )
    strong_surface_ids = set()
    evidence_basis = {
        entity.object_id: (
            f"bbox:{entity.region_source}" if entity.region_source is not None else f"bbox:{entity.status.casefold()}"
        )
        for entity in observation.entities
    }
    if adaptive_color_regions is not None and adaptive_color_regions.workspace_support is not None:
        table_id = _unique_table_entity(region_request)
        if table_id is not None:
            evidence_basis[table_id] = (
                evidence_basis.get(table_id, "")
                + "+surface_hypothesis:numpy-pillow-adaptive-color-v1"
            ).lstrip("+")
    if adaptive_fixture_surfaces is not None:
        for proposal in adaptive_fixture_surfaces.proposals:
            if proposal.status == "RESOLVED":
                strong_surface_ids.add(proposal.object_id)
                evidence_basis[proposal.object_id] = (
                    evidence_basis.get(proposal.object_id, "") + "+surface:numpy-pillow-adaptive-fixture-surfaces-v1"
                ).lstrip("+")
    return RelationReviewQualityContext(
        schema_version="unidomain-relation-review-quality-v1",
        observation_semantic_sha256=semantic_sha256(observation),
        strong_bbox_entity_ids=strong_bbox_ids,
        strong_surface_entity_ids=sorted(strong_surface_ids),
        evidence_basis=evidence_basis,
    )


def run_visual_grounding_stage(
    *,
    problem: ProblemView,
    plan: Sequence[PlanStep],
    contract: PhysicalSemanticContract,
    policy: VisualGroundingPolicy,
    source_image_path: Union[str, Path],
    agent: StructuredReviewAgent,
    output_directory: Union[str, Path],
    gravity_axis: GravityAxis = "positive_y",
    max_attempts: int = 3,
    coordinate_grid: bool = True,
    instruction: Optional[str] = None,
    run_relation_review: bool = True,
) -> VisualGroundingStageResult:
    """Collect edge-blind regions and produce the deterministic certificate.

    ``run_relation_review=False`` lets an orchestrator defer the optional
    relation call until deterministic region geometry has selected a smaller
    edge-blind entity roster.  Eligibility is still computed and recorded, so
    deferral cannot silently turn an ineligible review into an authorized one.
    """

    output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    normalized_path = output / "normalized_image.png"
    receipt = normalize_visual_image(
        source_path=source_image_path,
        output_path=normalized_path,
    )
    full_request = build_visual_grounding_request(
        problem=problem,
        plan=plan,
        contract=contract,
        image=receipt,
        gravity_axis=gravity_axis,
    )
    region_request = build_visual_region_request(full_request)
    _write_model(output / "full_request.json", full_request)
    _write_model(output / "region_request.json", region_request)
    inference_path = normalized_path
    if coordinate_grid:
        inference_path = render_normalized_coordinate_grid(
            source_path=normalized_path,
            output_path=output / "coordinate_grid.png",
        )

    stage_dir = output / "region_stage"
    vlm_observation: Optional[VisualGroundingObservation] = None
    adaptive_color_regions: Optional[AdaptiveColorRegionResult] = None
    adaptive_fixture_surfaces: Optional[AdaptiveFixtureSurfaceResult] = None
    observation: Optional[VisualGroundingObservation] = None
    try:
        stage = run_structured_stage(
            agent=agent,
            prompt=render_visual_region_prompt(
                region_request,
                coordinate_grid=coordinate_grid,
            ),
            inference_view=region_request,
            image_path=inference_path,
            validator=VisualGroundingObservationDraft,
            stage_dir=stage_dir,
            max_attempts=max_attempts,
            semantic_validator=lambda candidate: validate_visual_observation_context(
                request=region_request,
                observation=candidate,
            ),
        )
        draft = stage.validated
        vlm_observation = VisualGroundingObservation(
            schema_version="unidomain-visual-grounding-observation-v1",
            image=draft.image,
            gravity_axis=draft.gravity_axis,
            producer=agent.model,
            entities=draft.entities,
            floor_surfaces=draft.floor_surfaces,
        )
        _write_model(output / "vlm_observation.json", vlm_observation)
        adaptive_color_regions = propose_adaptive_color_regions(
            image=normalized_path,
            request=region_request,
        )
        _write_model(
            output / "adaptive_color_regions.json",
            adaptive_color_regions,
        )
        if adaptive_color_regions.status == "ABSTAINED" or not adaptive_color_regions.entities:
            observation = vlm_observation
        else:
            observation = merge_adaptive_color_observation(
                base=vlm_observation,
                adaptive=adaptive_color_regions,
                workspace_object_id=_unique_table_entity(region_request),
            )
        _write_model(output / "color_anchored_observation.json", observation)
        adaptive_fixture_surfaces = propose_adaptive_fixture_surfaces(
            image=normalized_path,
            request=region_request,
            base=observation,
        )
        _write_model(
            output / "adaptive_fixture_surfaces.json",
            adaptive_fixture_surfaces,
        )
        observation = merge_adaptive_fixture_surfaces(
            base=observation,
            adaptive=adaptive_fixture_surfaces,
        )
        _write_model(output / "observation.json", observation)
    except StructuredReviewValidationError:
        # Schema exhaustion is a normal, auditable UNKNOWN outcome.  Agent/API
        # failures still propagate and are not disguised as visual abstention.
        observation = None

    full_geometry_certificate = certify_visual_grounding(
        request=full_request,
        observation=observation,
        policy=policy,
    )
    _write_model(
        output / "full_geometry_certificate.json",
        full_geometry_certificate,
    )
    instruction_initial_compilation = compile_instruction_initial_facts(
        instruction="" if instruction is None else instruction,
        problem=problem,
        contract=contract,
    )
    instruction_evidence_binding = bind_instruction_evidence(
        request=full_request,
        compilation=instruction_initial_compilation,
        problem=problem,
        contract=contract,
    )
    (
        request,
        geometry_certificate,
        evidence_projection,
    ) = project_visual_evidence(
        full_request=full_request,
        full_geometry_certificate=full_geometry_certificate,
        binding=instruction_evidence_binding,
        policy=policy,
    )
    _write_model(
        output / "instruction_initial_compilation.json",
        instruction_initial_compilation,
    )
    _write_model(
        output / "instruction_evidence_binding.json",
        instruction_evidence_binding,
    )
    _write_model(
        output / "evidence_projection.json",
        evidence_projection,
    )
    _write_model(output / "request.json", request)
    _write_model(
        output / "geometry_certificate.json",
        geometry_certificate,
    )
    relation_review_quality = (
        None
        if observation is None
        else build_relation_review_quality_context(
            observation=observation,
            region_request=region_request,
            adaptive_color_regions=adaptive_color_regions,
            adaptive_fixture_surfaces=adaptive_fixture_surfaces,
        )
    )
    if relation_review_quality is not None:
        _write_model(
            output / "relation_review_quality.json",
            relation_review_quality,
        )
    relation_review_eligibility = assess_visual_relation_fusion_eligibility(
        request=full_request,
        base_certificate=full_geometry_certificate,
        policy=policy,
        quality_context=relation_review_quality,
    )
    _write_model(
        output / "relation_review_eligibility.json",
        relation_review_eligibility,
    )

    relation_graph_result: Optional[RelationGraphStageResult] = None
    relation_fusion: Optional[VisualRelationFusionResult] = None
    projected_certificate = geometry_certificate
    certificate = full_geometry_certificate
    relation_graph_calls = 0
    relation_review_deferred = (
        relation_review_eligibility.should_run_relation_review
        and not run_relation_review
    )
    if (
        relation_review_eligibility.should_run_relation_review
        and run_relation_review
    ):
        relation_graph_result = run_relation_graph_stage(
            request=region_request,
            image_path=normalized_path,
            agent=agent,
            output_directory=output / "relation_graph_stage",
            max_attempts=max_attempts,
        )
        relation_graph_calls = relation_graph_result.actual_vlm_calls
        if relation_graph_result.observation is not None:
            relation_fusion = fuse_visual_relation_evidence(
                request=full_request,
                base_certificate=full_geometry_certificate,
                policy=policy,
                relation_observation=relation_graph_result.observation,
                relation_request=relation_graph_result.request,
                base_observation=observation,
                quality_context=relation_review_quality,
            )
            _write_model(
                output / "relation_fusion.json",
                relation_fusion,
            )
            certificate = relation_fusion.final_certificate
            projected_certificate = project_final_visual_certificate(
                full_request=full_request,
                full_certificate=certificate,
                visual_request=request,
                projection=evidence_projection,
                policy=policy,
            )

    _write_model(
        output / "projected_certificate.json",
        projected_certificate,
    )
    _write_model(output / "certificate.json", certificate)
    evidence_certificate = fuse_claim_evidence(
        full_request=full_request,
        full_geometry_certificate=full_geometry_certificate,
        compilation=instruction_initial_compilation,
        binding=instruction_evidence_binding,
        visual_request=request,
        final_visual_certificate=projected_certificate,
        projection=evidence_projection,
        relation_review_quality=relation_review_quality,
    )
    _write_model(
        output / "evidence_certificate.json",
        evidence_certificate,
    )
    region_calls = structured_stage_attempt_count(stage_dir)
    actual_calls = region_calls + relation_graph_calls
    region_stage_artifacts = {}
    for artifact_name in (
        "prompt",
        "inference_view",
        "schema",
        "stage_manifest",
        "failure_manifest",
    ):
        suffix = ".txt" if artifact_name == "prompt" else ".json"
        artifact_path = stage_dir / f"{artifact_name}{suffix}"
        if artifact_path.is_file():
            region_stage_artifacts[artifact_name] = {
                "path": artifact_path.relative_to(output).as_posix(),
                "sha256": hashlib.sha256(artifact_path.read_bytes()).hexdigest(),
            }
    source_path = Path(source_image_path).expanduser().resolve()
    inference_receipt = image_receipt(inference_path)
    accounting = {
        "schema_version": "unidomain-visual-grounding-accounting-v1",
        "actual_vlm_calls": actual_calls,
        "region_vlm_calls": region_calls,
        "relation_graph_vlm_calls": relation_graph_calls,
        # Keep the generic field aligned with certificate.json and release.
        # Multi-source evidence has its own explicit status below.
        "certificate_status": certificate.status,
        "visual_certificate_status": certificate.status,
        "projected_visual_certificate_status": (
            projected_certificate.status
        ),
        "evidence_certificate_status": evidence_certificate.status,
        "full_geometry_certificate_status": (full_geometry_certificate.status),
        "geometry_certificate_status": geometry_certificate.status,
        "instruction_supported_relation_claim_count": len(instruction_evidence_binding.supported_relation_claim_ids),
        "instruction_deferred_identity_claim_count": len(instruction_evidence_binding.deferred_identity_claim_ids),
        "coordinate_grid_used": coordinate_grid,
        "image_derivation": {
            "source_image_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
            "normalized_image": receipt.model_dump(mode="json"),
            "inference_image": inference_receipt.model_dump(mode="json"),
            "coordinate_grid_source_normalized_sha256": (receipt.sha256 if coordinate_grid else None),
        },
        "region_stage_artifacts": region_stage_artifacts,
        "relation_review_eligibility": (relation_review_eligibility.model_dump(mode="json")),
        "relation_review_deferred": relation_review_deferred,
        "relation_fusion_applied": relation_fusion is not None,
        "relation_review_quality_bound": (relation_review_quality is not None),
        "semantic_review_vlm_calls_included": False,
    }
    _write_text_atomic_exclusive(
        output / "call_accounting.json",
        _canonical_json(accounting),
    )
    return VisualGroundingStageResult(
        full_request=full_request,
        request=request,
        region_request=region_request,
        instruction_initial_compilation=instruction_initial_compilation,
        instruction_evidence_binding=instruction_evidence_binding,
        vlm_observation=vlm_observation,
        adaptive_color_regions=adaptive_color_regions,
        adaptive_fixture_surfaces=adaptive_fixture_surfaces,
        observation=observation,
        full_geometry_certificate=full_geometry_certificate,
        geometry_certificate=geometry_certificate,
        evidence_projection=evidence_projection,
        relation_review_quality=relation_review_quality,
        relation_review_eligibility=relation_review_eligibility,
        relation_graph_result=relation_graph_result,
        relation_fusion=relation_fusion,
        projected_certificate=projected_certificate,
        certificate=certificate,
        evidence_certificate=evidence_certificate,
        normalized_image_path=normalized_path,
        inference_image_path=inference_path,
        output_directory=output,
        region_vlm_calls=region_calls,
        relation_graph_vlm_calls=relation_graph_calls,
        actual_vlm_calls=actual_calls,
    )


__all__ = [
    "VisualGroundingRecertificationResult",
    "VisualGroundingStageResult",
    "VisualGroundingObservationDraft",
    "VisualRegionEntitySpec",
    "VisualRegionRequest",
    "build_relation_review_quality_context",
    "build_visual_region_request",
    "fuse_visual_recertification_relation",
    "normalize_visual_image",
    "render_visual_region_prompt",
    "recertify_visual_grounding_observation",
    "run_visual_grounding_stage",
    "validate_visual_observation_context",
]
