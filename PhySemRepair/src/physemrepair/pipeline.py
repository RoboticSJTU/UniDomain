"""Verification-gated acceptance and selective repair for the task planner.

This module is the online counterpart of the create-only failure-cohort runner.
It deliberately has no task-ID inputs: routing depends only on the instruction,
the two normal perception passes, the candidate problem, and its candidate
plan.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Mapping, Optional

from physemrepair.affordance_guard import (
    compile_stack_affordance_guard,
)
from physemrepair.evidence_provenance import (
    EvidenceGroundingCertificate,
    semantic_sha256,
)
from physemrepair.graph_verifier import (
    GraphPlanCertificate,
    certify_graph_plan,
)
from physemrepair.identity_scope import (
    detect_cross_pass_identity_conflicts,
    expand_goal_conditioned_physical_scope,
)
from physemrepair.models import (
    GoalStateReview,
    PhysicalStateReview,
    PlanInvariantValidation,
    PlanStep,
    ProblemView,
    ReconstructionResult,
)
from physemrepair.pddl_parsing import (
    parse_plan_text,
    parse_problem_json_text,
)
from physemrepair.physical_contract import (
    PhysicalSemanticContract,
    load_physical_contract,
)
from physemrepair.physical_invariant_verifier import (
    validate_plan_physical_invariants,
)
from physemrepair.relation_fusion import (
    RelationReviewQualityContext,
    all_visual_relation_blockers_reviewable_except,
)
from physemrepair.relation_graph_review import (
    RelationGraphRequest,
    run_relation_graph_stage,
)
from physemrepair.release_policy import (
    all_acceptance_certificates_pass,
)
from physemrepair.review_protocol import (
    build_goal_review_input,
    build_physical_review_input,
    predicate_descriptors,
    render_goal_review_prompt,
    render_physical_review_prompt,
)
from physemrepair.routing import (
    SelectiveRepairDecision,
    decide_selective_repair,
)
from physemrepair.scene_surface_reconciliation import (
    SceneSurfaceReconciliationResult,
    reconcile_scene_root_supports,
)
from physemrepair.state_reconstruction import (
    goal_review_validation_feedback,
    reconstruct_problem,
)
from physemrepair.structured_review import (
    StructuredReviewAgent,
    StructuredReviewValidationError,
    run_structured_stage,
    structured_stage_attempt_count,
)
from physemrepair.symbolic_plan_verifier import (
    SymbolicPlanValidation,
    validate_symbolic_plan,
)
from physemrepair.visual_evidence_stage import (
    VisualGroundingRecertificationResult,
    VisualRegionRequest,
    build_visual_region_request,
    fuse_visual_recertification_relation,
    recertify_visual_grounding_observation,
    run_visual_grounding_stage,
)
from physemrepair.visual_grounding_verifier import (
    VisualGroundingCertificate,
    VisualGroundingObservation,
    VisualGroundingPolicy,
    VisualGroundingRequest,
    certify_visual_grounding,
    load_visual_grounding_policy,
    not_applicable_visual_request,
)
from unidomain.pddl.io import save_domain, save_problem
from unidomain.schemas.typings import Paths
from unidomain.task_planner.planning import planning

_DEFAULT_CONTRACT_RESOURCE = "physical_semantics.json"
_VALIDATION_EXHAUSTION_REASONS = frozenset(
    {
        "schema_validation_exhausted",
        "semantic_validation_exhausted",
    }
)


class PhySemRepairReviewRequiredError(RuntimeError):
    """The frozen route requests visual evidence but review was disabled."""


@dataclass(frozen=True)
class PhySemRepairOutcome:
    """Result returned to the standard task-planner pipeline."""

    accepted_plan_path: Optional[Path]
    accepted_problem: Optional[ProblemView]
    gate: SelectiveRepairDecision
    source_graph_certificate: GraphPlanCertificate
    source_invariant_validation: PlanInvariantValidation
    source_symbolic_validation: SymbolicPlanValidation
    disposition: str
    output_directory: Path
    visual_grounding_certificate: Optional[VisualGroundingCertificate] = None
    evidence_grounding_certificate: Optional[EvidenceGroundingCertificate] = None
    visual_grounding_vlm_calls: int = 0

    @property
    def accepted(self) -> bool:
        return self.accepted_plan_path is not None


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


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_canonical_json(value), encoding="utf-8")


def _is_local_validation_exhaustion(stage_directory: Path) -> bool:
    """Distinguish local validation abstention from agent failures."""

    failure_path = stage_directory / "failure_manifest.json"
    if not failure_path.is_file():
        return False
    try:
        failure = json.loads(failure_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(failure, dict) and failure.get("failure") in _VALIDATION_EXHAUSTION_REASONS


def _load_contract(
    contract_path: Optional[Paths],
) -> PhysicalSemanticContract:
    if contract_path is not None:
        return load_physical_contract(contract_path)
    contract_resource = resources.files("physemrepair.resources").joinpath(_DEFAULT_CONTRACT_RESOURCE)
    return PhysicalSemanticContract.model_validate_json(contract_resource.read_text(encoding="utf-8"))


def _goal_expression(problem: ProblemView) -> str:
    return "(and " + " ".join(atom.canonical() for atom in problem.goal) + ")"


def _problem_tuple(problem: ProblemView):
    return (
        list(problem.objects),
        [atom.canonical() for atom in problem.init],
        _goal_expression(problem),
    )


def _save_problem_view(problem: ProblemView, path: Path) -> None:
    objects, init, goal = _problem_tuple(problem)
    save_problem(objects, init, goal, path)


@dataclass(frozen=True)
class _GuardedReplan:
    """One fully materialized planner attempt and its local certificates."""

    meta_domain: dict[str, object]
    problem: ProblemView
    stackable_objects: set[str]
    plan_path: Optional[Path]
    plan: Optional[list[PlanStep]]
    graph_certificate: Optional[GraphPlanCertificate]
    invariant_validation: Optional[PlanInvariantValidation]
    symbolic_validation: Optional[SymbolicPlanValidation]
    output_directory: Path


def _run_guarded_replan(
    *,
    meta_domain: Mapping[str, object],
    problem: ProblemView,
    contract: PhysicalSemanticContract,
    output_directory: Path,
) -> _GuardedReplan:
    """Compile guards, invoke the planner, and bind three certificates."""

    guarded_meta, guarded_problem, stackable = compile_stack_affordance_guard(
        meta_domain=meta_domain,
        problem=problem,
        contract=contract,
    )
    output_directory.mkdir()
    guarded_meta_path = output_directory / "meta_domain.json"
    guarded_problem_path = output_directory / "candidate_problem.json"
    save_domain(
        guarded_meta["predicates"],
        guarded_meta["operators"],
        guarded_meta_path,
    )
    _save_problem_view(guarded_problem, guarded_problem_path)
    _write_json(
        output_directory / "guard_report.json",
        {
            "schema_version": "physemrepair-affordance-guard-report-v1",
            "stackable_objects": sorted(stackable),
            "guarded_actions": [
                *contract.stack_action_names,
                *contract.unstack_action_names,
            ],
        },
    )
    best_plan = planning(
        guarded_meta_path,
        [_problem_tuple(guarded_problem)],
        output_directory / "planner",
    )
    if best_plan is None:
        return _GuardedReplan(
            meta_domain=guarded_meta,
            problem=guarded_problem,
            stackable_objects=stackable,
            plan_path=None,
            plan=None,
            graph_certificate=None,
            invariant_validation=None,
            symbolic_validation=None,
            output_directory=output_directory,
        )

    plan_path = Path(best_plan)
    plan = parse_plan_text(plan_path.read_text(encoding="utf-8"))
    graph = certify_graph_plan(
        problem=problem,
        plan=plan,
        contract=contract,
    )
    invariant = validate_plan_physical_invariants(
        problem=problem,
        plan=plan,
        contract=contract,
    )
    symbolic = validate_symbolic_plan(
        meta_domain=guarded_meta,
        problem=guarded_problem,
        plan=plan,
    )
    _write_json(
        output_directory / "candidate_validation.json",
        _validation_payload(
            graph=graph,
            invariant=invariant,
            symbolic=symbolic,
        ),
    )
    return _GuardedReplan(
        meta_domain=guarded_meta,
        problem=guarded_problem,
        stackable_objects=stackable,
        plan_path=plan_path,
        plan=plan,
        graph_certificate=graph,
        invariant_validation=invariant,
        symbolic_validation=symbolic,
        output_directory=output_directory,
    )


def _write_visual_recertification(
    *,
    result: VisualGroundingRecertificationResult,
    output_directory: Path,
    source_observation: Optional[
        VisualGroundingObservation
    ] = None,
    region_vlm_calls: int = 0,
    relation_graph_vlm_calls: int = 0,
    relation_graph_observation_reused: bool = False,
) -> None:
    """Persist every binding used by visual re-certification."""

    if (
        source_observation is not None
        and semantic_sha256(source_observation)
        != result.source_observation_semantic_sha256
    ):
        raise ValueError(
            "recertification artifact observation binding mismatch"
        )
    artifacts = {
        "full_request.json": result.full_request,
        "full_geometry_certificate.json": (
            result.full_geometry_certificate
        ),
        "instruction_initial_compilation.json": (
            result.instruction_initial_compilation
        ),
        "instruction_evidence_binding.json": (
            result.instruction_evidence_binding
        ),
        "request.json": result.request,
        "geometry_certificate.json": result.geometry_certificate,
        "evidence_projection.json": result.evidence_projection,
        "relation_review_eligibility.json": (
            result.relation_review_eligibility
        ),
        "projected_certificate.json": (
            result.projected_certificate
        ),
        "certificate.json": result.certificate,
        "evidence_certificate.json": result.evidence_certificate,
    }
    if result.relation_fusion is not None:
        artifacts["relation_fusion.json"] = result.relation_fusion
    for name, artifact in artifacts.items():
        _write_json(
            output_directory / name,
            artifact.model_dump(mode="json"),
        )
    _write_json(
        output_directory / "call_accounting.json",
        {
            "schema_version": (
                "unidomain-visual-grounding-accounting-v1"
            ),
            "actual_vlm_calls": (
                region_vlm_calls + relation_graph_vlm_calls
            ),
            "region_vlm_calls": region_vlm_calls,
            "relation_graph_vlm_calls": (
                relation_graph_vlm_calls
            ),
            # The generic status always mirrors certificate.json, which is
            # the strict full-request certificate used by release.
            "certificate_status": result.certificate.status,
            "visual_certificate_status": result.certificate.status,
            "projected_visual_certificate_status": (
                result.projected_certificate.status
            ),
            "evidence_certificate_status": (
                result.evidence_certificate.status
            ),
            "observation_reused": (
                source_observation is not None
                and region_vlm_calls == 0
            ),
            "observation_refreshed": region_vlm_calls > 0,
            "source_observation_semantic_sha256": (
                None
                if source_observation is None
                else semantic_sha256(source_observation)
            ),
            "full_request_semantic_sha256": (
                semantic_sha256(result.full_request)
            ),
            "relation_graph_upgrade_reused": (
                relation_graph_observation_reused
            ),
        },
    )


def _build_scene_relation_region_request(
    *,
    request: VisualRegionRequest,
    reconciliation: SceneSurfaceReconciliationResult,
    claim_request: Optional[VisualGroundingRequest] = None,
    certificate: Optional[VisualGroundingCertificate] = None,
) -> tuple[VisualRegionRequest, list[str]]:
    """Remove only geometry-verified non-root stack members from a review.

    The remaining roster is still edge blind: it preserves every
    action-relevant entity and fixture from the original visual request except
    for internal chain members whose consecutive contacts were already proved
    by complete, strong pixel boxes and already PASS full-geometry claims.
    Candidate edges are never exposed to the relation model; this check only
    prevents pruning an entity that is still needed to review a blocker.
    """

    if (claim_request is None) != (certificate is None):
        raise ValueError(
            "claim request and certificate must be supplied together"
        )
    result_by_id = (
        {}
        if certificate is None
        else {
            result.claim_id: result
            for result in certificate.claim_results
        }
    )
    claim_by_edge = (
        {}
        if claim_request is None
        else {
            (claim.subject, claim.target): claim.claim_id
            for claim in claim_request.claims
            if claim.kind == "direct_support"
            and claim.target is not None
        }
    )
    if (
        claim_request is not None
        and certificate is not None
        and (
            certificate.request_sha256
            != semantic_sha256(claim_request)
            or set(certificate.claim_ids)
            != {
                claim.claim_id
                for claim in claim_request.claims
            }
        )
    ):
        raise ValueError(
            "full geometry certificate targets another claim request"
        )

    verified_internal_members: set[str] = set()
    unresolved_chain_entities: set[str] = set()
    for chain in reconciliation.chain_results:
        selected = chain.selected_top_to_bottom
        if (
            selected is None
            or chain.disposition not in {"KEPT", "REORDERED"}
            or len(chain.contacts) != len(selected) - 1
            or any(contact.status != "SUPPORTED" for contact in chain.contacts)
        ):
            continue
        verified_internal_members.update(selected[:-1])
        if certificate is not None:
            for contact in chain.contacts:
                claim_id = claim_by_edge.get(
                    (contact.upper, contact.lower)
                )
                if (
                    claim_id is None
                    or result_by_id[claim_id].status != "PASS"
                ):
                    unresolved_chain_entities.update(
                        {contact.upper, contact.lower}
                    )

    requested_roots = set(reconciliation.relation_review_subject_ids)
    source_ids = {entity.object_id for entity in request.entities}
    unknown_roots = requested_roots.difference(source_ids)
    if unknown_roots:
        raise ValueError(
            "scene relation review roots are absent from the frozen visual "
            f"roster: {sorted(unknown_roots)}"
        )
    verified_internal_members.difference_update(requested_roots)
    verified_internal_members.difference_update(
        unresolved_chain_entities
    )
    selected_entities = [
        entity
        for entity in request.entities
        if entity.object_id not in verified_internal_members
    ]
    if not selected_entities:
        raise ValueError("scene relation review roster cannot be empty")
    targeted = VisualRegionRequest.model_validate(
        request.model_copy(
            update={"entities": selected_entities}
        ).model_dump(mode="json")
    )
    return targeted, sorted(verified_internal_members)


def _relation_request_covers_region_request(
    *,
    relation_request: RelationGraphRequest,
    expected: VisualRegionRequest,
) -> bool:
    """Return whether bound relation evidence covers a new targeted roster."""

    if (
        relation_request.image != expected.image
        or relation_request.gravity_axis != expected.gravity_axis
    ):
        return False
    available = {
        entity.object_id: set(entity.type_predicates)
        for entity in relation_request.entities
    }
    return all(
        entity.object_id in available
        and available[entity.object_id]
        == set(entity.type_predicates)
        for entity in expected.entities
    )


@dataclass(frozen=True)
class _VisualRecertificationPreparation:
    result: VisualGroundingRecertificationResult
    observation: VisualGroundingObservation
    quality_context: RelationReviewQualityContext
    normalized_image_path: Optional[Path]
    missing_entity_ids: list[str]
    region_refresh_attempted: bool
    region_refresh_succeeded: bool
    region_refresh_vlm_calls: int


def _prepare_visual_recertification(
    *,
    problem: ProblemView,
    plan: list[PlanStep],
    contract: PhysicalSemanticContract,
    policy: VisualGroundingPolicy,
    observation: VisualGroundingObservation,
    quality_context: RelationReviewQualityContext,
    instruction: str,
    source_image_path: Paths,
    normalized_image_path: Optional[Path],
    agent: StructuredReviewAgent,
    output_directory: Path,
    max_attempts: int,
) -> _VisualRecertificationPreparation:
    """Refresh regions once when a replan introduces new causal entities."""

    result = recertify_visual_grounding_observation(
        problem=problem,
        plan=plan,
        contract=contract,
        policy=policy,
        observation=observation,
        quality_context=quality_context,
        instruction=instruction,
    )
    observed_ids = {
        entity.object_id for entity in observation.entities
    }
    required_ids = {
        entity.object_id for entity in result.full_request.entities
    }
    missing_ids = sorted(required_ids.difference(observed_ids))
    if not missing_ids:
        return _VisualRecertificationPreparation(
            result=result,
            observation=observation,
            quality_context=quality_context,
            normalized_image_path=normalized_image_path,
            missing_entity_ids=[],
            region_refresh_attempted=False,
            region_refresh_succeeded=False,
            region_refresh_vlm_calls=0,
        )

    refresh = run_visual_grounding_stage(
        problem=problem,
        plan=plan,
        contract=contract,
        policy=policy,
        source_image_path=source_image_path,
        agent=agent,
        output_directory=output_directory,
        max_attempts=max_attempts,
        instruction=instruction,
        run_relation_review=False,
    )
    refreshed_observation = refresh.observation
    refreshed_quality = refresh.relation_review_quality
    if (
        refreshed_observation is None
        or refreshed_quality is None
    ):
        return _VisualRecertificationPreparation(
            result=result,
            observation=observation,
            quality_context=quality_context,
            normalized_image_path=normalized_image_path,
            missing_entity_ids=missing_ids,
            region_refresh_attempted=True,
            region_refresh_succeeded=False,
            region_refresh_vlm_calls=refresh.actual_vlm_calls,
        )
    refreshed_ids = {
        entity.object_id
        for entity in refreshed_observation.entities
    }
    remaining_missing_ids = sorted(
        required_ids.difference(refreshed_ids)
    )
    if remaining_missing_ids:
        return _VisualRecertificationPreparation(
            result=result,
            observation=observation,
            quality_context=quality_context,
            normalized_image_path=normalized_image_path,
            missing_entity_ids=remaining_missing_ids,
            region_refresh_attempted=True,
            region_refresh_succeeded=False,
            region_refresh_vlm_calls=refresh.actual_vlm_calls,
        )
    refreshed_result = recertify_visual_grounding_observation(
        problem=problem,
        plan=plan,
        contract=contract,
        policy=policy,
        observation=refreshed_observation,
        quality_context=refreshed_quality,
        instruction=instruction,
    )
    return _VisualRecertificationPreparation(
        result=refreshed_result,
        observation=refreshed_observation,
        quality_context=refreshed_quality,
        normalized_image_path=refresh.normalized_image_path,
        missing_entity_ids=missing_ids,
        region_refresh_attempted=True,
        region_refresh_succeeded=True,
        region_refresh_vlm_calls=refresh.actual_vlm_calls,
    )


def _visual_certificate_blockers(
    certificate: Optional[VisualGroundingCertificate],
) -> list[str]:
    if certificate is None or certificate.status in {
        "PASS",
        "NOT_APPLICABLE",
    }:
        return []
    blockers = [
        f"visual_certificate:{issue.code}"
        for issue in certificate.issues
    ]
    for result in certificate.claim_results:
        if result.status == "PASS":
            continue
        if result.issues:
            blockers.extend(
                f"{result.claim_id}:{issue.code}"
                for issue in result.issues
            )
        else:
            blockers.append(
                f"{result.claim_id}:{result.status.casefold()}"
            )
    return list(dict.fromkeys(blockers))


def _source_is_verified_passthrough(
    *,
    gate: SelectiveRepairDecision,
    graph: GraphPlanCertificate,
    invariant: PlanInvariantValidation,
    symbolic: SymbolicPlanValidation,
    source_plan_path: Optional[Path],
) -> bool:
    """Permit byte-for-byte passthrough only under all local certificates."""

    return (
        source_plan_path is not None
        and ((gate.route == "passthrough" and graph.status == "PASS") or gate.coverage_only_passthrough_exemption_proven)
        and invariant.valid
        and symbolic.valid
    )


def _validation_payload(
    *,
    graph: GraphPlanCertificate,
    invariant: PlanInvariantValidation,
    symbolic: SymbolicPlanValidation,
) -> Mapping[str, object]:
    return {
        "graph_certificate": graph.model_dump(mode="json"),
        "physical_invariant_validation": invariant.model_dump(mode="json"),
        "symbolic_plan_validation": symbolic.model_dump(mode="json"),
    }


def run_physem_repair(
    *,
    instruction: str,
    image_path: Paths,
    meta_domain_path: Paths,
    problem_path: Paths,
    source_plan_path: Optional[Paths],
    first_pass_problem_path: Optional[Paths],
    llm_agent: StructuredReviewAgent,
    output_directory: Paths,
    contract_path: Optional[Paths] = None,
    enable_visual_review: bool = True,
    review_max_attempts: int = 3,
    review_min_confidence: float = 0.80,
    require_visual_grounding: bool = True,
    visual_grounding_policy_path: Optional[Paths] = None,
    visual_grounding_max_attempts: int = 3,
) -> PhySemRepairOutcome:
    """Verify one planner candidate, selectively repair it, and fail closed.

    A source plan is returned without modification only when the graph gate and
    independent invariant check both pass.  Every other route either produces a
    newly planned candidate from a guarded domain and accepts it after all
    certificates pass, or returns no accepted plan.  Non-passthrough
    candidates require a visual ``PASS`` by default.  Setting
    ``require_visual_grounding=False`` is an explicit legacy three-certificate
    release mode; a visual-review route is never silently converted into it.
    """

    if review_max_attempts < 1:
        raise ValueError("review_max_attempts must be positive")
    if visual_grounding_max_attempts < 1:
        raise ValueError("visual_grounding_max_attempts must be positive")
    if not 0.0 <= review_min_confidence <= 1.0:
        raise ValueError("review_min_confidence must be in [0, 1]")
    candidate_release_mode = "four_certificate" if require_visual_grounding else "legacy_three_certificate"

    image = Path(image_path).expanduser().resolve()
    if not image.is_file():
        raise FileNotFoundError(image)
    meta_path = Path(meta_domain_path).expanduser().resolve()
    candidate_problem_path = Path(problem_path).expanduser().resolve()
    if not meta_path.is_file():
        raise FileNotFoundError(meta_path)
    if not candidate_problem_path.is_file():
        raise FileNotFoundError(candidate_problem_path)
    original_plan_path = None if source_plan_path is None else Path(source_plan_path).expanduser().resolve()
    if original_plan_path is not None and not original_plan_path.is_file():
        raise FileNotFoundError(original_plan_path)

    output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    contract = _load_contract(contract_path)
    visual_policy = load_visual_grounding_policy(visual_grounding_policy_path)
    meta_domain = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta_domain, dict):
        raise ValueError("Meta-domain JSON must be an object")
    domain_predicates = meta_domain.get("predicates")
    if not isinstance(domain_predicates, dict):
        raise ValueError("Meta-domain has no predicate dictionary")
    candidate_problem_bytes = candidate_problem_path.read_bytes()
    problem = parse_problem_json_text(candidate_problem_bytes.decode("utf-8"))
    source_plan_bytes = None if original_plan_path is None else original_plan_path.read_bytes()
    source_plan = [] if source_plan_bytes is None else parse_plan_text(source_plan_bytes.decode("utf-8"))
    first_pass = None
    if first_pass_problem_path is not None:
        retained_path = Path(first_pass_problem_path).expanduser().resolve()
        if not retained_path.is_file():
            raise FileNotFoundError(retained_path)
        first_pass = parse_problem_json_text(retained_path.read_text(encoding="utf-8"))

    gate = decide_selective_repair(
        instruction=instruction,
        problem=problem,
        plan=source_plan,
        contract=contract,
        first_pass_problem=first_pass,
    )
    source_graph = certify_graph_plan(
        problem=problem,
        plan=source_plan,
        contract=contract,
    )
    source_invariant = validate_plan_physical_invariants(
        problem=problem,
        plan=source_plan,
        contract=contract,
    )
    source_symbolic = validate_symbolic_plan(
        meta_domain=meta_domain,
        problem=problem,
        plan=source_plan,
    )
    _write_json(
        output / "route_decision_initial.json",
        gate.model_dump(mode="json"),
    )
    _write_json(output / "route_decision.json", gate.model_dump(mode="json"))
    _write_json(
        output / "source_validation.json",
        _validation_payload(
            graph=source_graph,
            invariant=source_invariant,
            symbolic=source_symbolic,
        ),
    )

    if _source_is_verified_passthrough(
        gate=gate,
        graph=source_graph,
        invariant=source_invariant,
        symbolic=source_symbolic,
        source_plan_path=original_plan_path,
    ):
        visual_request = not_applicable_visual_request()
        visual_certificate = certify_visual_grounding(
            request=visual_request,
            observation=None,
            policy=visual_policy,
        )
        problem_preserved_byte_for_byte = candidate_problem_path.read_bytes() == candidate_problem_bytes
        plan_preserved_byte_for_byte = (
            original_plan_path is not None
            and source_plan_bytes is not None
            and original_plan_path.read_bytes() == source_plan_bytes
        )
        if not all_acceptance_certificates_pass(
            exact_pddl_valid=source_symbolic.valid,
            physical_invariant_valid=source_invariant.valid,
            graph_plan_status=source_graph.status,
            visual_grounding_status=visual_certificate.status,
            repair_route=gate.route,
            problem_preserved_byte_for_byte=problem_preserved_byte_for_byte,
            plan_preserved_byte_for_byte=plan_preserved_byte_for_byte,
            coverage_only_passthrough_exemption_proven=(gate.coverage_only_passthrough_exemption_proven),
        ):
            raise ValueError("Byte-exact passthrough failed the bound acceptance policy")
        _write_json(
            output / "visual_grounding" / "request.json",
            visual_request.model_dump(mode="json"),
        )
        _write_json(
            output / "visual_grounding" / "certificate.json",
            visual_certificate.model_dump(mode="json"),
        )
        report = {
            "schema_version": "physemrepair-online-result-v1",
            "accepted": True,
            "disposition": "verified_exact_passthrough",
            "repair_route": gate.route,
            "requested_visual_reviews": [],
            "source_plan_preserved_byte_for_byte": (plan_preserved_byte_for_byte),
            "source_problem_preserved_byte_for_byte": (problem_preserved_byte_for_byte),
            "source_graph_status": source_graph.status,
            "source_invariant_valid": source_invariant.valid,
            "source_symbolic_valid": source_symbolic.valid,
            "coverage_only_passthrough_exemption_proven": (gate.coverage_only_passthrough_exemption_proven),
            "candidate_graph_status": source_graph.status,
            "candidate_invariant_valid": source_invariant.valid,
            "candidate_symbolic_valid": source_symbolic.valid,
            "visual_grounding_required": False,
            "visual_grounding_status": visual_certificate.status,
            "release_mode": "byte_exact_passthrough",
            "call_accounting": {
                "semantic_review_vlm_calls": 0,
                "visual_grounding_vlm_calls": 0,
                "total_extra_vlm_calls": 0,
            },
        }
        _write_json(output / "result.json", report)
        return PhySemRepairOutcome(
            accepted_plan_path=original_plan_path,
            accepted_problem=problem,
            gate=gate,
            source_graph_certificate=source_graph,
            source_invariant_validation=source_invariant,
            source_symbolic_validation=source_symbolic,
            disposition="verified_exact_passthrough",
            output_directory=output,
            visual_grounding_certificate=visual_certificate,
            visual_grounding_vlm_calls=0,
        )

    requested_reviews = set(gate.extra_vlm_stages)
    if gate.route == "blocked_invalid_artifact":
        _write_json(
            output / "result.json",
            {
                "schema_version": "physemrepair-online-result-v1",
                "accepted": False,
                "disposition": "blocked_invalid_artifact",
                "repair_route": gate.route,
                "requested_visual_reviews": [],
                "source_plan_preserved_byte_for_byte": False,
                "source_graph_status": source_graph.status,
                "source_invariant_valid": source_invariant.valid,
                "source_symbolic_valid": source_symbolic.valid,
                "blockers": gate.reasons,
                "release_mode": candidate_release_mode,
                "call_accounting": {
                    "semantic_review_vlm_calls": 0,
                    "visual_grounding_vlm_calls": 0,
                    "total_extra_vlm_calls": 0,
                },
            },
        )
        return PhySemRepairOutcome(
            accepted_plan_path=None,
            accepted_problem=None,
            gate=gate,
            source_graph_certificate=source_graph,
            source_invariant_validation=source_invariant,
            source_symbolic_validation=source_symbolic,
            disposition="blocked_invalid_artifact",
            output_directory=output,
        )
    if requested_reviews and not enable_visual_review:
        _write_json(
            output / "result.json",
            {
                "schema_version": "physemrepair-online-result-v1",
                "accepted": False,
                "disposition": "visual_review_required",
                "repair_route": gate.route,
                "requested_visual_reviews": sorted(requested_reviews),
                "source_plan_preserved_byte_for_byte": False,
                "source_graph_status": source_graph.status,
                "source_invariant_valid": source_invariant.valid,
                "source_symbolic_valid": source_symbolic.valid,
                "release_mode": candidate_release_mode,
                "call_accounting": {
                    "semantic_review_vlm_calls": 0,
                    "visual_grounding_vlm_calls": 0,
                    "total_extra_vlm_calls": 0,
                },
            },
        )
        raise PhySemRepairReviewRequiredError(
            "PhySemRepair requires visual review stages: " + ", ".join(sorted(requested_reviews))
        )

    deterministic_initial_applied = gate.deterministic_initial is not None
    deterministic_goal_applied = gate.deterministic_goal is not None
    base_problem = ProblemView(
        objects=list(problem.objects),
        init=list(problem.init if gate.deterministic_initial is None else gate.deterministic_initial),
        goal=list(problem.goal if gate.deterministic_goal is None else gate.deterministic_goal),
    )
    review_predicates = predicate_descriptors(domain_predicates)

    def review_abstention(
        *,
        disposition: str,
        error: StructuredReviewValidationError,
    ) -> PhySemRepairOutcome:
        review_directories = {
            "goal_review": output / "reviews" / "goal",
            "physical_review": output / "reviews" / "physical",
        }
        semantic_review_vlm_calls = sum(
            structured_stage_attempt_count(review_directories[stage]) for stage in requested_reviews
        )
        _write_json(
            output / "result.json",
            {
                "schema_version": "physemrepair-online-result-v1",
                "accepted": False,
                "disposition": disposition,
                "repair_route": gate.route,
                "requested_visual_reviews": sorted(requested_reviews),
                "source_plan_preserved_byte_for_byte": False,
                "source_graph_status": source_graph.status,
                "source_invariant_valid": source_invariant.valid,
                "source_symbolic_valid": source_symbolic.valid,
                "blockers": [str(error)],
                "release_mode": candidate_release_mode,
                "call_accounting": {
                    "semantic_review_vlm_calls": semantic_review_vlm_calls,
                    "visual_grounding_vlm_calls": 0,
                    "total_extra_vlm_calls": semantic_review_vlm_calls,
                },
            },
        )
        return PhySemRepairOutcome(
            accepted_plan_path=None,
            accepted_problem=None,
            gate=gate,
            source_graph_certificate=source_graph,
            source_invariant_validation=source_invariant,
            source_symbolic_validation=source_symbolic,
            disposition=disposition,
            output_directory=output,
        )

    goal_input = None
    goal_stage = None
    if "goal_review" in requested_reviews:
        goal_input = build_goal_review_input(
            problem=base_problem,
            instruction=instruction,
            contract=contract,
            domain_predicates=domain_predicates,
        )

        def validate_goal_candidate(
            candidate: GoalStateReview,
        ):
            return goal_review_validation_feedback(
                problem=base_problem,
                contract=contract,
                predicate_descriptors=review_predicates,
                goal_input=goal_input,
                goal_review=candidate,
                min_confidence=review_min_confidence,
            )

        goal_stage_directory = output / "reviews" / "goal"
        try:
            goal_stage = run_structured_stage(
                agent=llm_agent,
                prompt=render_goal_review_prompt(goal_input),
                inference_view=goal_input,
                image_path=image,
                validator=GoalStateReview,
                stage_dir=goal_stage_directory,
                max_attempts=review_max_attempts,
                semantic_validator=validate_goal_candidate,
            )
        except StructuredReviewValidationError as error:
            if not _is_local_validation_exhaustion(goal_stage_directory):
                raise
            return review_abstention(
                disposition="goal_review_abstained",
                error=error,
            )

    physical_subjects = list(gate.physical_subjects)
    if goal_stage is not None:
        goal_conditioned_scope = expand_goal_conditioned_physical_scope(
            problem=base_problem,
            goal_review=goal_stage.validated,
            contract=contract,
            existing_subjects=physical_subjects,
        )
        _write_json(
            output / "identity" / "goal_conditioned_physical_scope.json",
            goal_conditioned_scope.model_dump(mode="json"),
        )
        physical_subjects = list(goal_conditioned_scope.subjects_to_review)
        if goal_conditioned_scope.added_subjects:
            requested_reviews.add("physical_review")
            previous_gate = gate
            effective_payload = gate.model_dump(mode="json")
            effective_payload.update(
                {
                    "route": "targeted_joint_review",
                    "physical_subjects": sorted(physical_subjects),
                    "extra_vlm_stages": [
                        "goal_review",
                        "physical_review",
                    ],
                    "locked_components": [
                        "unreviewed_initial_state"
                    ],
                    "reasons": [
                        *gate.reasons,
                        (
                            "goal-conditioned scope authorized a second-stage "
                            "physical review for: "
                            + ", ".join(
                                goal_conditioned_scope.added_subjects
                            )
                        ),
                    ],
                }
            )
            gate = SelectiveRepairDecision.model_validate(
                effective_payload
            )
            goal_review_payload = (
                goal_stage.validated.model_dump_json()
            ).encode("utf-8")
            _write_json(
                output / "route_escalation.json",
                {
                    "schema_version": (
                        "unidomain-goal-conditioned-route-escalation-v1"
                    ),
                    "previous_route": previous_gate.route,
                    "effective_route": gate.route,
                    "added_physical_subjects": (
                        goal_conditioned_scope.added_subjects
                    ),
                    "goal_review_semantic_sha256": hashlib.sha256(
                        goal_review_payload
                    ).hexdigest(),
                    "actual_extra_vlm_stages": (
                        gate.extra_vlm_stages
                    ),
                },
            )
            _write_json(
                output / "route_decision.json",
                gate.model_dump(mode="json"),
            )

        identity_audit = detect_cross_pass_identity_conflicts(
            final_problem=base_problem,
            first_pass_problem=first_pass,
            goal_review=goal_stage.validated,
        )
        _write_json(
            output / "identity" / "cross_pass_identity_audit.json",
            identity_audit.model_dump(mode="json"),
        )
        if identity_audit.status == "CONFLICT":
            semantic_review_vlm_calls = structured_stage_attempt_count(
                goal_stage.stage_dir
            )
            blockers = [
                *identity_audit.reasons,
                *(
                    conflict.explanation
                    for conflict in identity_audit.conflicts
                ),
            ]
            _write_json(
                output / "result.json",
                {
                    "schema_version": "physemrepair-online-result-v1",
                    "accepted": False,
                    "disposition": "cross_pass_identity_unresolved",
                    "repair_route": gate.route,
                    "requested_visual_reviews": sorted(requested_reviews),
                    "source_plan_preserved_byte_for_byte": False,
                    "source_graph_status": source_graph.status,
                    "source_invariant_valid": source_invariant.valid,
                    "source_symbolic_valid": source_symbolic.valid,
                    "blockers": blockers,
                    "release_mode": candidate_release_mode,
                    "call_accounting": {
                        "semantic_review_vlm_calls": (
                            semantic_review_vlm_calls
                        ),
                        "visual_grounding_vlm_calls": 0,
                        "total_extra_vlm_calls": (
                            semantic_review_vlm_calls
                        ),
                    },
                },
            )
            return PhySemRepairOutcome(
                accepted_plan_path=None,
                accepted_problem=None,
                gate=gate,
                source_graph_certificate=source_graph,
                source_invariant_validation=source_invariant,
                source_symbolic_validation=source_symbolic,
                disposition="cross_pass_identity_unresolved",
                output_directory=output,
            )

    physical_input = None
    physical_stage = None
    if "physical_review" in requested_reviews:
        physical_input = build_physical_review_input(
            problem=base_problem,
            plan=source_plan,
            contract=contract,
            domain_predicates=domain_predicates,
            subjects_to_review=physical_subjects,
        )

        def validate_physical_candidate(
            candidate: PhysicalStateReview,
        ):
            result = reconstruct_problem(
                problem=base_problem,
                plan=source_plan,
                contract=contract,
                predicate_descriptors=review_predicates,
                physical_input=physical_input,
                physical_review=candidate,
                goal_input=goal_input,
                goal_review=(None if goal_stage is None else goal_stage.validated),
                min_confidence=review_min_confidence,
            )
            return result.blockers

        physical_stage_directory = output / "reviews" / "physical"
        try:
            physical_stage = run_structured_stage(
                agent=llm_agent,
                prompt=render_physical_review_prompt(physical_input),
                inference_view=physical_input,
                image_path=image,
                validator=PhysicalStateReview,
                stage_dir=physical_stage_directory,
                max_attempts=review_max_attempts,
                semantic_validator=validate_physical_candidate,
            )
        except StructuredReviewValidationError as error:
            if not _is_local_validation_exhaustion(physical_stage_directory):
                raise
            return review_abstention(
                disposition="physical_review_abstained",
                error=error,
            )

    semantic_review_vlm_calls = sum(
        structured_stage_attempt_count(stage.stage_dir) for stage in (goal_stage, physical_stage) if stage is not None
    )

    if goal_stage is not None or physical_stage is not None:
        reconstruction = reconstruct_problem(
            problem=base_problem,
            plan=source_plan,
            contract=contract,
            predicate_descriptors=review_predicates,
            physical_input=physical_input,
            physical_review=(None if physical_stage is None else physical_stage.validated),
            goal_input=goal_input,
            goal_review=(None if goal_stage is None else goal_stage.validated),
            min_confidence=review_min_confidence,
        )
    else:
        reconstruction = ReconstructionResult(
            schema_version="unidomain-reconstruction-result-v1",
            status=("reconstructed" if (deterministic_initial_applied or deterministic_goal_applied) else "unchanged"),
            problem=base_problem,
            change_log=[
                *(gate.support_projection_changes if deterministic_initial_applied else []),
                *(["compiled_explicit_ordered_goal"] if deterministic_goal_applied else []),
            ],
        )
    _write_json(
        output / "reconstruction_result.json",
        reconstruction.model_dump(mode="json"),
    )

    if reconstruction.problem is None:
        _write_json(
            output / "result.json",
            {
                "schema_version": "physemrepair-online-result-v1",
                "accepted": False,
                "disposition": "review_abstained",
                "repair_route": gate.route,
                "requested_visual_reviews": sorted(requested_reviews),
                "source_plan_preserved_byte_for_byte": False,
                "source_graph_status": source_graph.status,
                "source_invariant_valid": source_invariant.valid,
                "source_symbolic_valid": source_symbolic.valid,
                "blockers": reconstruction.blockers,
                "release_mode": candidate_release_mode,
                "call_accounting": {
                    "semantic_review_vlm_calls": semantic_review_vlm_calls,
                    "visual_grounding_vlm_calls": 0,
                    "total_extra_vlm_calls": semantic_review_vlm_calls,
                },
            },
        )
        return PhySemRepairOutcome(
            accepted_plan_path=None,
            accepted_problem=None,
            gate=gate,
            source_graph_certificate=source_graph,
            source_invariant_validation=source_invariant,
            source_symbolic_validation=source_symbolic,
            disposition="review_abstained",
            output_directory=output,
        )

    # Reassert the gate's component locks at the integration boundary.  The
    # reconstruction validator additionally checks the finer-grained
    # unreviewed physical slice.
    if goal_stage is None and reconstruction.problem.goal != base_problem.goal:
        raise ValueError("A route without goal review changed the locked goal")
    if physical_stage is None and reconstruction.problem.init != base_problem.init:
        raise ValueError("A route without physical review changed the locked initial state")

    guarded_replan = _run_guarded_replan(
        meta_domain=meta_domain,
        problem=reconstruction.problem,
        contract=contract,
        output_directory=output / "guarded_replan",
    )
    if guarded_replan.plan_path is None:
        _write_json(
            output / "result.json",
            {
                "schema_version": "physemrepair-online-result-v1",
                "accepted": False,
                "disposition": "guarded_replan_unsolved",
                "repair_route": gate.route,
                "requested_visual_reviews": sorted(requested_reviews),
                "source_plan_preserved_byte_for_byte": False,
                "source_graph_status": source_graph.status,
                "source_invariant_valid": source_invariant.valid,
                "source_symbolic_valid": source_symbolic.valid,
                "release_mode": candidate_release_mode,
                "call_accounting": {
                    "semantic_review_vlm_calls": semantic_review_vlm_calls,
                    "visual_grounding_vlm_calls": 0,
                    "total_extra_vlm_calls": semantic_review_vlm_calls,
                },
            },
        )
        return PhySemRepairOutcome(
            accepted_plan_path=None,
            accepted_problem=reconstruction.problem,
            gate=gate,
            source_graph_certificate=source_graph,
            source_invariant_validation=source_invariant,
            source_symbolic_validation=source_symbolic,
            disposition="guarded_replan_unsolved",
            output_directory=output,
        )

    best_plan = guarded_replan.plan_path
    repaired_plan = guarded_replan.plan
    candidate_graph = guarded_replan.graph_certificate
    candidate_invariant = guarded_replan.invariant_validation
    candidate_symbolic = guarded_replan.symbolic_validation
    assert best_plan is not None
    assert repaired_plan is not None
    assert candidate_graph is not None
    assert candidate_invariant is not None
    assert candidate_symbolic is not None
    three_certificates_pass = candidate_graph.status == "PASS" and candidate_invariant.valid and candidate_symbolic.valid
    candidate_problem = reconstruction.problem
    visual_certificate = None
    evidence_certificate = None
    visual_grounding_vlm_calls = 0
    scene_surface_result: Optional[
        SceneSurfaceReconciliationResult
    ] = None
    scene_surface_reconstruction_succeeded = False
    scene_surface_replan_attempted = False
    scene_surface_replan_solved = False
    scene_surface_recertified = False
    scene_surface_region_refresh_attempted = False
    scene_surface_region_refresh_succeeded = False
    scene_surface_region_refresh_missing_entity_ids: list[str] = []
    terminal_rejection: Optional[str] = None
    if require_visual_grounding and three_certificates_pass and gate.plan_only_visual_exemption_proven:
        visual_request = not_applicable_visual_request()
        visual_certificate = certify_visual_grounding(
            request=visual_request,
            observation=None,
            policy=visual_policy,
        )
        evidence_certificate = visual_certificate
        _write_json(
            output / "visual_grounding" / "request.json",
            visual_request.model_dump(mode="json"),
        )
        _write_json(
            output / "visual_grounding" / "certificate.json",
            visual_certificate.model_dump(mode="json"),
        )
        _write_json(
            output / "visual_grounding" / "call_accounting.json",
            {
                "schema_version": ("unidomain-visual-grounding-accounting-v1"),
                "actual_vlm_calls": 0,
                "certificate_status": visual_certificate.status,
                "semantic_review_vlm_calls_included": False,
                "exemption": "locked_state_goal_two_pass_agreement",
            },
        )
        accepted = all_acceptance_certificates_pass(
            exact_pddl_valid=candidate_symbolic.valid,
            physical_invariant_valid=candidate_invariant.valid,
            graph_plan_status=candidate_graph.status,
            visual_grounding_status=visual_certificate.status,
            repair_route=gate.route,
            problem_preserved_byte_for_byte=False,
            plan_preserved_byte_for_byte=False,
            plan_only_replan_visual_exemption_proven=True,
        )
    elif require_visual_grounding and three_certificates_pass:
        relation_review_deferred = bool(
            physical_stage is not None
            and physical_stage.validated.ordered_support_chains
        )
        visual_result = run_visual_grounding_stage(
            problem=reconstruction.problem,
            plan=repaired_plan,
            contract=contract,
            policy=visual_policy,
            source_image_path=image,
            agent=llm_agent,
            output_directory=output / "visual_grounding",
            max_attempts=visual_grounding_max_attempts,
            instruction=instruction,
            run_relation_review=not relation_review_deferred,
        )
        visual_certificate = visual_result.certificate
        evidence_certificate = getattr(
            visual_result,
            "evidence_certificate",
            visual_certificate,
        )
        visual_grounding_vlm_calls = visual_result.actual_vlm_calls
        observation = getattr(visual_result, "observation", None)
        quality_context = getattr(
            visual_result,
            "relation_review_quality",
            None,
        )
        initial_relation_stage = getattr(
            visual_result,
            "relation_graph_result",
            None,
        )
        scene_relation_observation = (
            None
            if initial_relation_stage is None
            else initial_relation_stage.observation
        )
        scene_relation_request = (
            None
            if (
                initial_relation_stage is None
                or initial_relation_stage.observation is None
            )
            else initial_relation_stage.request
        )
        adaptive_color_regions = getattr(
            visual_result,
            "adaptive_color_regions",
            None,
        )
        if (
            physical_input is not None
            and physical_stage is not None
            and observation is not None
            and visual_certificate.status != "PASS"
        ):
            if quality_context is None:
                terminal_rejection = (
                    "scene_surface_quality_context_unavailable"
                )
            else:
                scene_surface_result = reconcile_scene_root_supports(
                    review_input=physical_input,
                    review=physical_stage.validated,
                    observation=observation,
                    quality_context=quality_context,
                    contract=contract,
                    visual_policy=visual_policy,
                    adaptive_color_regions=adaptive_color_regions,
                    relation_request=scene_relation_request,
                    relation_observation=(
                        scene_relation_observation
                    ),
                )
                deferred_relation_eligible = bool(
                    relation_review_deferred
                    and visual_result
                    .relation_review_eligibility
                    .should_run_relation_review
                )
                full_result_by_id = {
                    result.claim_id: result
                    for result in (
                        visual_result
                        .full_geometry_certificate
                        .claim_results
                    )
                }
                scene_root_subject_ids = set(
                    scene_surface_result
                    .relation_review_subject_ids
                )
                scene_root_exempt_claim_ids = {
                    claim.claim_id
                    for claim in visual_result.full_request.claims
                    if (
                        claim.kind
                        in {"direct_support", "floor_support"}
                        and claim.subject in scene_root_subject_ids
                        and full_result_by_id[
                            claim.claim_id
                        ].status
                        != "PASS"
                    )
                }
                scene_root_exempt_subject_ids = {
                    claim.subject
                    for claim in visual_result.full_request.claims
                    if claim.claim_id
                    in scene_root_exempt_claim_ids
                }
                scene_relation_reviewable = bool(
                    relation_review_deferred
                    and scene_surface_result.status == "ABSTAINED"
                    and scene_surface_result
                    .relation_review_recommended
                    and scene_root_exempt_subject_ids
                    == scene_root_subject_ids
                    and all_visual_relation_blockers_reviewable_except(
                        request=visual_result.full_request,
                        base_certificate=(
                            visual_result
                            .full_geometry_certificate
                        ),
                        policy=visual_policy,
                        exempt_claim_ids=(
                            scene_root_exempt_claim_ids
                        ),
                        quality_context=quality_context,
                    )
                )
                if (
                    scene_relation_observation is None
                    and (
                        scene_relation_reviewable
                        or (
                            deferred_relation_eligible
                            and scene_surface_result.status
                            in {"UNCHANGED", "NOT_APPLICABLE"}
                        )
                    )
                ):
                    _write_json(
                        output
                        / "scene_surface_reconciliation_pre_relation.json",
                        scene_surface_result.model_dump(mode="json"),
                    )
                    (
                        targeted_relation_request,
                        excluded_internal_members,
                    ) = _build_scene_relation_region_request(
                        request=visual_result.region_request,
                        reconciliation=scene_surface_result,
                        claim_request=visual_result.full_request,
                        certificate=(
                            visual_result
                            .full_geometry_certificate
                        ),
                    )
                    _write_json(
                        output / "scene_relation_targeting.json",
                        {
                            "schema_version": (
                                "physemrepair-scene-relation-targeting-v1"
                            ),
                            "basis": (
                                "strong_chain_contacts_and_full_geometry_pass"
                            ),
                            "source_entity_ids": [
                                entity.object_id
                                for entity in (
                                    visual_result
                                    .region_request.entities
                                )
                            ],
                            "excluded_verified_internal_chain_members": (
                                excluded_internal_members
                            ),
                            "selected_entity_ids": [
                                entity.object_id
                                for entity in (
                                    targeted_relation_request.entities
                                )
                            ],
                            "requested_scene_root_ids": (
                                scene_surface_result
                                .relation_review_subject_ids
                            ),
                            "scene_root_exempt_claim_ids": sorted(
                                scene_root_exempt_claim_ids
                            ),
                            "non_scene_blockers_reviewable": (
                                scene_relation_reviewable
                                or deferred_relation_eligible
                            ),
                        },
                    )
                    scene_relation_stage = run_relation_graph_stage(
                        request=targeted_relation_request,
                        image_path=visual_result.normalized_image_path,
                        agent=llm_agent,
                        output_directory=(
                            output / "scene_relation_graph_stage"
                        ),
                        max_attempts=visual_grounding_max_attempts,
                    )
                    visual_grounding_vlm_calls += (
                        scene_relation_stage.actual_vlm_calls
                    )
                    scene_relation_observation = (
                        scene_relation_stage.observation
                    )
                    scene_relation_request = (
                        None
                        if scene_relation_observation is None
                        else scene_relation_stage.request
                    )
                    if (
                        scene_relation_observation is not None
                        and scene_surface_result.status
                        == "ABSTAINED"
                    ):
                        scene_surface_result = (
                            reconcile_scene_root_supports(
                                review_input=physical_input,
                                review=physical_stage.validated,
                                observation=observation,
                                quality_context=quality_context,
                                contract=contract,
                                visual_policy=visual_policy,
                                adaptive_color_regions=(
                                    adaptive_color_regions
                                ),
                                relation_request=(
                                    scene_relation_request
                                ),
                                relation_observation=(
                                    scene_relation_observation
                                ),
                            )
                        )
                _write_json(
                    output / "scene_surface_reconciliation.json",
                    scene_surface_result.model_dump(mode="json"),
                )
                if (
                    scene_relation_observation is not None
                    and scene_surface_result.status
                    in {"UNCHANGED", "NOT_APPLICABLE"}
                ):
                    deferred_recertification = (
                        recertify_visual_grounding_observation(
                            problem=candidate_problem,
                            plan=repaired_plan,
                            contract=contract,
                            policy=visual_policy,
                            observation=observation,
                            quality_context=quality_context,
                            instruction=instruction,
                        )
                    )
                    if (
                        deferred_recertification
                        .relation_review_eligibility
                        .should_run_relation_review
                    ):
                        deferred_recertification = (
                            fuse_visual_recertification_relation(
                                recertification=(
                                    deferred_recertification
                                ),
                                observation=observation,
                                quality_context=quality_context,
                                relation_observation=(
                                    scene_relation_observation
                                ),
                                relation_request=(
                                    scene_relation_request
                                ),
                                policy=visual_policy,
                            )
                        )
                    _write_visual_recertification(
                        result=deferred_recertification,
                        output_directory=(
                            output
                            / "visual_grounding"
                            / "deferred_relation_recertification"
                        ),
                        source_observation=observation,
                        relation_graph_observation_reused=(
                            deferred_recertification
                            .relation_fusion is not None
                            and bool(
                                deferred_recertification
                                .relation_fusion
                                .upgraded_claim_ids
                            )
                        ),
                    )
                    visual_certificate = (
                        deferred_recertification.certificate
                    )
                    evidence_certificate = (
                        deferred_recertification
                        .evidence_certificate
                    )
                    scene_surface_recertified = True
            if (
                scene_surface_result is not None
                and scene_surface_result.status == "ABSTAINED"
            ):
                terminal_rejection = (
                    "scene_surface_reconciliation_abstained"
                )
            elif (
                scene_surface_result is not None
                and scene_surface_result.status == "RECONCILED"
            ):
                assert (
                    scene_surface_result.reconciled_review is not None
                )
                scene_reconstruction = reconstruct_problem(
                    problem=base_problem,
                    plan=source_plan,
                    contract=contract,
                    predicate_descriptors=review_predicates,
                    physical_input=physical_input,
                    physical_review=(
                        scene_surface_result.reconciled_review
                    ),
                    goal_input=goal_input,
                    goal_review=(
                        None
                        if goal_stage is None
                        else goal_stage.validated
                    ),
                    min_confidence=review_min_confidence,
                )
                if scene_reconstruction.problem is not None:
                    scene_reconstruction = (
                        scene_reconstruction.model_copy(
                            update={
                                "change_log": [
                                    *scene_reconstruction.change_log,
                                    *scene_surface_result.change_log,
                                ]
                            }
                        )
                    )
                _write_json(
                    output / "scene_surface_reconstruction.json",
                    scene_reconstruction.model_dump(mode="json"),
                )
                if scene_reconstruction.problem is None:
                    terminal_rejection = (
                        "scene_surface_reconstruction_abstained"
                    )
                else:
                    scene_surface_reconstruction_succeeded = True
                    scene_surface_replan_attempted = True
                    scene_replan = _run_guarded_replan(
                        meta_domain=meta_domain,
                        problem=scene_reconstruction.problem,
                        contract=contract,
                        output_directory=(
                            output / "scene_surface_replan"
                        ),
                    )
                    if scene_replan.plan_path is None:
                        terminal_rejection = (
                            "scene_surface_replan_unsolved"
                        )
                    else:
                        scene_surface_replan_solved = True
                        assert scene_replan.plan is not None
                        assert (
                            scene_replan.graph_certificate is not None
                        )
                        assert (
                            scene_replan.invariant_validation
                            is not None
                        )
                        assert (
                            scene_replan.symbolic_validation is not None
                        )
                        best_plan = scene_replan.plan_path
                        repaired_plan = scene_replan.plan
                        candidate_graph = (
                            scene_replan.graph_certificate
                        )
                        candidate_invariant = (
                            scene_replan.invariant_validation
                        )
                        candidate_symbolic = (
                            scene_replan.symbolic_validation
                        )
                        candidate_problem = (
                            scene_reconstruction.problem
                        )
                        three_certificates_pass = (
                            candidate_graph.status == "PASS"
                            and candidate_invariant.valid
                            and candidate_symbolic.valid
                        )
                        if not three_certificates_pass:
                            terminal_rejection = (
                                "scene_surface_candidate_rejected"
                            )
                        else:
                            recertification_preparation = (
                                _prepare_visual_recertification(
                                    problem=candidate_problem,
                                    plan=repaired_plan,
                                    contract=contract,
                                    policy=visual_policy,
                                    observation=observation,
                                    quality_context=quality_context,
                                    instruction=instruction,
                                    source_image_path=image,
                                    normalized_image_path=getattr(
                                        visual_result,
                                        "normalized_image_path",
                                        None,
                                    ),
                                    agent=llm_agent,
                                    output_directory=(
                                        output
                                        / "scene_surface_replan"
                                        / "visual_region_refresh"
                                    ),
                                    max_attempts=(
                                        visual_grounding_max_attempts
                                    ),
                                )
                            )
                            recertification = (
                                recertification_preparation.result
                            )
                            observation = (
                                recertification_preparation.observation
                            )
                            quality_context = (
                                recertification_preparation
                                .quality_context
                            )
                            recert_normalized_image_path = (
                                recertification_preparation
                                .normalized_image_path
                            )
                            visual_grounding_vlm_calls += (
                                recertification_preparation
                                .region_refresh_vlm_calls
                            )
                            scene_surface_region_refresh_attempted = (
                                recertification_preparation
                                .region_refresh_attempted
                            )
                            scene_surface_region_refresh_succeeded = (
                                recertification_preparation
                                .region_refresh_succeeded
                            )
                            scene_surface_region_refresh_missing_entity_ids = (
                                recertification_preparation
                                .missing_entity_ids
                            )
                            if (
                                scene_surface_region_refresh_attempted
                                and not (
                                    scene_surface_region_refresh_succeeded
                                )
                            ):
                                terminal_rejection = (
                                    "scene_surface_region_refresh_abstained"
                                )
                            relation_graph_vlm_calls = 0
                            relation_graph_observation_reused = False
                            if (
                                terminal_rejection is None
                                and recertification.relation_review_eligibility
                                .should_run_relation_review
                            ):
                                recert_relation_request = (
                                    build_visual_region_request(
                                        recertification.full_request
                                    )
                                )
                                (
                                    recert_relation_request,
                                    recert_excluded_members,
                                ) = (
                                    _build_scene_relation_region_request(
                                        request=(
                                            recert_relation_request
                                        ),
                                        reconciliation=(
                                            scene_surface_result
                                        ),
                                        claim_request=(
                                            recertification
                                            .full_request
                                        ),
                                        certificate=(
                                            recertification
                                            .full_geometry_certificate
                                        ),
                                    )
                                )
                                _write_json(
                                    output
                                    / "scene_surface_replan"
                                    / "visual_recertification"
                                    / "relation_targeting.json",
                                    {
                                        "schema_version": (
                                            "physemrepair-scene-relation-targeting-v1"
                                        ),
                                        "basis": (
                                            "strong_chain_contacts_and_full_geometry_pass"
                                        ),
                                        "excluded_verified_internal_chain_members": (
                                            recert_excluded_members
                                        ),
                                        "selected_entity_ids": [
                                            entity.object_id
                                            for entity in (
                                                recert_relation_request
                                                .entities
                                            )
                                        ],
                                    },
                                )
                                can_reuse_relation = bool(
                                    scene_relation_observation
                                    is not None
                                    and scene_relation_request
                                    is not None
                                    and _relation_request_covers_region_request(
                                        relation_request=(
                                            scene_relation_request
                                        ),
                                        expected=(
                                            recert_relation_request
                                        ),
                                    )
                                )
                                if can_reuse_relation:
                                    assert (
                                        scene_relation_observation
                                        is not None
                                    )
                                    assert (
                                        scene_relation_request is not None
                                    )
                                    recertification = (
                                        fuse_visual_recertification_relation(
                                            recertification=(
                                                recertification
                                            ),
                                            observation=observation,
                                            quality_context=(
                                                quality_context
                                            ),
                                            relation_observation=(
                                                scene_relation_observation
                                            ),
                                            relation_request=(
                                                scene_relation_request
                                            ),
                                            policy=visual_policy,
                                        )
                                    )
                                    relation_graph_observation_reused = bool(
                                        recertification
                                        .relation_fusion is not None
                                        and recertification
                                        .relation_fusion
                                        .upgraded_claim_ids
                                    )
                                else:
                                    if (
                                        recert_normalized_image_path
                                        is None
                                    ):
                                        terminal_rejection = (
                                            "scene_surface_relation_image_unavailable"
                                        )
                                    else:
                                        relation_stage = (
                                            run_relation_graph_stage(
                                                request=(
                                                    recert_relation_request
                                                ),
                                                image_path=(
                                                    recert_normalized_image_path
                                                ),
                                                agent=llm_agent,
                                                output_directory=(
                                                    output
                                                    / "scene_surface_replan"
                                                    / "visual_recertification"
                                                    / "relation_graph_stage"
                                                ),
                                                max_attempts=(
                                                    visual_grounding_max_attempts
                                                ),
                                            )
                                        )
                                        relation_graph_vlm_calls = (
                                            relation_stage.actual_vlm_calls
                                        )
                                        visual_grounding_vlm_calls += (
                                            relation_graph_vlm_calls
                                        )
                                        if (
                                            relation_stage.observation
                                            is not None
                                        ):
                                            scene_relation_request = (
                                                relation_stage.request
                                            )
                                            recertification = (
                                                fuse_visual_recertification_relation(
                                                    recertification=(
                                                        recertification
                                                    ),
                                                    observation=(
                                                        observation
                                                    ),
                                                    quality_context=(
                                                        quality_context
                                                    ),
                                                    relation_observation=(
                                                        relation_stage
                                                        .observation
                                                    ),
                                                    relation_request=(
                                                        relation_stage
                                                        .request
                                                    ),
                                                    policy=visual_policy,
                                                )
                                            )
                            _write_visual_recertification(
                                result=recertification,
                                output_directory=(
                                    output
                                    / "scene_surface_replan"
                                    / "visual_recertification"
                                ),
                                source_observation=observation,
                                region_vlm_calls=(
                                    recertification_preparation
                                    .region_refresh_vlm_calls
                                ),
                                relation_graph_vlm_calls=(
                                    relation_graph_vlm_calls
                                ),
                                relation_graph_observation_reused=(
                                    relation_graph_observation_reused
                                ),
                            )
                            visual_certificate = (
                                recertification.certificate
                            )
                            evidence_certificate = (
                                recertification.evidence_certificate
                            )
                            scene_surface_recertified = True
        if terminal_rejection is None:
            accepted = all_acceptance_certificates_pass(
                exact_pddl_valid=candidate_symbolic.valid,
                physical_invariant_valid=candidate_invariant.valid,
                graph_plan_status=candidate_graph.status,
                visual_grounding_status=(
                    visual_certificate.status
                ),
                repair_route=gate.route,
                problem_preserved_byte_for_byte=False,
                plan_preserved_byte_for_byte=False,
            )
        else:
            accepted = False
    elif require_visual_grounding:
        accepted = False
    else:
        accepted = three_certificates_pass
    if terminal_rejection is not None:
        disposition = terminal_rejection
    elif accepted:
        disposition = "verified_guarded_replan" if require_visual_grounding else "legacy_three_certificate_guarded_replan"
    elif three_certificates_pass and require_visual_grounding:
        disposition = "visual_grounding_rejected"
    else:
        disposition = "guarded_candidate_rejected"
    report_blockers = (
        []
        if scene_surface_result is None
        else list(scene_surface_result.blockers)
    )
    if terminal_rejection is not None:
        report_blockers.append(terminal_rejection)
    report_blockers.extend(
        _visual_certificate_blockers(visual_certificate)
    )
    report_blockers = list(dict.fromkeys(report_blockers))
    report = {
        "schema_version": "physemrepair-online-result-v1",
        "accepted": accepted,
        "disposition": disposition,
        "repair_route": gate.route,
        "requested_visual_reviews": sorted(requested_reviews),
        "source_plan_preserved_byte_for_byte": False,
        "source_graph_status": source_graph.status,
        "source_invariant_valid": source_invariant.valid,
        "source_symbolic_valid": source_symbolic.valid,
        "candidate_graph_status": candidate_graph.status,
        "candidate_invariant_valid": candidate_invariant.valid,
        "candidate_symbolic_valid": candidate_symbolic.valid,
        "visual_grounding_required": require_visual_grounding,
        "plan_only_replan_visual_exemption_proven": (gate.plan_only_visual_exemption_proven),
        "visual_grounding_status": (
            None if visual_certificate is None else visual_certificate.status
        ),
        "evidence_grounding_status": (
            None
            if evidence_certificate is None
            else evidence_certificate.status
        ),
        "pixel_visual_certificate_status": (None if visual_certificate is None else visual_certificate.status),
        "scene_surface_reconciliation_status": (
            None
            if scene_surface_result is None
            else scene_surface_result.status
        ),
        "scene_surface_replan_applied": (
            scene_surface_replan_solved
        ),
        "scene_surface_progress": {
            "reconciliation_changed_state": (
                scene_surface_result is not None
                and scene_surface_result.status == "RECONCILED"
            ),
            "reconstruction_succeeded": (
                scene_surface_reconstruction_succeeded
            ),
            "replan_attempted": scene_surface_replan_attempted,
            "replan_solved": scene_surface_replan_solved,
            "recertified": scene_surface_recertified,
            "released": bool(
                accepted and scene_surface_recertified
            ),
        },
        "scene_surface_region_refresh": {
            "attempted": (
                scene_surface_region_refresh_attempted
            ),
            "succeeded": (
                scene_surface_region_refresh_succeeded
            ),
            "missing_entity_ids": (
                scene_surface_region_refresh_missing_entity_ids
            ),
        },
        "blockers": report_blockers,
        "release_mode": candidate_release_mode,
        "call_accounting": {
            "semantic_review_vlm_calls": semantic_review_vlm_calls,
            "visual_grounding_vlm_calls": visual_grounding_vlm_calls,
            "total_extra_vlm_calls": (semantic_review_vlm_calls + visual_grounding_vlm_calls),
        },
    }
    _write_json(output / "result.json", report)
    if accepted:
        _save_problem_view(
            candidate_problem,
            output / "accepted_problem.json",
        )
    return PhySemRepairOutcome(
        accepted_plan_path=Path(best_plan) if accepted else None,
        accepted_problem=candidate_problem if accepted else None,
        gate=gate,
        source_graph_certificate=source_graph,
        source_invariant_validation=source_invariant,
        source_symbolic_validation=source_symbolic,
        disposition=disposition,
        output_directory=output,
        visual_grounding_certificate=visual_certificate,
        evidence_grounding_certificate=evidence_certificate,
        visual_grounding_vlm_calls=visual_grounding_vlm_calls,
    )


__all__ = [
    "PhySemRepairOutcome",
    "PhySemRepairReviewRequiredError",
    "run_physem_repair",
]
