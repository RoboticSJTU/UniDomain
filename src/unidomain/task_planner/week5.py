"""Verification-gated acceptance and selective repair for the task planner.

This module is the online counterpart of the create-only failure-cohort runner.
It deliberately has no task-ID inputs: routing depends only on the instruction,
the two normal perception passes, the candidate problem, and its candidate
plan.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Mapping, Optional

from unidomain.online_repair.acceptance import (
    all_acceptance_certificates_pass,
)
from unidomain.online_repair.affordance_guard import (
    compile_stack_affordance_guard,
)
from unidomain.online_repair.contract import (
    PhysicalSemanticContract,
    load_physical_contract,
)
from unidomain.online_repair.graph_certificate import (
    GraphPlanCertificate,
    certify_graph_plan,
)
from unidomain.online_repair.plan_validation import (
    validate_plan_physical_invariants,
)
from unidomain.online_repair.reconstruction import (
    goal_review_validation_feedback,
    reconstruct_problem,
)
from unidomain.online_repair.review_protocol import (
    build_goal_review_input,
    build_physical_review_input,
    predicate_descriptors,
    render_goal_review_prompt,
    render_physical_review_prompt,
)
from unidomain.online_repair.schemas import (
    GoalStateReview,
    PhysicalStateReview,
    PlanInvariantValidation,
    ProblemView,
    ReconstructionResult,
)
from unidomain.online_repair.selective_gate import (
    SelectiveRepairDecision,
    decide_selective_repair,
)
from unidomain.online_repair.sexpr import (
    parse_plan_text,
    parse_problem_json_text,
)
from unidomain.online_repair.structured_stage import (
    StructuredReviewAgent,
    run_structured_stage,
    structured_stage_attempt_count,
)
from unidomain.online_repair.symbolic_validation import (
    SymbolicPlanValidation,
    validate_symbolic_plan,
)
from unidomain.online_repair.visual_grounding import (
    VisualGroundingCertificate,
    certify_visual_grounding,
    load_visual_grounding_policy,
    not_applicable_visual_request,
)
from unidomain.online_repair.visual_stage import (
    run_visual_grounding_stage,
)
from unidomain.pddl.io import save_domain, save_problem
from unidomain.schemas.typings import Paths
from unidomain.task_planner.planning import planning

_DEFAULT_CONTRACT_RESOURCE = "physical_semantic_contract_v1.json"


class Week5ReviewRequiredError(RuntimeError):
    """The frozen route requests visual evidence but review was disabled."""


@dataclass(frozen=True)
class Week5PlanOutcome:
    """Result returned to the standard task-planner pipeline."""

    accepted_plan_path: Optional[Path]
    accepted_problem: Optional[ProblemView]
    gate: SelectiveRepairDecision
    source_graph_certificate: GraphPlanCertificate
    source_invariant_validation: PlanInvariantValidation
    source_symbolic_validation: SymbolicPlanValidation
    disposition: str
    output_directory: Path
    visual_grounding_certificate: Optional[
        VisualGroundingCertificate
    ] = None
    visual_grounding_vlm_calls: int = 0

    @property
    def accepted(self) -> bool:
        return self.accepted_plan_path is not None


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_canonical_json(value), encoding="utf-8")


def _load_contract(
    contract_path: Optional[Paths],
) -> PhysicalSemanticContract:
    if contract_path is not None:
        return load_physical_contract(contract_path)
    contract_resource = resources.files("unidomain.online_repair").joinpath(
        _DEFAULT_CONTRACT_RESOURCE
    )
    return PhysicalSemanticContract.model_validate_json(
        contract_resource.read_text(encoding="utf-8")
    )


def _goal_expression(problem: ProblemView) -> str:
    return "(and " + " ".join(
        atom.canonical() for atom in problem.goal
    ) + ")"


def _problem_tuple(problem: ProblemView):
    return (
        list(problem.objects),
        [atom.canonical() for atom in problem.init],
        _goal_expression(problem),
    )


def _save_problem_view(problem: ProblemView, path: Path) -> None:
    objects, init, goal = _problem_tuple(problem)
    save_problem(objects, init, goal, path)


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
        and gate.route == "passthrough"
        and graph.status == "PASS"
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


def run_verification_gated_repair(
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
) -> Week5PlanOutcome:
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
    candidate_release_mode = (
        "four_certificate"
        if require_visual_grounding
        else "legacy_three_certificate"
    )

    image = Path(image_path).expanduser().resolve()
    if not image.is_file():
        raise FileNotFoundError(image)
    meta_path = Path(meta_domain_path).expanduser().resolve()
    candidate_problem_path = Path(problem_path).expanduser().resolve()
    if not meta_path.is_file():
        raise FileNotFoundError(meta_path)
    if not candidate_problem_path.is_file():
        raise FileNotFoundError(candidate_problem_path)
    original_plan_path = (
        None
        if source_plan_path is None
        else Path(source_plan_path).expanduser().resolve()
    )
    if original_plan_path is not None and not original_plan_path.is_file():
        raise FileNotFoundError(original_plan_path)

    output = Path(output_directory).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    contract = _load_contract(contract_path)
    visual_policy = load_visual_grounding_policy(
        visual_grounding_policy_path
    )
    meta_domain = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta_domain, dict):
        raise ValueError("Meta-domain JSON must be an object")
    domain_predicates = meta_domain.get("predicates")
    if not isinstance(domain_predicates, dict):
        raise ValueError("Meta-domain has no predicate dictionary")
    candidate_problem_bytes = candidate_problem_path.read_bytes()
    problem = parse_problem_json_text(
        candidate_problem_bytes.decode("utf-8")
    )
    source_plan_bytes = (
        None
        if original_plan_path is None
        else original_plan_path.read_bytes()
    )
    source_plan = (
        []
        if source_plan_bytes is None
        else parse_plan_text(source_plan_bytes.decode("utf-8"))
    )
    first_pass = None
    if first_pass_problem_path is not None:
        retained_path = Path(first_pass_problem_path).expanduser().resolve()
        if not retained_path.is_file():
            raise FileNotFoundError(retained_path)
        first_pass = parse_problem_json_text(
            retained_path.read_text(encoding="utf-8")
        )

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
    _write_json(output / "gate_decision.json", gate.model_dump(mode="json"))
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
        problem_preserved_byte_for_byte = (
            candidate_problem_path.read_bytes() == candidate_problem_bytes
        )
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
            gate_route=gate.route,
            problem_preserved_byte_for_byte=problem_preserved_byte_for_byte,
            plan_preserved_byte_for_byte=plan_preserved_byte_for_byte,
        ):
            raise ValueError(
                "Byte-exact passthrough failed the bound acceptance policy"
            )
        _write_json(
            output / "visual_grounding" / "request.json",
            visual_request.model_dump(mode="json"),
        )
        _write_json(
            output / "visual_grounding" / "certificate.json",
            visual_certificate.model_dump(mode="json"),
        )
        report = {
            "schema_version": "unidomain-week6-online-result-v1",
            "accepted": True,
            "disposition": "verified_exact_passthrough",
            "gate_route": gate.route,
            "requested_visual_reviews": [],
            "source_plan_preserved_byte_for_byte": (
                plan_preserved_byte_for_byte
            ),
            "source_problem_preserved_byte_for_byte": (
                problem_preserved_byte_for_byte
            ),
            "source_graph_status": source_graph.status,
            "source_invariant_valid": source_invariant.valid,
            "source_symbolic_valid": source_symbolic.valid,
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
        return Week5PlanOutcome(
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
                "schema_version": "unidomain-week5-online-result-v1",
                "accepted": False,
                "disposition": "blocked_invalid_artifact",
                "gate_route": gate.route,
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
        return Week5PlanOutcome(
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
                "schema_version": "unidomain-week5-online-result-v1",
                "accepted": False,
                "disposition": "visual_review_required",
                "gate_route": gate.route,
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
        raise Week5ReviewRequiredError(
            "Week5 gate requires visual review stages: "
            + ", ".join(sorted(requested_reviews))
        )

    deterministic_initial_applied = gate.deterministic_initial is not None
    deterministic_goal_applied = gate.deterministic_goal is not None
    base_problem = ProblemView(
        objects=list(problem.objects),
        init=list(
            problem.init
            if gate.deterministic_initial is None
            else gate.deterministic_initial
        ),
        goal=list(
            problem.goal
            if gate.deterministic_goal is None
            else gate.deterministic_goal
        ),
    )
    review_predicates = predicate_descriptors(domain_predicates)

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

        goal_stage = run_structured_stage(
            agent=llm_agent,
            prompt=render_goal_review_prompt(goal_input),
            inference_view=goal_input,
            image_path=image,
            validator=GoalStateReview,
            stage_dir=output / "reviews" / "goal",
            max_attempts=review_max_attempts,
            semantic_validator=validate_goal_candidate,
        )

    physical_input = None
    physical_stage = None
    if "physical_review" in requested_reviews:
        physical_input = build_physical_review_input(
            problem=base_problem,
            plan=source_plan,
            contract=contract,
            domain_predicates=domain_predicates,
            subjects_to_review=gate.physical_subjects,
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
                goal_review=(
                    None
                    if goal_stage is None
                    else goal_stage.validated
                ),
                min_confidence=review_min_confidence,
            )
            return result.blockers

        physical_stage = run_structured_stage(
            agent=llm_agent,
            prompt=render_physical_review_prompt(physical_input),
            inference_view=physical_input,
            image_path=image,
            validator=PhysicalStateReview,
            stage_dir=output / "reviews" / "physical",
            max_attempts=review_max_attempts,
            semantic_validator=validate_physical_candidate,
        )

    semantic_review_vlm_calls = sum(
        structured_stage_attempt_count(stage.stage_dir)
        for stage in (goal_stage, physical_stage)
        if stage is not None
    )

    if goal_stage is not None or physical_stage is not None:
        reconstruction = reconstruct_problem(
            problem=base_problem,
            plan=source_plan,
            contract=contract,
            predicate_descriptors=review_predicates,
            physical_input=physical_input,
            physical_review=(
                None if physical_stage is None else physical_stage.validated
            ),
            goal_input=goal_input,
            goal_review=(
                None if goal_stage is None else goal_stage.validated
            ),
            min_confidence=review_min_confidence,
        )
    else:
        reconstruction = ReconstructionResult(
            schema_version="unidomain-reconstruction-result-v1",
            status=(
                "reconstructed"
                if (
                    deterministic_initial_applied
                    or deterministic_goal_applied
                )
                else "unchanged"
            ),
            problem=base_problem,
            change_log=[
                *(
                    gate.support_projection_changes
                    if deterministic_initial_applied
                    else []
                ),
                *(
                    ["compiled_explicit_ordered_goal"]
                    if deterministic_goal_applied
                    else []
                ),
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
                "schema_version": "unidomain-week5-online-result-v1",
                "accepted": False,
                "disposition": "review_abstained",
                "gate_route": gate.route,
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
        return Week5PlanOutcome(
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
    if (
        physical_stage is None
        and reconstruction.problem.init != base_problem.init
    ):
        raise ValueError(
            "A route without physical review changed the locked initial state"
        )

    guarded_meta, guarded_problem, stackable = compile_stack_affordance_guard(
        meta_domain=meta_domain,
        problem=reconstruction.problem,
        contract=contract,
    )
    guarded_dir = output / "guarded_replan"
    guarded_dir.mkdir()
    guarded_meta_path = guarded_dir / "meta_domain.json"
    guarded_problem_path = guarded_dir / "candidate_problem.json"
    save_domain(
        guarded_meta["predicates"],
        guarded_meta["operators"],
        guarded_meta_path,
    )
    _save_problem_view(guarded_problem, guarded_problem_path)
    _write_json(
        guarded_dir / "guard_report.json",
        {
            "schema_version": "unidomain-week5-guard-report-v1",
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
        guarded_dir / "planner",
    )
    if best_plan is None:
        _write_json(
            output / "result.json",
            {
                "schema_version": "unidomain-week5-online-result-v1",
                "accepted": False,
                "disposition": "guarded_replan_unsolved",
                "gate_route": gate.route,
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
        return Week5PlanOutcome(
            accepted_plan_path=None,
            accepted_problem=reconstruction.problem,
            gate=gate,
            source_graph_certificate=source_graph,
            source_invariant_validation=source_invariant,
            source_symbolic_validation=source_symbolic,
            disposition="guarded_replan_unsolved",
            output_directory=output,
        )

    repaired_plan = parse_plan_text(
        Path(best_plan).read_text(encoding="utf-8")
    )
    candidate_graph = certify_graph_plan(
        problem=reconstruction.problem,
        plan=repaired_plan,
        contract=contract,
    )
    candidate_invariant = validate_plan_physical_invariants(
        problem=reconstruction.problem,
        plan=repaired_plan,
        contract=contract,
    )
    candidate_symbolic = validate_symbolic_plan(
        meta_domain=guarded_meta,
        problem=guarded_problem,
        plan=repaired_plan,
    )
    _write_json(
        guarded_dir / "candidate_validation.json",
        _validation_payload(
            graph=candidate_graph,
            invariant=candidate_invariant,
            symbolic=candidate_symbolic,
        ),
    )
    three_certificates_pass = (
        candidate_graph.status == "PASS"
        and candidate_invariant.valid
        and candidate_symbolic.valid
    )
    visual_certificate = None
    visual_grounding_vlm_calls = 0
    if require_visual_grounding and three_certificates_pass:
        visual_result = run_visual_grounding_stage(
            problem=reconstruction.problem,
            plan=repaired_plan,
            contract=contract,
            policy=visual_policy,
            source_image_path=image,
            agent=llm_agent,
            output_directory=output / "visual_grounding",
            max_attempts=visual_grounding_max_attempts,
        )
        visual_certificate = visual_result.certificate
        visual_grounding_vlm_calls = visual_result.actual_vlm_calls
        accepted = all_acceptance_certificates_pass(
            exact_pddl_valid=candidate_symbolic.valid,
            physical_invariant_valid=candidate_invariant.valid,
            graph_plan_status=candidate_graph.status,
            visual_grounding_status=visual_certificate.status,
            gate_route=gate.route,
            problem_preserved_byte_for_byte=False,
            plan_preserved_byte_for_byte=False,
        )
    elif require_visual_grounding:
        accepted = False
    else:
        accepted = three_certificates_pass
    if accepted:
        disposition = (
            "verified_guarded_replan"
            if require_visual_grounding
            else "legacy_three_certificate_guarded_replan"
        )
    elif three_certificates_pass and require_visual_grounding:
        disposition = "visual_grounding_rejected"
    else:
        disposition = "guarded_candidate_rejected"
    report = {
        "schema_version": (
            "unidomain-week6-online-result-v1"
            if require_visual_grounding
            else "unidomain-week5-online-result-v1"
        ),
        "accepted": accepted,
        "disposition": disposition,
        "gate_route": gate.route,
        "requested_visual_reviews": sorted(requested_reviews),
        "source_plan_preserved_byte_for_byte": False,
        "source_graph_status": source_graph.status,
        "source_invariant_valid": source_invariant.valid,
        "source_symbolic_valid": source_symbolic.valid,
        "candidate_graph_status": candidate_graph.status,
        "candidate_invariant_valid": candidate_invariant.valid,
        "candidate_symbolic_valid": candidate_symbolic.valid,
        "visual_grounding_required": require_visual_grounding,
        "visual_grounding_status": (
            None
            if visual_certificate is None
            else visual_certificate.status
        ),
        "release_mode": candidate_release_mode,
        "call_accounting": {
            "semantic_review_vlm_calls": semantic_review_vlm_calls,
            "visual_grounding_vlm_calls": visual_grounding_vlm_calls,
            "total_extra_vlm_calls": (
                semantic_review_vlm_calls + visual_grounding_vlm_calls
            ),
        },
    }
    _write_json(output / "result.json", report)
    if accepted:
        _save_problem_view(
            reconstruction.problem,
            output / "accepted_problem.json",
        )
    return Week5PlanOutcome(
        accepted_plan_path=Path(best_plan) if accepted else None,
        accepted_problem=reconstruction.problem if accepted else None,
        gate=gate,
        source_graph_certificate=source_graph,
        source_invariant_validation=source_invariant,
        source_symbolic_validation=source_symbolic,
        disposition=disposition,
        output_directory=output,
        visual_grounding_certificate=visual_certificate,
        visual_grounding_vlm_calls=visual_grounding_vlm_calls,
    )


__all__ = [
    "Week5PlanOutcome",
    "Week5ReviewRequiredError",
    "run_verification_gated_repair",
]
