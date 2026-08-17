"""Execute one frozen, verification-gated failure15 repair."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Union

from unidomain.online_repair.acceptance import (
    all_acceptance_certificates_pass,
)
from unidomain.online_repair.affordance_guard import (
    STACK_SUPPORTED_PREDICATE,
    compile_stack_affordance_guard,
    infer_stack_supported_objects,
)
from unidomain.online_repair.cohort import (
    load_and_verify_cohort,
    read_receipt_bytes,
    resolve_receipt,
    sha256_file,
)
from unidomain.online_repair.contract import PhysicalSemanticContract
from unidomain.online_repair.graph_certificate import certify_graph_plan
from unidomain.online_repair.plan_validation import (
    validate_plan_physical_invariants,
)
from unidomain.online_repair.reconstruction import (
    goal_review_validation_feedback,
    reconstruct_problem,
)
from unidomain.online_repair.review_protocol import predicate_descriptors
from unidomain.online_repair.schemas import (
    ArtifactReceipt,
    Atom,
    EvaluationBinding,
    GoalReviewInput,
    GoalStateReview,
    PhysicalReviewInput,
    PhysicalStateReview,
    PreparedFailureCohort,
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
    parse_problem_text,
)
from unidomain.online_repair.structured_stage import (
    StructuredReviewAgent,
    _write_bytes_atomic_exclusive,
    _write_text_atomic_exclusive,
    run_structured_stage,
)
from unidomain.online_repair.symbolic_validation import (
    validate_symbolic_plan,
)
from unidomain.online_repair.visual_grounding import (
    VisualCertificateStatus,
    certify_visual_grounding,
    load_visual_grounding_policy,
    not_applicable_visual_request,
)
from unidomain.online_repair.visual_stage import (
    run_visual_grounding_stage,
)
from unidomain.task_planner.planning import planning


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"


def _write_json(path: Path, value: object) -> None:
    _write_text_atomic_exclusive(path, _canonical_json(value))


def _all_plan_certificates_pass(
    *,
    exact_pddl_valid: Optional[bool],
    physical_invariant_valid: Optional[bool],
    graph_plan_status: Optional[str],
    visual_grounding_status: Optional[VisualCertificateStatus],
    gate_route: Optional[str],
    problem_preserved_byte_for_byte: bool,
    plan_preserved_byte_for_byte: bool,
) -> bool:
    """Central release policy: bind the fourth certificate to route semantics."""

    return all_acceptance_certificates_pass(
        exact_pddl_valid=exact_pddl_valid,
        physical_invariant_valid=physical_invariant_valid,
        graph_plan_status=graph_plan_status,
        visual_grounding_status=visual_grounding_status,
        gate_route=gate_route,
        problem_preserved_byte_for_byte=problem_preserved_byte_for_byte,
        plan_preserved_byte_for_byte=plan_preserved_byte_for_byte,
    )


def _three_symbolic_certificates_pass(
    *,
    exact_pddl_valid: Optional[bool],
    physical_invariant_valid: Optional[bool],
    graph_plan_status: Optional[str],
) -> bool:
    """Legacy-only predicate; never sufficient in the default release mode."""

    return (
        exact_pddl_valid is True
        and physical_invariant_valid is True
        and graph_plan_status == "PASS"
    )


def _receipt(root: Path, path: Path) -> ArtifactReceipt:
    resolved = path.expanduser().resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise FileNotFoundError(resolved)
    return ArtifactReceipt(
        path=resolved.relative_to(root).as_posix(),
        sha256=sha256_file(resolved),
    )


def _load_json_receipt(
    root: Path,
    receipt: ArtifactReceipt,
) -> object:
    return json.loads(read_receipt_bytes(root, receipt).decode("utf-8"))


def _goal_expression(problem: ProblemView) -> str:
    literals = " ".join(atom.canonical() for atom in problem.goal)
    return f"(and {literals})"


def _problem_tuple(problem: ProblemView):
    return (
        list(problem.objects),
        [atom.canonical() for atom in problem.init],
        _goal_expression(problem),
    )


def _verify_prepared_manifest(
    root: Path,
    prepared_path: Path,
) -> PreparedFailureCohort:
    prepared = PreparedFailureCohort.model_validate_json(
        prepared_path.read_text(encoding="utf-8")
    )
    resolve_receipt(root, prepared.cohort_manifest)
    resolve_receipt(root, prepared.physical_contract)
    for receipt in prepared.code_receipts:
        resolve_receipt(root, receipt)
    for task in prepared.prepared_tasks:
        for receipt in task.artifacts.values():
            resolve_receipt(root, receipt)
    if [phase.order for phase in prepared.evaluation_phases] != [1, 2]:
        raise ValueError("Prepared evaluation phases are not failure15-first")
    if [
        phase.phase_id for phase in prepared.evaluation_phases
    ] != ["failure15", "regression85"]:
        raise ValueError("Prepared evaluation phases are not failure15-first")
    cohort, _, _ = load_and_verify_cohort(
        resolve_receipt(root, prepared.cohort_manifest),
        root,
    )
    if prepared.cohort_id != cohort.cohort_id:
        raise ValueError("Prepared cohort ID disagrees with cohort manifest")
    if prepared.evaluation_phases[0].task_ids != cohort.task_ids:
        raise ValueError(
            "Prepared failure15 phase disagrees with the cohort manifest"
        )
    return prepared


def _gate_field_differences(
    frozen: object,
    recomputed: object,
    *,
    path: str = "gate",
) -> List[str]:
    """Return every differing leaf path in two JSON-compatible values."""

    if isinstance(frozen, dict) and isinstance(recomputed, dict):
        differences: List[str] = []
        for key in sorted(set(frozen) | set(recomputed)):
            child_path = f"{path}.{key}"
            if key not in frozen or key not in recomputed:
                differences.append(child_path)
                continue
            differences.extend(
                _gate_field_differences(
                    frozen[key],
                    recomputed[key],
                    path=child_path,
                )
            )
        return differences
    if isinstance(frozen, list) and isinstance(recomputed, list):
        differences = []
        if len(frozen) != len(recomputed):
            differences.append(f"{path}.length")
        for index, (frozen_item, recomputed_item) in enumerate(
            zip(frozen, recomputed)
        ):
            differences.extend(
                _gate_field_differences(
                    frozen_item,
                    recomputed_item,
                    path=f"{path}[{index}]",
                )
            )
        return differences
    return [] if frozen == recomputed else [path]


def _assert_frozen_gate_matches(
    frozen: SelectiveRepairDecision,
    recomputed: SelectiveRepairDecision,
) -> None:
    differences = _gate_field_differences(
        frozen.model_dump(mode="json"),
        recomputed.model_dump(mode="json"),
    )
    if differences:
        preview = ", ".join(differences[:12])
        if len(differences) > 12:
            preview += f", ... ({len(differences)} fields)"
        raise ValueError(
            "Frozen gate disagrees with receipt-bound recomputation: "
            + preview
        )


def _canonical_atoms(atoms: Sequence[Atom]) -> List[str]:
    return sorted(atom.canonical() for atom in atoms)


def _assert_locked_components_preserved(
    *,
    original: ProblemView,
    reconstructed: Optional[ProblemView],
    gate: SelectiveRepairDecision,
    contract: PhysicalSemanticContract,
    added_fixture_ids: Sequence[str] = (),
) -> None:
    """Diff every frozen symbolic component before planning can run."""

    if reconstructed is None:
        if gate.route not in {
            "blocked_invalid_artifact",
            "targeted_physical_review",
            "targeted_goal_review",
            "targeted_joint_review",
        }:
            raise ValueError("A non-blocked route lost the symbolic problem")
        return

    locks = set(gate.locked_components)
    if "initial_state" in locks:
        if (
            sorted(original.objects) != sorted(reconstructed.objects)
            or _canonical_atoms(original.init)
            != _canonical_atoms(reconstructed.init)
        ):
            raise ValueError(
                "Reconstruction changed the locked initial_state component"
            )

    if "unreviewed_initial_state" in locks:
        mutable = set(gate.physical_subjects) | set(added_fixture_ids)
        original_objects = set(original.objects)
        reconstructed_objects = set(reconstructed.objects)
        if not original_objects.issubset(reconstructed_objects):
            raise ValueError(
                "Reconstruction removed an object under "
                "unreviewed_initial_state lock"
            )
        if reconstructed_objects - original_objects - set(added_fixture_ids):
            raise ValueError(
                "Reconstruction added an object not authorized by the "
                "physical review"
            )

        mutable_hand_robots = set()
        for atom in [*original.init, *reconstructed.init]:
            rule = contract.location_predicates.get(atom.predicate)
            if (
                atom.negated
                or rule is None
                or rule.mode != "held"
                or rule.target_argument is None
                or rule.subject_argument >= len(atom.arguments)
                or rule.target_argument >= len(atom.arguments)
                or atom.arguments[rule.subject_argument] not in mutable
            ):
                continue
            mutable_hand_robots.add(atom.arguments[rule.target_argument])

        def component_subject(atom: Atom) -> Optional[str]:
            rule = contract.location_predicates.get(atom.predicate)
            if (
                rule is not None
                and rule.subject_argument < len(atom.arguments)
            ):
                return atom.arguments[rule.subject_argument]
            if (
                atom.predicate == "hand_free"
                and atom.arguments
                and atom.arguments[0] in mutable_hand_robots
            ):
                return None
            return atom.arguments[0] if atom.arguments else ""

        def locked_initial(problem: ProblemView) -> List[str]:
            return sorted(
                atom.canonical()
                for atom in problem.init
                if (
                    component_subject(atom) is not None
                    and component_subject(atom) not in mutable
                )
            )

        if locked_initial(original) != locked_initial(reconstructed):
            raise ValueError(
                "Reconstruction changed the unreviewed_initial_state component"
            )

    if (
        "goal_state" in locks
        and _canonical_atoms(original.goal)
        != _canonical_atoms(reconstructed.goal)
    ):
        raise ValueError("Reconstruction changed the locked goal_state component")


def _stage_call_count(manifest_path: Path) -> int:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    accepted_attempt = manifest.get("accepted_attempt")
    if (
        not isinstance(accepted_attempt, int)
        or isinstance(accepted_attempt, bool)
        or accepted_attempt < 1
    ):
        raise ValueError("Structured-stage manifest has no valid attempt count")
    return accepted_attempt


def run_prepared_failure_task(
    *,
    agent: StructuredReviewAgent,
    repository_root: Union[str, Path],
    prepared_manifest_path: Union[str, Path],
    task_index: int,
    output_directory: Union[str, Path],
    max_attempts: int = 3,
    min_confidence: float = 0.80,
    require_visual_grounding: bool = True,
    visual_grounding_policy_path: Optional[Union[str, Path]] = None,
    visual_grounding_max_attempts: int = 3,
) -> Mapping[str, object]:
    """Run one frozen gate route and release only under the selected policy.

    The default four-certificate mode requires a visual ``PASS`` for every
    repaired/non-passthrough candidate.  ``require_visual_grounding=False`` is
    retained solely as an explicit, manifest-labelled legacy reproduction
    mode.
    """

    root = Path(repository_root).expanduser().resolve()
    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    if visual_grounding_max_attempts < 1:
        raise ValueError("visual_grounding_max_attempts must be positive")
    if not 0.0 <= min_confidence <= 1.0:
        raise ValueError("min_confidence must be in [0, 1]")
    resolved_visual_policy_path: Optional[Path] = None
    if visual_grounding_policy_path is not None:
        resolved_visual_policy_path = (
            Path(visual_grounding_policy_path).expanduser().resolve()
        )
        if (
            not resolved_visual_policy_path.is_relative_to(root)
            or not resolved_visual_policy_path.is_file()
        ):
            raise ValueError(
                "Visual grounding policy must be a file inside the repository"
            )
    prepared_path = Path(prepared_manifest_path).expanduser().resolve()
    if not prepared_path.is_relative_to(root):
        raise ValueError("Prepared manifest must be inside the repository")
    prepared = _verify_prepared_manifest(root, prepared_path)
    if task_index < 1 or task_index > len(prepared.prepared_tasks):
        raise IndexError(task_index)
    task = prepared.prepared_tasks[task_index - 1]

    output = Path(output_directory).expanduser().resolve()
    if not output.is_relative_to(root):
        raise ValueError("Run output must be inside the repository")
    output.mkdir(parents=True, exist_ok=False)

    try:
        binding = EvaluationBinding.model_validate(
            _load_json_receipt(
                root,
                task.artifacts["evaluation_binding"],
            )
        )
        if binding.task_id != task.evaluation_task_id:
            raise ValueError("Prepared task ID disagrees with evaluation binding")
        if binding.physical_contract != prepared.physical_contract:
            raise ValueError(
                "Evaluation binding disagrees with the prepared contract"
            )

        cohort, _, _ = load_and_verify_cohort(
            resolve_receipt(root, prepared.cohort_manifest),
            root,
        )
        if binding.meta_domain != cohort.meta_domain:
            raise ValueError(
                "Evaluation binding disagrees with the cohort meta-domain"
            )
        contract = PhysicalSemanticContract.model_validate_json(
            read_receipt_bytes(root, binding.physical_contract)
        )
        visual_policy = load_visual_grounding_policy(
            resolved_visual_policy_path
        )
        meta_domain = json.loads(
            read_receipt_bytes(root, binding.meta_domain).decode("utf-8")
        )
        domain_predicates = meta_domain.get("predicates")
        if not isinstance(domain_predicates, dict):
            raise ValueError("Meta-domain has no predicate dictionary")

        if binding.instruction is not None:
            instruction = binding.instruction
        else:
            assert binding.instruction_receipt is not None
            instruction = read_receipt_bytes(
                root,
                binding.instruction_receipt,
            ).decode("utf-8")
            if not instruction.strip():
                raise ValueError("Receipt-bound instruction cannot be empty")

        image_receipt = binding.image
        problem_receipt = binding.released_problem
        plan_receipt = binding.released_plan
        problem_bytes = read_receipt_bytes(root, problem_receipt)
        plan_bytes = read_receipt_bytes(root, plan_receipt)
        problem = parse_problem_text(
            problem_bytes.decode("utf-8")
        )
        plan = parse_plan_text(
            plan_bytes.decode("utf-8")
        )

        frozen_gate = SelectiveRepairDecision.model_validate(
            _load_json_receipt(
                root,
                task.artifacts["gate_decision"],
            )
        )
        first_pass_problem = None
        if binding.first_pass_problem is not None:
            first_pass_problem = parse_problem_json_text(
                read_receipt_bytes(
                    root,
                    binding.first_pass_problem,
                ).decode("utf-8")
            )
        recomputed_gate = decide_selective_repair(
            instruction=instruction,
            problem=problem,
            plan=plan,
            contract=contract,
            first_pass_problem=first_pass_problem,
        )
        _assert_frozen_gate_matches(frozen_gate, recomputed_gate)
        gate = frozen_gate

        requested_stages = set(gate.extra_vlm_stages)
        stage_artifact_keys = {
            "goal_review": {"goal_inference_view", "goal_prompt"},
            "physical_review": {
                "physical_inference_view",
                "physical_prompt",
            },
        }
        for stage_name, required_keys in stage_artifact_keys.items():
            present = required_keys.intersection(task.artifacts)
            if stage_name in requested_stages and present != required_keys:
                raise ValueError(
                    f"Prepared {stage_name} artifacts are incomplete"
                )
            if stage_name not in requested_stages and present:
                raise ValueError(
                    f"Unrequested {stage_name} artifacts were prepared"
                )

        baseline_dir = output / "baseline"
        baseline_dir.mkdir()
        baseline_problem_path = baseline_dir / "problem.pddl"
        baseline_plan_path = baseline_dir / "results.txt"
        _write_bytes_atomic_exclusive(baseline_problem_path, problem_bytes)
        _write_bytes_atomic_exclusive(baseline_plan_path, plan_bytes)

        image_path: Optional[Path] = None

        def materialize_inference_image() -> Path:
            nonlocal image_path
            if image_path is not None:
                return image_path
            image_source = resolve_receipt(root, image_receipt)
            image_path = (
                output / f"inference_image{image_source.suffix.lower()}"
            )
            _write_bytes_atomic_exclusive(
                image_path,
                read_receipt_bytes(root, image_receipt),
            )
            return image_path

        if requested_stages:
            materialize_inference_image()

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

        goal_input: Optional[GoalReviewInput] = None
        goal_stage = None
        physical_input: Optional[PhysicalReviewInput] = None
        physical_stage = None
        if "goal_review" in requested_stages:
            assert image_path is not None
            goal_input = GoalReviewInput.model_validate(
                _load_json_receipt(
                    root,
                    task.artifacts["goal_inference_view"],
                )
            )
            goal_prompt = read_receipt_bytes(
                root,
                task.artifacts["goal_prompt"],
            ).decode("utf-8")

            def validate_goal_candidate(
                candidate: GoalStateReview,
            ) -> Sequence[str]:
                return goal_review_validation_feedback(
                    problem=base_problem,
                    contract=contract,
                    predicate_descriptors=review_predicates,
                    goal_input=goal_input,
                    goal_review=candidate,
                    min_confidence=min_confidence,
                )

            goal_stage = run_structured_stage(
                agent=agent,
                prompt=goal_prompt,
                inference_view=goal_input,
                image_path=image_path,
                validator=GoalStateReview,
                stage_dir=output / "goal_review",
                max_attempts=max_attempts,
                semantic_validator=validate_goal_candidate,
            )
        if "physical_review" in requested_stages:
            assert image_path is not None
            physical_input = PhysicalReviewInput.model_validate(
                _load_json_receipt(
                    root,
                    task.artifacts["physical_inference_view"],
                )
            )
            if physical_input.subjects_to_review != gate.physical_subjects:
                raise ValueError(
                    "Prepared physical slice disagrees with the frozen gate"
                )
            physical_prompt = read_receipt_bytes(
                root,
                task.artifacts["physical_prompt"],
            ).decode("utf-8")

            def validate_physical_candidate(
                candidate: PhysicalStateReview,
            ) -> Sequence[str]:
                result = reconstruct_problem(
                    problem=base_problem,
                    plan=plan,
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
                    min_confidence=min_confidence,
                )
                return result.blockers

            physical_stage = run_structured_stage(
                agent=agent,
                prompt=physical_prompt,
                inference_view=physical_input,
                image_path=image_path,
                validator=PhysicalStateReview,
                stage_dir=output / "physical_review",
                max_attempts=max_attempts,
                semantic_validator=validate_physical_candidate,
            )

        if requested_stages:
            writer = getattr(agent, "write_record", None)
            if callable(writer):
                writer(output / "llm_metrics.json")

        if gate.route == "blocked_invalid_artifact":
            reconstruction = ReconstructionResult(
                schema_version="unidomain-reconstruction-result-v1",
                status="abstained",
                problem=None,
                blockers=[
                    "the frozen graph certificate is invalid or incomplete "
                    "and no roster-bound review slice can repair it"
                ],
            )
        elif goal_stage is not None or physical_stage is not None:
            reconstruction = reconstruct_problem(
                problem=base_problem,
                plan=plan,
                contract=contract,
                predicate_descriptors=review_predicates,
                physical_input=physical_input,
                physical_review=(
                    None if physical_stage is None else physical_stage.validated
                ),
                goal_input=goal_input,
                goal_review=None if goal_stage is None else goal_stage.validated,
                min_confidence=min_confidence,
            )
            if (
                reconstruction.problem is not None
                and deterministic_goal_applied
                and goal_stage is None
                and reconstruction.problem.goal != base_problem.goal
            ):
                raise ValueError("A physical-only repair changed the locked goal")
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

        reviewed_fixture_ids = (
            []
            if physical_stage is None
            else [
                fixture.object_id
                for fixture in physical_stage.validated.added_fixtures
            ]
        )
        _assert_locked_components_preserved(
            original=base_problem,
            reconstructed=reconstruction.problem,
            gate=gate,
            contract=contract,
            added_fixture_ids=reviewed_fixture_ids,
        )

        reconstruction_path = output / "reconstruction_result.json"
        _write_json(
            reconstruction_path,
            reconstruction.model_dump(mode="json"),
        )

        stage_receipts: Dict[str, ArtifactReceipt] = {}
        actual_extra_vlm_calls = 0
        if goal_stage is not None:
            stage_receipts["goal_review"] = _receipt(
                root,
                goal_stage.manifest_path,
            )
            actual_extra_vlm_calls += _stage_call_count(
                goal_stage.manifest_path
            )
        if physical_stage is not None:
            stage_receipts["physical_review"] = _receipt(
                root,
                physical_stage.manifest_path,
            )
            actual_extra_vlm_calls += _stage_call_count(
                physical_stage.manifest_path
            )

        planner_receipts: Dict[str, ArtifactReceipt] = {}
        raw_plan_steps = 0
        accepted_plan_steps = 0
        plan_invariant_valid: Optional[bool] = None
        graph_plan_status: Optional[str] = None
        exact_pddl_valid: Optional[bool] = None
        exact_pddl_status = "NOT_RUN"
        visual_grounding_status: Optional[VisualCertificateStatus] = None
        visual_grounding_vlm_calls = 0
        visual_grounding_receipts: Dict[str, ArtifactReceipt] = {}
        accepted_plan_path: Optional[Path] = None
        accepted_problem_path: Optional[Path] = None

        passthrough = gate.route in {
            "passthrough",
            "passthrough_unverified",
        }
        if passthrough:
            if reconstruction.problem != problem:
                raise ValueError("A passthrough route changed the released problem")
            raw_plan_steps = len(plan)
            plan_validation = validate_plan_physical_invariants(
                problem=problem,
                plan=plan,
                contract=contract,
            )
            plan_invariant_valid = plan_validation.valid
            graph_validation = certify_graph_plan(
                problem=problem,
                plan=plan,
                contract=contract,
            )
            graph_plan_status = graph_validation.status
            exact_validation = validate_symbolic_plan(
                meta_domain=meta_domain,
                problem=problem,
                plan=plan,
            )
            exact_pddl_valid = exact_validation.valid
            exact_pddl_status = (
                "PASS" if exact_validation.valid else "FAIL"
            )
            if not plan_validation.valid:
                raise ValueError(
                    "Passthrough plan failed the independent physical invariant"
                )
            if (
                gate.route == "passthrough"
                and graph_validation.status != "PASS"
            ):
                raise ValueError(
                    "Verified passthrough requires a PASS graph certificate"
                )
            if (
                gate.route == "passthrough_unverified"
                and graph_validation.status == "FAIL"
            ):
                raise ValueError(
                    "Unverified passthrough cannot conceal a graph failure"
                )
            validation_path = (
                output / "baseline" / "physical_invariant_validation.json"
            )
            graph_path = output / "baseline" / "graph_certificate.json"
            exact_path = (
                output / "baseline" / "exact_pddl_validation.json"
            )
            _write_json(
                validation_path,
                plan_validation.model_dump(mode="json"),
            )
            _write_json(graph_path, graph_validation.model_dump(mode="json"))
            _write_json(
                exact_path,
                exact_validation.model_dump(mode="json"),
            )
            planner_receipts["physical_invariant_validation"] = _receipt(
                root,
                validation_path,
            )
            planner_receipts["graph_certificate"] = _receipt(
                root,
                graph_path,
            )
            planner_receipts["exact_pddl_validation"] = _receipt(
                root,
                exact_path,
            )
            problem_preserved = (
                baseline_problem_path.read_bytes() == problem_bytes
            )
            plan_preserved = baseline_plan_path.read_bytes() == plan_bytes
            if gate.route == "passthrough":
                visual_request = not_applicable_visual_request()
                visual_certificate = certify_visual_grounding(
                    request=visual_request,
                    observation=None,
                    policy=visual_policy,
                )
                visual_grounding_status = visual_certificate.status
                visual_dir = output / "visual_grounding"
                visual_dir.mkdir()
                visual_request_path = visual_dir / "request.json"
                visual_certificate_path = visual_dir / "certificate.json"
                visual_accounting_path = visual_dir / "call_accounting.json"
                _write_json(
                    visual_request_path,
                    visual_request.model_dump(mode="json"),
                )
                _write_json(
                    visual_certificate_path,
                    visual_certificate.model_dump(mode="json"),
                )
                _write_json(
                    visual_accounting_path,
                    {
                        "schema_version": (
                            "unidomain-visual-grounding-accounting-v1"
                        ),
                        "actual_vlm_calls": 0,
                        "certificate_status": visual_certificate.status,
                        "semantic_review_vlm_calls_included": False,
                    },
                )
                visual_grounding_receipts = {
                    "request": _receipt(root, visual_request_path),
                    "certificate": _receipt(root, visual_certificate_path),
                    "call_accounting": _receipt(
                        root,
                        visual_accounting_path,
                    ),
                }
            if _all_plan_certificates_pass(
                exact_pddl_valid=exact_pddl_valid,
                physical_invariant_valid=plan_invariant_valid,
                graph_plan_status=graph_plan_status,
                visual_grounding_status=visual_grounding_status,
                gate_route=gate.route,
                problem_preserved_byte_for_byte=problem_preserved,
                plan_preserved_byte_for_byte=plan_preserved,
            ):
                accepted_plan_steps = len(plan)
                accepted_problem_path = output / "accepted_problem.pddl"
                accepted_plan_path = output / "accepted_plan.txt"
                _write_bytes_atomic_exclusive(
                    accepted_problem_path,
                    problem_bytes,
                )
                _write_bytes_atomic_exclusive(
                    accepted_plan_path,
                    plan_bytes,
                )
        elif reconstruction.problem is not None:
            candidate_problem_path = output / "candidate_problem.json"
            _write_json(
                candidate_problem_path,
                reconstruction.problem.model_dump(mode="json"),
            )
            planner_receipts["candidate_problem"] = _receipt(
                root,
                candidate_problem_path,
            )
            guarded_domain, guarded_problem, stackable = (
                compile_stack_affordance_guard(
                    meta_domain=meta_domain,
                    problem=reconstruction.problem,
                    contract=contract,
                )
            )
            stack_supported = infer_stack_supported_objects(
                problem=reconstruction.problem,
                contract=contract,
            )
            guard_dir = output / "domain_guard"
            guard_dir.mkdir()
            guarded_meta_path = guard_dir / "meta_domain.json"
            _write_json(guarded_meta_path, guarded_domain)
            guard_report_path = guard_dir / "guard_report.json"
            _write_json(
                guard_report_path,
                {
                    "schema_version": (
                        "unidomain-stack-affordance-guard-v2"
                    ),
                    "stackable_predicate": contract.stackable_predicate,
                    "stackable_objects": sorted(stackable),
                    "stack_supported_predicate": STACK_SUPPORTED_PREDICATE,
                    "initial_stack_supported_objects": sorted(
                        stack_supported
                    ),
                    "guarded_actions": [
                        *contract.stack_action_names,
                        *contract.unstack_action_names,
                    ],
                    "source_meta_domain": cohort.meta_domain.model_dump(
                        mode="json"
                    ),
                },
            )
            best_plan = planning(
                guarded_meta_path,
                [_problem_tuple(guarded_problem)],
                output / "planner",
            )
            planner_receipts["guarded_meta_domain"] = _receipt(
                root,
                guarded_meta_path,
            )
            planner_receipts["guard_report"] = _receipt(
                root,
                guard_report_path,
            )
            generated_problem = output / "planner/results-0/problem.pddl"
            generated_domain = output / "planner/results-0/domain.pddl"
            if best_plan is not None:
                if not generated_problem.is_file():
                    raise FileNotFoundError(
                        "planner selected a plan without its grounded problem"
                    )
                repaired_plan_bytes = best_plan.read_bytes()
                repaired_plan = parse_plan_text(
                    repaired_plan_bytes.decode("utf-8")
                )
                raw_plan_steps = len(repaired_plan)
                planner_receipts["best_plan"] = _receipt(root, best_plan)
                plan_validation = validate_plan_physical_invariants(
                    problem=reconstruction.problem,
                    plan=repaired_plan,
                    contract=contract,
                )
                graph_validation = certify_graph_plan(
                    problem=reconstruction.problem,
                    plan=repaired_plan,
                    contract=contract,
                )
                planner_problem = parse_problem_text(
                    generated_problem.read_text(encoding="utf-8")
                )
                exact_validation = validate_symbolic_plan(
                    meta_domain=guarded_domain,
                    problem=planner_problem,
                    plan=repaired_plan,
                )
                plan_validation_path = (
                    output / "planner" / "physical_invariant_validation.json"
                )
                graph_validation_path = (
                    output / "planner" / "graph_certificate.json"
                )
                exact_validation_path = (
                    output / "planner" / "exact_pddl_validation.json"
                )
                _write_json(
                    plan_validation_path,
                    plan_validation.model_dump(mode="json"),
                )
                _write_json(
                    graph_validation_path,
                    graph_validation.model_dump(mode="json"),
                )
                _write_json(
                    exact_validation_path,
                    exact_validation.model_dump(mode="json"),
                )
                planner_receipts[
                    "physical_invariant_validation"
                ] = _receipt(root, plan_validation_path)
                planner_receipts["graph_certificate"] = _receipt(
                    root,
                    graph_validation_path,
                )
                planner_receipts["exact_pddl_validation"] = _receipt(
                    root,
                    exact_validation_path,
                )
                plan_invariant_valid = plan_validation.valid
                graph_plan_status = graph_validation.status
                exact_pddl_valid = exact_validation.valid
                exact_pddl_status = (
                    "PASS" if exact_validation.valid else "FAIL"
                )
                three_certificates_pass = _three_symbolic_certificates_pass(
                    exact_pddl_valid=exact_pddl_valid,
                    physical_invariant_valid=plan_invariant_valid,
                    graph_plan_status=graph_plan_status,
                )
                candidate_accepted = False
                if three_certificates_pass and require_visual_grounding:
                    visual_result = run_visual_grounding_stage(
                        problem=reconstruction.problem,
                        plan=repaired_plan,
                        contract=contract,
                        policy=visual_policy,
                        source_image_path=materialize_inference_image(),
                        agent=agent,
                        output_directory=output / "visual_grounding",
                        max_attempts=visual_grounding_max_attempts,
                    )
                    visual_grounding_status = (
                        visual_result.certificate.status
                    )
                    visual_grounding_vlm_calls = (
                        visual_result.actual_vlm_calls
                    )
                    for name in (
                        "request",
                        "region_request",
                        "vlm_observation",
                        "adaptive_color_regions",
                        "color_anchored_observation",
                        "adaptive_fixture_surfaces",
                        "observation",
                        "geometry_certificate",
                        "relation_review_eligibility",
                        "relation_fusion",
                        "certificate",
                        "call_accounting",
                        "normalized_image",
                        "coordinate_grid",
                    ):
                        suffix = (
                            ".png"
                            if name in {"normalized_image", "coordinate_grid"}
                            else ".json"
                        )
                        artifact_path = (
                            visual_result.output_directory / f"{name}{suffix}"
                        )
                        if artifact_path.is_file():
                            visual_grounding_receipts[name] = _receipt(
                                root,
                                artifact_path,
                            )
                    region_stage_dir = (
                        visual_result.output_directory / "region_stage"
                    )
                    for name, filename in (
                        ("prompt", "prompt.txt"),
                        ("inference_view", "inference_view.json"),
                        ("schema", "schema.json"),
                        ("stage_manifest", "stage_manifest.json"),
                        ("failure_manifest", "failure_manifest.json"),
                    ):
                        artifact_path = region_stage_dir / filename
                        if artifact_path.is_file():
                            visual_grounding_receipts[
                                f"region_stage_{name}"
                            ] = _receipt(root, artifact_path)
                    relation_result = getattr(
                        visual_result,
                        "relation_graph_result",
                        None,
                    )
                    if relation_result is not None:
                        for name in (
                            "request",
                            "observation",
                            "call_accounting",
                        ):
                            artifact_path = (
                                relation_result.output_directory
                                / f"{name}.json"
                            )
                            if artifact_path.is_file():
                                visual_grounding_receipts[
                                    f"relation_graph_{name}"
                                ] = _receipt(root, artifact_path)
                        review_stage_dir = (
                            relation_result.output_directory
                            / "review_stage"
                        )
                        for name, filename in (
                            ("prompt", "prompt.txt"),
                            ("inference_view", "inference_view.json"),
                            ("schema", "schema.json"),
                            ("stage_manifest", "stage_manifest.json"),
                            ("failure_manifest", "failure_manifest.json"),
                        ):
                            artifact_path = review_stage_dir / filename
                            if artifact_path.is_file():
                                visual_grounding_receipts[
                                    f"relation_graph_stage_{name}"
                                ] = _receipt(root, artifact_path)
                    candidate_accepted = _all_plan_certificates_pass(
                        exact_pddl_valid=exact_pddl_valid,
                        physical_invariant_valid=plan_invariant_valid,
                        graph_plan_status=graph_plan_status,
                        visual_grounding_status=visual_grounding_status,
                        gate_route=gate.route,
                        problem_preserved_byte_for_byte=False,
                        plan_preserved_byte_for_byte=False,
                    )
                elif three_certificates_pass:
                    candidate_accepted = True
                if candidate_accepted:
                    accepted_plan_steps = raw_plan_steps
                    accepted_plan_path = output / "accepted_plan.txt"
                    accepted_problem_path = (
                        output / "accepted_problem.pddl"
                    )
                    _write_bytes_atomic_exclusive(
                        accepted_plan_path,
                        repaired_plan_bytes,
                    )
                    _write_bytes_atomic_exclusive(
                        accepted_problem_path,
                        generated_problem.read_bytes(),
                    )
            if generated_problem.is_file():
                planner_receipts["problem"] = _receipt(
                    root,
                    generated_problem,
                )
            if generated_domain.is_file():
                planner_receipts["domain"] = _receipt(
                    root,
                    generated_domain,
                )

        if visual_grounding_vlm_calls:
            writer = getattr(agent, "write_record", None)
            if callable(writer):
                writer(output / "llm_metrics.json")

        if accepted_plan_path is not None:
            planner_receipts["accepted_plan"] = _receipt(
                root,
                accepted_plan_path,
            )
        if accepted_problem_path is not None:
            planner_receipts["accepted_problem"] = _receipt(
                root,
                accepted_problem_path,
            )

        byte_identity = {
            "problem_preserved": (
                accepted_problem_path is not None
                and accepted_problem_path.read_bytes() == problem_bytes
            ),
            "plan_preserved": (
                passthrough
                and accepted_plan_path is not None
                and accepted_plan_path.read_bytes() == plan_bytes
            ),
        }
        total_extra_vlm_calls = (
            actual_extra_vlm_calls + visual_grounding_vlm_calls
        )
        release_mode = (
            "four_certificate"
            if require_visual_grounding
            else "legacy_three_certificate"
        )
        manifest = {
            "schema_version": (
                "unidomain-prepared-task-run-v4"
                if require_visual_grounding
                else "unidomain-prepared-task-run-v3"
            ),
            "release_mode": release_mode,
            "evaluation_binding": {
                "task_id": task.evaluation_task_id,
                "phase": "failure15",
                "phase_index": task_index,
            },
            "model": agent.model,
            "gate": {
                "decision": task.artifacts[
                    "gate_decision"
                ].model_dump(mode="json"),
                "route": gate.route,
                "locked_components": gate.locked_components,
                "nominal_extra_vlm_stages": gate.extra_vlm_stages,
                "actual_semantic_review_vlm_calls": (
                    actual_extra_vlm_calls
                ),
                "actual_extra_vlm_calls": total_extra_vlm_calls,
                "physical_subjects": gate.physical_subjects,
            },
            "acceptance_policy": {
                "min_confidence": min_confidence,
                "min_location_margin": 0.20,
                "all_requested_physical_subjects_required": True,
                "repaired_plan_requires_graph_pass": True,
                "repaired_plan_requires_invariant_pass": True,
                "repaired_plan_requires_exact_pddl_pass": True,
                "all_plans_require_exact_pddl_pass": True,
                "all_three_plan_certificates_required": True,
                "repaired_plan_requires_visual_grounding_pass": (
                    require_visual_grounding
                ),
                "visual_not_applicable_requires_verified_route": (
                    "passthrough"
                ),
                "visual_not_applicable_requires_byte_exact_problem": True,
                "visual_not_applicable_requires_byte_exact_plan": True,
                "visual_policy_id": visual_policy.policy_id,
                "release_mode": release_mode,
            },
            "prepared_manifest": _receipt(root, prepared_path).model_dump(
                mode="json"
            ),
            "baseline": {
                "problem": _receipt(
                    root,
                    baseline_problem_path,
                ).model_dump(mode="json"),
                "plan": _receipt(
                    root,
                    baseline_plan_path,
                ).model_dump(mode="json"),
                "accepted_byte_identity": byte_identity,
            },
            "review_stages": {
                name: receipt.model_dump(mode="json")
                for name, receipt in stage_receipts.items()
            },
            "visual_grounding": {
                "required_for_non_passthrough": require_visual_grounding,
                "status": visual_grounding_status,
                "actual_vlm_calls": visual_grounding_vlm_calls,
                "artifacts": {
                    name: receipt.model_dump(mode="json")
                    for name, receipt in visual_grounding_receipts.items()
                },
            },
            "call_accounting": {
                "semantic_review_vlm_calls": actual_extra_vlm_calls,
                "visual_grounding_vlm_calls": visual_grounding_vlm_calls,
                "total_extra_vlm_calls": total_extra_vlm_calls,
            },
            "reconstruction": _receipt(
                root,
                reconstruction_path,
            ).model_dump(mode="json"),
            "reconstruction_status": reconstruction.status,
            "planner": {
                "plan_accepted": accepted_plan_path is not None,
                "accepted_plan_steps": accepted_plan_steps,
                "raw_plan_steps": raw_plan_steps,
                "physical_invariant_valid": plan_invariant_valid,
                "graph_plan_status": graph_plan_status,
                "exact_pddl_valid": exact_pddl_valid,
                "exact_pddl_status": exact_pddl_status,
                "visual_grounding_status": visual_grounding_status,
                "exact_pddl_artifact": (
                    None
                    if "exact_pddl_validation" not in planner_receipts
                    else planner_receipts[
                        "exact_pddl_validation"
                    ].model_dump(mode="json")
                ),
                "artifacts": {
                    name: receipt.model_dump(mode="json")
                    for name, receipt in planner_receipts.items()
                },
            },
            "success_claim": (
                "released_plan_preserved_after_selective_gate"
                if passthrough and accepted_plan_path is not None
                else (
                    (
                        "candidate_plan_passed_four_certificates"
                        if require_visual_grounding
                        else (
                            "legacy_candidate_plan_passed_three_certificates"
                        )
                    )
                    if accepted_plan_path is not None
                    else "no_plan_accepted"
                )
            ),
        }
        manifest_path = output / "run_manifest.json"
        _write_json(manifest_path, manifest)
        return manifest
    except Exception as error:
        failure_path = output / "failure_manifest.json"
        if not failure_path.exists():
            _write_json(
                failure_path,
                {
                    "schema_version": "unidomain-prepared-task-failure-v1",
                    "phase": "failure15",
                    "phase_index": task_index,
                    "error_type": type(error).__name__,
                },
            )
        raise


__all__ = ["run_prepared_failure_task"]
