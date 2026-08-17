"""Create immutable verification-gated failure15 bundles without model calls."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Tuple, Union

from unidomain.online_repair.cohort import (
    load_and_verify_cohort,
    sha256_file,
)
from unidomain.online_repair.contract import load_physical_contract
from unidomain.online_repair.diagnosis import diagnose_problem
from unidomain.online_repair.review_protocol import (
    build_goal_review_input,
    build_physical_review_input,
    render_goal_review_prompt,
    render_physical_review_prompt,
)
from unidomain.online_repair.schemas import (
    ArtifactReceipt,
    EvaluationPhase,
    PreparedFailureCohort,
    PreparedReviewTask,
    ProblemView,
)
from unidomain.online_repair.selective_gate import decide_selective_repair
from unidomain.online_repair.sexpr import (
    parse_plan_text,
    parse_problem_json_text,
    parse_problem_text,
)
from unidomain.online_repair.structured_stage import (
    _write_text_atomic_exclusive,
)


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"


def _receipt(root: Path, path: Path) -> ArtifactReceipt:
    resolved = path.expanduser().resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise FileNotFoundError(resolved)
    return ArtifactReceipt(
        path=resolved.relative_to(root).as_posix(),
        sha256=sha256_file(resolved),
    )


def _read_with_receipt(
    root: Path,
    path: Path,
) -> Tuple[bytes, ArtifactReceipt]:
    resolved = path.expanduser().resolve()
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise FileNotFoundError(resolved)
    content = resolved.read_bytes()
    return content, ArtifactReceipt(
        path=resolved.relative_to(root).as_posix(),
        sha256=hashlib.sha256(content).hexdigest(),
    )


def _natural_task_key(task_id: str) -> Tuple[str, int]:
    match = re.fullmatch(r"(.+)-([0-9]+)", task_id)
    if match is None:
        raise ValueError(f"Unexpected task ID format: {task_id!r}")
    return match.group(1), int(match.group(2))


def _write_json(path: Path, value: object) -> None:
    _write_text_atomic_exclusive(path, _canonical_json(value))


def prepare_failure15_reviews(
    *,
    repository_root: Union[str, Path],
    cohort_manifest_path: Union[str, Path],
    physical_contract_path: Union[str, Path],
    output_directory: Union[str, Path],
) -> PreparedFailureCohort:
    """Freeze gate decisions and only the reviewer inputs they request."""

    root = Path(repository_root).expanduser().resolve()
    output = Path(output_directory).expanduser().resolve()
    if not output.is_relative_to(root):
        raise ValueError("Prepared review output must be inside the repository")
    output.mkdir(parents=True, exist_ok=False)

    cohort_path = Path(cohort_manifest_path).expanduser().resolve()
    contract_path = Path(physical_contract_path).expanduser().resolve()
    cohort, tasks, regression = load_and_verify_cohort(cohort_path, root)
    contract = load_physical_contract(contract_path)
    meta_content, _ = _read_with_receipt(
        root,
        root / cohort.meta_domain.path,
    )
    meta_domain = json.loads(meta_content)
    domain_predicates = meta_domain.get("predicates")
    if not isinstance(domain_predicates, dict):
        raise ValueError("Meta-domain has no predicate dictionary")

    code_paths = [
        root / "src/unidomain/online_repair/__init__.py",
        root / "src/unidomain/online_repair/affordance_guard.py",
        root / "src/unidomain/online_repair/audit.py",
        root / "src/unidomain/online_repair/cli.py",
        root / "src/unidomain/online_repair/cohort.py",
        root / "src/unidomain/online_repair/contract.py",
        root / "src/unidomain/online_repair/diagnosis.py",
        root / "src/unidomain/online_repair/graph_certificate.py",
        root / "src/unidomain/online_repair/gate_audit.py",
        root / "src/unidomain/online_repair/instruction_goal.py",
        root / "src/unidomain/online_repair/ordered_goal.py",
        root / "src/unidomain/online_repair/plan_validation.py",
        root / "src/unidomain/online_repair/physical_semantic_contract_v1.json",
        root / "src/unidomain/online_repair/prepare.py",
        root / "src/unidomain/online_repair/reconstruction.py",
        root / "src/unidomain/online_repair/review_protocol.py",
        root / "src/unidomain/online_repair/runner.py",
        root / "src/unidomain/online_repair/schemas.py",
        root / "src/unidomain/online_repair/selective_gate.py",
        root / "src/unidomain/online_repair/sexpr.py",
        root / "src/unidomain/online_repair/structured_stage.py",
        root / "src/unidomain/online_repair/support_projection.py",
        root / "src/unidomain/online_repair/symbolic_validation.py",
        root / "src/unidomain/task_planner/__init__.py",
        root / "src/unidomain/task_planner/pipeline.py",
        root / "src/unidomain/task_planner/week5.py",
    ]
    prepared_tasks = []
    task_root = output / "tasks"
    task_root.mkdir()
    result_root = (root / cohort.released_result_root).resolve()
    task_manifest_parent = (root / cohort.tasks_manifest.path).parent

    for index, task_id in enumerate(cohort.task_ids, start=1):
        task = tasks[task_id]
        bundle = task_root / f"task_{index:02d}"
        bundle.mkdir()
        source_dir = result_root / task_id
        problem_bytes, problem_receipt = _read_with_receipt(
            root,
            source_dir / "problem.pddl",
        )
        plan_bytes, plan_receipt = _read_with_receipt(
            root,
            source_dir / "results.txt",
        )
        image_path = (
            task_manifest_parent / str(task["path"])
        ).resolve()
        _, image_receipt = _read_with_receipt(root, image_path)
        first_pass_path = (
            source_dir / "perception_passes" / "filter_00.json"
        )
        first_pass_problem = None
        first_pass_receipt = None
        if first_pass_path.is_file():
            first_pass_bytes, first_pass_receipt = _read_with_receipt(
                root,
                first_pass_path,
            )
            first_pass_problem = parse_problem_json_text(
                first_pass_bytes.decode("utf-8")
            )
        problem = parse_problem_text(problem_bytes.decode("utf-8"))
        plan = parse_plan_text(plan_bytes.decode("utf-8"))
        diagnosis = diagnose_problem(
            problem=problem,
            plan=plan,
            contract=contract,
            include_goal_review=True,
        )
        gate = decide_selective_repair(
            instruction=str(task["instruction"]),
            problem=problem,
            plan=plan,
            contract=contract,
            first_pass_problem=first_pass_problem,
        )

        binding_path = bundle / "evaluation_binding.json"
        diagnosis_path = bundle / "diagnosis.json"
        gate_path = bundle / "gate_decision.json"
        binding = {
            "schema_version": "unidomain-evaluation-binding-v1",
            "task_id": task_id,
            "instruction": str(task["instruction"]),
            "image": image_receipt.model_dump(mode="json"),
            "released_problem": problem_receipt.model_dump(mode="json"),
            "released_plan": plan_receipt.model_dump(mode="json"),
            "physical_contract": _receipt(
                root,
                contract_path,
            ).model_dump(mode="json"),
            "meta_domain": cohort.meta_domain.model_dump(mode="json"),
        }
        if first_pass_receipt is not None:
            binding["first_pass_problem"] = first_pass_receipt.model_dump(
                mode="json"
            )
        _write_json(binding_path, binding)
        _write_json(diagnosis_path, diagnosis.model_dump(mode="json"))
        _write_json(gate_path, gate.model_dump(mode="json"))
        artifacts: Dict[str, ArtifactReceipt] = {
            "evaluation_binding": _receipt(root, binding_path),
            "diagnosis": _receipt(root, diagnosis_path),
            "gate_decision": _receipt(root, gate_path),
        }
        review_problem = ProblemView(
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
        if "goal_review" in gate.extra_vlm_stages:
            goal_input = build_goal_review_input(
                problem=review_problem,
                instruction=str(task["instruction"]),
                contract=contract,
                domain_predicates=domain_predicates,
            )
            goal_input_path = bundle / "goal_inference_view.json"
            goal_prompt_path = bundle / "goal_prompt.txt"
            _write_json(goal_input_path, goal_input.model_dump(mode="json"))
            _write_text_atomic_exclusive(
                goal_prompt_path,
                render_goal_review_prompt(goal_input),
            )
            artifacts.update(
                {
                    "goal_inference_view": _receipt(root, goal_input_path),
                    "goal_prompt": _receipt(root, goal_prompt_path),
                }
            )
        if "physical_review" in gate.extra_vlm_stages:
            physical_input = build_physical_review_input(
                problem=review_problem,
                plan=plan,
                contract=contract,
                domain_predicates=domain_predicates,
                subjects_to_review=gate.physical_subjects,
            )
            physical_input_path = bundle / "physical_inference_view.json"
            physical_prompt_path = bundle / "physical_prompt.txt"
            _write_json(
                physical_input_path,
                physical_input.model_dump(mode="json"),
            )
            _write_text_atomic_exclusive(
                physical_prompt_path,
                render_physical_review_prompt(physical_input),
            )
            artifacts.update(
                {
                    "physical_inference_view": _receipt(
                        root,
                        physical_input_path,
                    ),
                    "physical_prompt": _receipt(root, physical_prompt_path),
                }
            )
        prepared_tasks.append(
            PreparedReviewTask(
                evaluation_task_id=task_id,
                bundle_directory=bundle.relative_to(root).as_posix(),
                artifacts=artifacts,
            )
        )

    report = PreparedFailureCohort(
        schema_version="unidomain-prepared-failure-cohort-v1",
        cohort_id=cohort.cohort_id,
        cohort_manifest=_receipt(root, cohort_path),
        physical_contract=_receipt(root, contract_path),
        code_receipts=[_receipt(root, path) for path in code_paths],
        evaluation_phases=[
            EvaluationPhase(
                phase_id="failure15",
                order=1,
                task_ids=list(cohort.task_ids),
                gate=(
                    "Run and adjudicate this phase before any regression85 "
                    "model evaluation."
                ),
            ),
            EvaluationPhase(
                phase_id="regression85",
                order=2,
                task_ids=sorted(regression, key=_natural_task_key),
                gate=(
                    "Blocked until failure15 repair results are frozen; use "
                    "only for false-trigger and success-regression checks."
                ),
            ),
        ],
        prepared_tasks=prepared_tasks,
    )
    _write_json(output / "prepared_manifest.json", report.model_dump(mode="json"))
    return report


__all__ = ["prepare_failure15_reviews"]
