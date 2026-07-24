"""Command-line interface for Week-4 online-repair artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

from unidomain.configs.llm import LLMAgentConfig
from unidomain.online_repair.audit import audit_released_failure_cohort
from unidomain.online_repair.contract import load_physical_contract
from unidomain.online_repair.gate_audit import audit_released_gate
from unidomain.online_repair.prepare import prepare_failure15_reviews
from unidomain.online_repair.runner import run_prepared_failure_task
from unidomain.online_repair.sexpr import (
    parse_plan_text,
    parse_problem_json_text,
    parse_problem_text,
)
from unidomain.online_repair.structured_stage import (
    _write_text_atomic_exclusive,
)
from unidomain.online_repair.visual_grounding import (
    load_visual_grounding_policy,
)
from unidomain.online_repair.visual_stage import run_visual_grounding_stage
from unidomain.services.llm_agent import LLMAgent


def _write_json_exclusive(path: Path, value: object) -> None:
    content = json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"
    _write_text_atomic_exclusive(path, content)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit and repair UniDomain online-planning failures."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit_parser = subparsers.add_parser(
        "audit-baseline",
        help="Diagnose the frozen released problems for a failure cohort.",
    )
    audit_parser.add_argument("--root", required=True, type=Path)
    audit_parser.add_argument("--cohort", required=True, type=Path)
    audit_parser.add_argument("--contract", required=True, type=Path)
    audit_parser.add_argument("--output", required=True, type=Path)
    gate_audit_parser = subparsers.add_parser(
        "audit-selective-gate",
        help="Audit zero-call and targeted-review routes without model calls.",
    )
    gate_audit_parser.add_argument("--root", required=True, type=Path)
    gate_audit_parser.add_argument("--tasks", required=True, type=Path)
    gate_audit_parser.add_argument(
        "--results-root",
        required=True,
        type=Path,
    )
    gate_audit_parser.add_argument("--contract", required=True, type=Path)
    gate_audit_parser.add_argument("--output", required=True, type=Path)
    gate_audit_parser.add_argument("--task-prefix")
    prepare_parser = subparsers.add_parser(
        "prepare-failure15",
        help="Freeze task-ID-free reviewer inputs for the 15-first phase.",
    )
    prepare_parser.add_argument("--root", required=True, type=Path)
    prepare_parser.add_argument("--cohort", required=True, type=Path)
    prepare_parser.add_argument("--contract", required=True, type=Path)
    prepare_parser.add_argument("--output-dir", required=True, type=Path)
    run_parser = subparsers.add_parser(
        "run-prepared-task",
        help="Run one 1-based failure15 bundle with GPT-4.1.",
    )
    run_parser.add_argument("--root", required=True, type=Path)
    run_parser.add_argument("--prepared", required=True, type=Path)
    run_parser.add_argument("--task-index", required=True, type=int)
    run_parser.add_argument("--output-dir", required=True, type=Path)
    run_parser.add_argument("--max-attempts", type=int, default=3)
    run_parser.add_argument("--min-confidence", type=float, default=0.80)
    visual_parser = subparsers.add_parser(
        "certify-visual-plan",
        help=(
            "Collect edge-blind pixel regions and certify one accepted "
            "problem/plan pair."
        ),
    )
    visual_parser.add_argument("--image", required=True, type=Path)
    visual_parser.add_argument("--problem", required=True, type=Path)
    visual_parser.add_argument("--plan", required=True, type=Path)
    visual_parser.add_argument("--contract", type=Path)
    visual_parser.add_argument("--policy", type=Path)
    visual_parser.add_argument("--output-dir", required=True, type=Path)
    visual_parser.add_argument("--model", default="gpt-4.1")
    visual_parser.add_argument("--max-attempts", type=int, default=3)
    visual_parser.add_argument(
        "--coordinate-grid",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Send a candidate-blind 0-1000 coordinate overlay to the VLM.",
    )
    visual_parser.add_argument(
        "--gravity-axis",
        choices=[
            "positive_y",
            "negative_y",
            "positive_x",
            "negative_x",
        ],
        default="positive_y",
    )
    args = parser.parse_args(argv)

    if args.command == "audit-baseline":
        report = audit_released_failure_cohort(
            repository_root=args.root,
            cohort_manifest_path=args.cohort,
            physical_contract_path=args.contract,
        )
        output = args.output.expanduser().resolve()
        _write_json_exclusive(output, report.model_dump(mode="json"))
        print(f"Released failure audit -> {output}")
        return 0
    if args.command == "audit-selective-gate":
        tasks = json.loads(args.tasks.read_text(encoding="utf-8"))
        if not isinstance(tasks, dict):
            raise ValueError("Task manifest must contain an object")
        task_ids = None
        if args.task_prefix is not None:
            task_ids = [
                task_id
                for task_id in tasks
                if task_id.startswith(args.task_prefix)
            ]
        report = audit_released_gate(
            repository_root=args.root,
            tasks_manifest_path=args.tasks,
            released_result_root=args.results_root,
            physical_contract_path=args.contract,
            task_ids=task_ids,
        )
        output = args.output.expanduser().resolve()
        _write_json_exclusive(output, report)
        print(
            f"Selective gate audit ({report['task_count']} tasks) -> {output}"
        )
        return 0
    if args.command == "prepare-failure15":
        report = prepare_failure15_reviews(
            repository_root=args.root,
            cohort_manifest_path=args.cohort,
            physical_contract_path=args.contract,
            output_directory=args.output_dir,
        )
        output = args.output_dir.expanduser().resolve()
        print(
            f"Prepared {len(report.prepared_tasks)} failure-first review bundles "
            f"-> {output}"
        )
        return 0
    if args.command == "run-prepared-task":
        agent = LLMAgent(
            LLMAgentConfig(
                model="gpt-4.1",
                kwargs={"temperature": 0.0},
            ),
            args.output_dir,
        )
        report = run_prepared_failure_task(
            agent=agent,
            repository_root=args.root,
            prepared_manifest_path=args.prepared,
            task_index=args.task_index,
            output_directory=args.output_dir,
            max_attempts=args.max_attempts,
            min_confidence=args.min_confidence,
        )
        print(
            f"Failure15 task {args.task_index}: "
            f"{report['reconstruction_status']}"
        )
        return 0
    if args.command == "certify-visual-plan":
        problem_text = args.problem.read_text(encoding="utf-8")
        problem = (
            parse_problem_json_text(problem_text)
            if args.problem.suffix.lower() == ".json"
            else parse_problem_text(problem_text)
        )
        plan = parse_plan_text(args.plan.read_text(encoding="utf-8"))
        if args.contract is None:
            contract = load_physical_contract(
                Path(__file__).with_name(
                    "physical_semantic_contract_v1.json"
                )
            )
        else:
            contract = load_physical_contract(args.contract)
        policy = load_visual_grounding_policy(args.policy)
        agent = LLMAgent(
            LLMAgentConfig(
                model=args.model,
                kwargs={"temperature": 0.0},
            ),
            args.output_dir,
        )
        result = run_visual_grounding_stage(
            problem=problem,
            plan=plan,
            contract=contract,
            policy=policy,
            source_image_path=args.image,
            agent=agent,
            output_directory=args.output_dir,
            gravity_axis=args.gravity_axis,
            max_attempts=args.max_attempts,
            coordinate_grid=args.coordinate_grid,
        )
        agent.write_record(
            args.output_dir.expanduser().resolve() / "llm_metrics.json"
        )
        print(
            "Visual plan certificate: "
            f"{result.certificate.status}; "
            f"actual_vlm_calls={result.actual_vlm_calls}; "
            f"output={result.output_directory}"
        )
        return 0
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
