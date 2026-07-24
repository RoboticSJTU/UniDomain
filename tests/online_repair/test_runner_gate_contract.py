import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import unidomain.online_repair.runner as runner_module
from unidomain.online_repair.contract import PhysicalSemanticContract
from unidomain.online_repair.runner import (
    _assert_locked_components_preserved,
    run_prepared_failure_task,
)
from unidomain.online_repair.schemas import (
    ArtifactReceipt,
    EvaluationBinding,
    EvaluationPhase,
    PreparedFailureCohort,
    PreparedReviewTask,
    ProblemView,
)
from unidomain.online_repair.selective_gate import decide_selective_repair
from unidomain.online_repair.sexpr import parse_plan_text, parse_problem_text
from unidomain.pddl.generator import domain2file, problem2file
from unidomain.pddl.io import save_problem

pytestmark = pytest.mark.dataset

SOURCE_ROOT = Path(__file__).resolve().parents[2]


class SpyAgent:
    model = "spy-gpt-4.1"
    kwargs = {"temperature": 0.0}

    def __init__(self):
        self.calls = 0

    def call(self, prompt, image_path_list=None, n=1):
        del prompt, image_path_list, n
        self.calls += 1
        raise AssertionError("A PASS route must not call an extra VLM")


def _write_relative(
    root: Path,
    relative_path: str,
    content: bytes,
) -> ArtifactReceipt:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return ArtifactReceipt(
        path=relative_path,
        sha256=hashlib.sha256(content).hexdigest(),
    )


def _json_bytes(value: object) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _build_pass_bundle(
    root: Path,
    *,
    tamper_gate_reason: bool = False,
    replan_only: bool = False,
) -> tuple[Path, bytes, bytes]:
    if replan_only:
        problem_bytes = b"""
        (define (problem visual-gated-replan)
          (:domain domain_name)
          (:objects robot table1 bowl1 egg1)
          (:init
            (table table1)
            (bowl bowl1)
            (hand_free robot)
            (on_table egg1 table1)
            (on_table bowl1 table1)
            (clear egg1)
            (clear bowl1)
          )
          (:goal (in_bowl egg1 bowl1))
        )
        """
        plan_bytes = (
            b"(pick_from_table robot egg1 table1)\n"
            b"(stack robot egg1 bowl1)\n"
        )
        instruction = "Put the egg in the bowl."
    else:
        source_task = SOURCE_ROOT / "data/results/Unidomain/BlockWorld-1"
        problem_bytes = (source_task / "problem.pddl").read_bytes()
        plan_bytes = (source_task / "results.txt").read_bytes()
        source_tasks = json.loads(
            (SOURCE_ROOT / "data/tasks/tasks.json").read_text(
                encoding="utf-8"
            )
        )
        instruction = source_tasks["BlockWorld-1"]["instruction"]
    contract_bytes = (
        SOURCE_ROOT
        / "data/online_repair/physical_semantic_contract_v1.json"
    ).read_bytes()
    meta_bytes = (
        SOURCE_ROOT / "data/meta_domain/meta_domain.json"
    ).read_bytes()
    tasks_receipt = _write_relative(
        root,
        "data/tasks/tasks.json",
        _json_bytes(
            {
                "BlockWorld-1": {
                    "instruction": instruction,
                    "path": "BlockWorld/task_1.jpg",
                },
                "BlockWorld-2": {
                    "instruction": "regression placeholder",
                    "path": "BlockWorld/task_2.jpg",
                },
            }
        ),
    )
    meta_receipt = _write_relative(
        root,
        "data/meta_domain/meta_domain.json",
        meta_bytes,
    )
    group_receipt = _write_relative(
        root,
        "data/meta_domain/group_predicates.txt",
        b"fixture\n",
    )
    selection_receipt = _write_relative(
        root,
        "selection.md",
        b"frozen test selection\n",
    )
    contract_receipt = _write_relative(
        root,
        "data/online_repair/physical_contract.json",
        contract_bytes,
    )
    problem_receipt = _write_relative(
        root,
        "data/results/Unidomain/BlockWorld-1/problem.pddl",
        problem_bytes,
    )
    plan_receipt = _write_relative(
        root,
        "data/results/Unidomain/BlockWorld-1/results.txt",
        plan_bytes,
    )
    image_receipt = _write_relative(
        root,
        "data/tasks/BlockWorld/task_1.jpg",
        b"not-needed-on-pass",
    )

    cohort = {
        "schema_version": "unidomain-online-repair-cohort-v1",
        "cohort_id": "runner_contract_test",
        "claim_scope": (
            "author_followup_identified_failures_not_task_ids_published_in_paper"
        ),
        "paper_reported_total_tasks": 2,
        "paper_reported_successes": 1,
        "expected_failure_count": 1,
        "expected_regression_count": 1,
        "tasks_manifest": tasks_receipt.model_dump(mode="json"),
        "meta_domain": meta_receipt.model_dump(mode="json"),
        "group_predicates": group_receipt.model_dump(mode="json"),
        "selection_source": selection_receipt.model_dump(mode="json"),
        "released_result_root": "data/results/Unidomain",
        "task_ids": ["BlockWorld-1"],
    }
    cohort_receipt = _write_relative(
        root,
        "cohort.json",
        _json_bytes(cohort),
    )

    contract = PhysicalSemanticContract.model_validate_json(contract_bytes)
    problem = parse_problem_text(problem_bytes.decode("utf-8"))
    plan = parse_plan_text(plan_bytes.decode("utf-8"))
    gate = decide_selective_repair(
        instruction=instruction,
        problem=problem,
        plan=plan,
        contract=contract,
    ).model_dump(mode="json")
    expected_route = "replan_only" if replan_only else "passthrough"
    assert gate["route"] == expected_route
    if tamper_gate_reason:
        gate["reasons"][0] = "tampered but schema-valid reason"

    binding = {
        "schema_version": "unidomain-evaluation-binding-v1",
        "task_id": "BlockWorld-1",
        "instruction": instruction,
        "image": image_receipt.model_dump(mode="json"),
        "released_problem": problem_receipt.model_dump(mode="json"),
        "released_plan": plan_receipt.model_dump(mode="json"),
        "physical_contract": contract_receipt.model_dump(mode="json"),
        "meta_domain": meta_receipt.model_dump(mode="json"),
    }
    binding_receipt = _write_relative(
        root,
        "prepared/tasks/task_01/evaluation_binding.json",
        _json_bytes(binding),
    )
    gate_receipt = _write_relative(
        root,
        "prepared/tasks/task_01/gate_decision.json",
        _json_bytes(gate),
    )
    prepared = PreparedFailureCohort(
        schema_version="unidomain-prepared-failure-cohort-v1",
        cohort_id="runner_contract_test",
        cohort_manifest=cohort_receipt,
        physical_contract=contract_receipt,
        code_receipts=[],
        evaluation_phases=[
            EvaluationPhase(
                phase_id="failure15",
                order=1,
                task_ids=["BlockWorld-1"],
                gate="first",
            ),
            EvaluationPhase(
                phase_id="regression85",
                order=2,
                task_ids=["BlockWorld-2"],
                gate="second",
            ),
        ],
        prepared_tasks=[
            PreparedReviewTask(
                evaluation_task_id="BlockWorld-1",
                bundle_directory="prepared/tasks/task_01",
                artifacts={
                    "evaluation_binding": binding_receipt,
                    "gate_decision": gate_receipt,
                },
            )
        ],
    )
    prepared_path = root / "prepared/prepared_manifest.json"
    prepared_path.write_text(
        prepared.model_dump_json(indent=2),
        encoding="utf-8",
    )
    return prepared_path, problem_bytes, plan_bytes


def test_pass_route_makes_zero_calls_and_preserves_exact_source_bytes(tmp_path):
    prepared_path, problem_bytes, plan_bytes = _build_pass_bundle(tmp_path)
    agent = SpyAgent()
    output = tmp_path / "run"

    manifest = run_prepared_failure_task(
        agent=agent,
        repository_root=tmp_path,
        prepared_manifest_path=prepared_path,
        task_index=1,
        output_directory=output,
    )

    assert agent.calls == 0
    assert (output / "accepted_problem.pddl").read_bytes() == problem_bytes
    assert (output / "accepted_plan.txt").read_bytes() == plan_bytes
    assert manifest["baseline"]["accepted_byte_identity"] == {
        "problem_preserved": True,
        "plan_preserved": True,
    }
    assert manifest["release_mode"] == "four_certificate"
    assert manifest["visual_grounding"]["status"] == "NOT_APPLICABLE"
    assert manifest["visual_grounding"]["actual_vlm_calls"] == 0
    assert manifest["call_accounting"] == {
        "semantic_review_vlm_calls": 0,
        "visual_grounding_vlm_calls": 0,
        "total_extra_vlm_calls": 0,
    }
    assert not (output / "inference_image.jpg").exists()


@pytest.mark.parametrize(
    ("visual_status", "expected_accepted"),
    [
        ("PASS", True),
        ("FAIL", False),
        ("UNKNOWN", False),
    ],
)
def test_repaired_release_requires_visual_pass_by_default(
    tmp_path,
    monkeypatch,
    visual_status,
    expected_accepted,
):
    prepared_path, _, _ = _build_pass_bundle(
        tmp_path,
        replan_only=True,
    )

    def fake_planning(meta_domain_path, problems, save_dir):
        result_dir = Path(save_dir) / "results-0"
        result_dir.mkdir(parents=True)
        domain2file(meta_domain_path, result_dir / "domain.pddl")
        problem_json = result_dir / "problem.json"
        save_problem(*problems[0], problem_json)
        problem2file(problem_json, result_dir / "problem.pddl")
        plan_path = result_dir / "outputs.txt"
        plan_path.write_text(
            "(pick_from_table robot egg1 table1)\n"
            "(put_in_bowl robot egg1 bowl1 table1)\n",
            encoding="utf-8",
        )
        return plan_path

    visual_calls = []

    def fake_visual_grounding(**kwargs):
        visual_calls.append(kwargs)
        visual_dir = Path(kwargs["output_directory"])
        visual_dir.mkdir()
        (visual_dir / "certificate.json").write_text(
            json.dumps({"status": visual_status}),
            encoding="utf-8",
        )
        (visual_dir / "call_accounting.json").write_text(
            json.dumps(
                {
                    "actual_vlm_calls": 1,
                    "certificate_status": visual_status,
                }
            ),
            encoding="utf-8",
        )
        return SimpleNamespace(
            certificate=SimpleNamespace(status=visual_status),
            actual_vlm_calls=1,
            output_directory=visual_dir,
        )

    monkeypatch.setattr(runner_module, "planning", fake_planning)
    monkeypatch.setattr(
        runner_module,
        "run_visual_grounding_stage",
        fake_visual_grounding,
    )
    output = tmp_path / "run"
    manifest = run_prepared_failure_task(
        agent=SpyAgent(),
        repository_root=tmp_path,
        prepared_manifest_path=prepared_path,
        task_index=1,
        output_directory=output,
    )

    assert len(visual_calls) == 1
    assert manifest["release_mode"] == "four_certificate"
    assert manifest["planner"]["plan_accepted"] is expected_accepted
    assert manifest["planner"]["visual_grounding_status"] == visual_status
    assert manifest["call_accounting"] == {
        "semantic_review_vlm_calls": 0,
        "visual_grounding_vlm_calls": 1,
        "total_extra_vlm_calls": 1,
    }
    assert (output / "accepted_plan.txt").exists() is expected_accepted
    assert (output / "accepted_problem.pddl").exists() is expected_accepted


def test_prepared_tasks_must_exactly_follow_failure_phase_order():
    receipt = ArtifactReceipt(path="artifact", sha256="0" * 64)
    with pytest.raises(
        ValueError,
        match="one-to-one and in phase order",
    ):
        PreparedFailureCohort(
            schema_version="unidomain-prepared-failure-cohort-v1",
            cohort_id="cohort",
            cohort_manifest=receipt,
            physical_contract=receipt,
            code_receipts=[],
            evaluation_phases=[
                EvaluationPhase(
                    phase_id="failure15",
                    order=1,
                    task_ids=["task-a", "task-b"],
                    gate="first",
                ),
                EvaluationPhase(
                    phase_id="regression85",
                    order=2,
                    task_ids=[],
                    gate="second",
                ),
            ],
            prepared_tasks=[
                PreparedReviewTask(
                    evaluation_task_id="task-b",
                    bundle_directory="task-b",
                    artifacts={},
                ),
                PreparedReviewTask(
                    evaluation_task_id="task-a",
                    bundle_directory="task-a",
                    artifacts={},
                ),
            ],
        )


def test_evaluation_binding_requires_exactly_one_instruction_source():
    receipt = ArtifactReceipt(path="artifact", sha256="0" * 64)
    common = {
        "schema_version": "unidomain-evaluation-binding-v1",
        "task_id": "task-a",
        "image": receipt,
        "released_problem": receipt,
        "released_plan": receipt,
        "physical_contract": receipt,
        "meta_domain": receipt,
    }
    with pytest.raises(ValueError, match="Exactly one"):
        EvaluationBinding(**common)
    with pytest.raises(ValueError, match="Exactly one"):
        EvaluationBinding(
            **common,
            instruction="do it",
            instruction_receipt=receipt,
        )


def test_schema_valid_but_tampered_gate_is_rejected_before_agent_call(tmp_path):
    prepared_path, _, _ = _build_pass_bundle(
        tmp_path,
        tamper_gate_reason=True,
    )
    agent = SpyAgent()

    with pytest.raises(
        ValueError,
        match="receipt-bound recomputation",
    ):
        run_prepared_failure_task(
            agent=agent,
            repository_root=tmp_path,
            prepared_manifest_path=prepared_path,
            task_index=1,
            output_directory=tmp_path / "run",
        )

    assert agent.calls == 0


def test_canonical_lock_diff_allows_reviewed_change_but_not_unreviewed_change():
    contract = PhysicalSemanticContract.model_validate_json(
        (
            SOURCE_ROOT
            / "data/online_repair/physical_semantic_contract_v1.json"
        ).read_text(encoding="utf-8")
    )
    source = SOURCE_ROOT / "data/results/Unidomain/Kitchen-12"
    problem = parse_problem_text(
        (source / "problem.pddl").read_text(encoding="utf-8")
    )
    plan = parse_plan_text(
        (source / "results.txt").read_text(encoding="utf-8")
    )
    task_data = json.loads(
        (SOURCE_ROOT / "data/tasks/tasks.json").read_text(encoding="utf-8")
    )
    gate = decide_selective_repair(
        instruction=task_data["Kitchen-12"]["instruction"],
        problem=problem,
        plan=plan,
        contract=contract,
    )
    assert gate.locked_components[0] == "unreviewed_initial_state"
    reviewed = set(gate.physical_subjects)

    reviewed_index = next(
        index
        for index, atom in enumerate(problem.init)
        if atom.arguments and atom.arguments[0] in reviewed
    )
    reviewed_change = ProblemView(
        objects=list(problem.objects),
        init=[
            atom
            for index, atom in enumerate(problem.init)
            if index != reviewed_index
        ],
        goal=list(problem.goal),
    )
    _assert_locked_components_preserved(
        original=problem,
        reconstructed=reviewed_change,
        gate=gate,
        contract=contract,
    )

    unreviewed_index = next(
        index
        for index, atom in enumerate(reviewed_change.init)
        if not atom.arguments or atom.arguments[0] not in reviewed
    )
    unreviewed_change = reviewed_change.model_copy(
        update={
            "init": [
                atom
                for index, atom in enumerate(reviewed_change.init)
                if index != unreviewed_index
            ]
        }
    )
    with pytest.raises(ValueError, match="unreviewed_initial_state"):
        _assert_locked_components_preserved(
            original=problem,
            reconstructed=unreviewed_change,
            gate=gate,
            contract=contract,
        )

    # A targeted reviewer is allowed to abstain safely; the runner should
    # record no accepted plan instead of converting abstention into an error.
    _assert_locked_components_preserved(
        original=problem,
        reconstructed=None,
        gate=gate,
        contract=contract,
    )
