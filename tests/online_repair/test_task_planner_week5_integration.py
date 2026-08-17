import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from unidomain.online_repair.sexpr import parse_problem_text
from unidomain.pddl.io import save_domain, save_problem

ROOT = Path(__file__).resolve().parents[2]
pytestmark = pytest.mark.dataset
META_DOMAIN_PATH = ROOT / "data/meta_domain/meta_domain.json"
if not (ROOT / "data/tasks/tasks.json").is_file():
    pytest.skip("requires `unidomain download tasks`", allow_module_level=True)
TASKS = json.loads(
    (ROOT / "data/tasks/tasks.json").read_text(encoding="utf-8")
)
week5_module = importlib.import_module("unidomain.task_planner.week5")
pipeline_module = importlib.import_module("unidomain.task_planner.pipeline")


class _NoNetworkAgent:
    model = "fake-vlm"
    _kwargs = {"temperature": 0.0}

    def __init__(self, *args, **kwargs):
        del args, kwargs
        self.calls = 0

    def call(self, *args, **kwargs):
        del args, kwargs
        self.calls += 1
        raise AssertionError("this test must not call a model")

    def write_record(self, save_path):
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        Path(save_path).write_text(
            json.dumps({"nums_llm_call": self.calls}),
            encoding="utf-8",
        )


def _image(tmp_path):
    path = tmp_path / "scene.jpg"
    path.write_bytes(b"image bytes are not decoded on zero-review routes")
    return path


def _goal_expression(problem):
    return "(and " + " ".join(
        atom.canonical() for atom in problem.goal
    ) + ")"


def _save_view(problem, path):
    save_problem(
        list(problem.objects),
        [atom.canonical() for atom in problem.init],
        _goal_expression(problem),
        path,
    )


def _bowl_problem():
    return (
        ["robot", "table1", "bowl1", "egg1"],
        [
            "(table table1)",
            "(bowl bowl1)",
            "(hand_free robot)",
            "(on_table egg1 table1)",
            "(on_table bowl1 table1)",
            "(clear egg1)",
            "(clear bowl1)",
        ],
        "(and (in_bowl egg1 bowl1))",
    )


def test_week5_pass_is_zero_review_and_byte_exact(tmp_path, monkeypatch):
    task_id = "BlockWorld-1"
    released = ROOT / "data/results/Unidomain" / task_id
    problem = parse_problem_text(
        (released / "problem.pddl").read_text(encoding="utf-8")
    )
    problem_path = tmp_path / "problem.json"
    first_pass_path = tmp_path / "first_pass.json"
    _save_view(problem, problem_path)
    _save_view(problem, first_pass_path)
    source_plan = tmp_path / "source_plan.txt"
    source_bytes = (released / "results.txt").read_bytes()
    source_plan.write_bytes(source_bytes)
    agent = _NoNetworkAgent()

    def unexpected_planning(*args, **kwargs):
        del args, kwargs
        raise AssertionError("a PASS route must not replan")

    monkeypatch.setattr(week5_module, "planning", unexpected_planning)
    outcome = week5_module.run_verification_gated_repair(
        instruction=TASKS[task_id]["instruction"],
        image_path=_image(tmp_path),
        meta_domain_path=META_DOMAIN_PATH,
        problem_path=problem_path,
        source_plan_path=source_plan,
        first_pass_problem_path=first_pass_path,
        llm_agent=agent,
        output_directory=tmp_path / "week5",
    )

    assert outcome.disposition == "verified_exact_passthrough"
    assert outcome.accepted_plan_path == source_plan.resolve()
    assert outcome.accepted_plan_path.read_bytes() == source_bytes
    assert agent.calls == 0
    report = json.loads(
        (tmp_path / "week5/result.json").read_text(encoding="utf-8")
    )
    assert report["source_plan_preserved_byte_for_byte"] is True
    assert report["candidate_symbolic_valid"] is True
    assert report["visual_grounding_status"] == "NOT_APPLICABLE"
    assert report["call_accounting"] == {
        "semantic_review_vlm_calls": 0,
        "visual_grounding_vlm_calls": 0,
        "total_extra_vlm_calls": 0,
    }
    assert outcome.visual_grounding_certificate is not None
    assert outcome.visual_grounding_certificate.status == "NOT_APPLICABLE"
    assert not (tmp_path / "week5/visual_grounding/region_stage").exists()


def test_blocked_artifact_calls_neither_reviewer_nor_planner(
    tmp_path,
    monkeypatch,
):
    problem_path = tmp_path / "problem.json"
    save_problem(
        ["robot", "table1", "egg1"],
        [
            "(table table1)",
            "(hand_free robot)",
            "(on_table egg1 table1)",
            "(on_table ghost table1)",
        ],
        "(and (on_table egg1 table1))",
        problem_path,
    )
    source_plan = tmp_path / "source_plan.txt"
    source_plan.write_text("(push robot egg1)\n", encoding="utf-8")
    agent = _NoNetworkAgent()

    def unexpected_planning(*args, **kwargs):
        del args, kwargs
        raise AssertionError("a blocked artifact must fail closed")

    monkeypatch.setattr(week5_module, "planning", unexpected_planning)
    outcome = week5_module.run_verification_gated_repair(
        instruction="Push the egg.",
        image_path=_image(tmp_path),
        meta_domain_path=META_DOMAIN_PATH,
        problem_path=problem_path,
        source_plan_path=source_plan,
        first_pass_problem_path=None,
        llm_agent=agent,
        output_directory=tmp_path / "week5",
    )

    assert outcome.disposition == "blocked_invalid_artifact"
    assert outcome.accepted_plan_path is None
    assert agent.calls == 0
    assert not (tmp_path / "week5/guarded_replan").exists()


def test_guarded_candidate_exact_validation_uses_guarded_inputs(
    tmp_path,
    monkeypatch,
):
    problem_path = tmp_path / "problem.json"
    save_problem(*_bowl_problem(), problem_path)
    source_plan = tmp_path / "source_plan.txt"
    source_plan.write_text(
        "(pick_from_table robot egg1 table1)\n"
        "(stack robot egg1 bowl1)\n",
        encoding="utf-8",
    )
    repaired_text = (
        "(pick_from_table robot egg1 table1)\n"
        "(put_in_bowl robot egg1 bowl1 table1)\n"
    )

    def fake_planning(meta_domain_path, problems, save_dir):
        del meta_domain_path, problems
        plan_path = Path(save_dir) / "results-0/outputs.txt"
        plan_path.parent.mkdir(parents=True)
        plan_path.write_text(repaired_text, encoding="utf-8")
        return plan_path

    exact_inputs = []
    real_exact_validation = week5_module.validate_symbolic_plan

    def traced_exact_validation(*, meta_domain, problem, plan):
        exact_inputs.append(
            (
                "(stackable ?o)" in meta_domain["predicates"],
                any(
                    atom.predicate == "stack_supported"
                    for atom in problem.init
                ),
            )
        )
        return real_exact_validation(
            meta_domain=meta_domain,
            problem=problem,
            plan=plan,
        )

    monkeypatch.setattr(week5_module, "planning", fake_planning)
    visual_calls = []

    def passing_visual_grounding(**kwargs):
        visual_calls.append(kwargs)
        return SimpleNamespace(
            certificate=SimpleNamespace(status="PASS"),
            actual_vlm_calls=1,
        )

    monkeypatch.setattr(
        week5_module,
        "run_visual_grounding_stage",
        passing_visual_grounding,
    )
    monkeypatch.setattr(
        week5_module,
        "validate_symbolic_plan",
        traced_exact_validation,
    )
    outcome = week5_module.run_verification_gated_repair(
        instruction="Put the egg in the bowl.",
        image_path=_image(tmp_path),
        meta_domain_path=META_DOMAIN_PATH,
        problem_path=problem_path,
        source_plan_path=source_plan,
        first_pass_problem_path=problem_path,
        llm_agent=_NoNetworkAgent(),
        output_directory=tmp_path / "week5",
    )

    assert outcome.disposition == "verified_guarded_replan"
    assert outcome.accepted
    assert len(visual_calls) == 1
    assert exact_inputs == [(False, False), (True, True)]
    report = json.loads(
        (tmp_path / "week5/result.json").read_text(encoding="utf-8")
    )
    assert report["source_symbolic_valid"] is False
    assert report["candidate_symbolic_valid"] is True
    assert report["visual_grounding_required"] is True
    assert report["visual_grounding_status"] == "PASS"
    assert report["release_mode"] == "four_certificate"
    assert report["call_accounting"]["visual_grounding_vlm_calls"] == 1

    legacy_outcome = week5_module.run_verification_gated_repair(
        instruction="Put the egg in the bowl.",
        image_path=_image(tmp_path),
        meta_domain_path=META_DOMAIN_PATH,
        problem_path=problem_path,
        source_plan_path=source_plan,
        first_pass_problem_path=problem_path,
        llm_agent=_NoNetworkAgent(),
        output_directory=tmp_path / "week5_legacy",
        require_visual_grounding=False,
    )
    legacy_report = json.loads(
        (tmp_path / "week5_legacy/result.json").read_text(encoding="utf-8")
    )
    assert legacy_outcome.accepted
    assert (
        legacy_outcome.disposition
        == "legacy_three_certificate_guarded_replan"
    )
    assert legacy_report["release_mode"] == "legacy_three_certificate"
    assert legacy_report["visual_grounding_status"] is None
    assert len(visual_calls) == 1


def test_standard_pipeline_defaults_to_week5_and_never_publishes_fail_plan(
    tmp_path,
    monkeypatch,
):
    meta_dir = tmp_path / "meta"
    meta_dir.mkdir()
    meta_domain = json.loads(META_DOMAIN_PATH.read_text(encoding="utf-8"))
    save_domain(
        meta_domain["predicates"],
        meta_domain["operators"],
        meta_dir / "meta_domain.json",
    )
    (meta_dir / "group_predicates.txt").write_text(
        "\n".join(meta_domain["predicates"]),
        encoding="utf-8",
    )
    source_plan_text = (
        "(pick_from_table robot egg1 table1)\n"
        "(stack robot egg1 bowl1)\n"
    )

    monkeypatch.setattr(pipeline_module, "LLMAgent", _NoNetworkAgent)
    monkeypatch.setattr(
        pipeline_module,
        "_generate_problem",
        lambda **kwargs: [_bowl_problem()],
    )

    def baseline_planning(meta_domain_path, problems, save_dir):
        del meta_domain_path
        result_dir = Path(save_dir) / "results-0"
        result_dir.mkdir(parents=True)
        save_problem(*problems[0], result_dir / "problem.json")
        plan_path = result_dir / "outputs.txt"
        plan_path.write_text(source_plan_text, encoding="utf-8")
        return plan_path

    guarded_calls = []

    def unsolved_guarded_planning(meta_domain_path, problems, save_dir):
        guarded_calls.append((meta_domain_path, problems, save_dir))
        return None

    monkeypatch.setattr(pipeline_module, "planning", baseline_planning)
    monkeypatch.setattr(
        week5_module,
        "planning",
        unsolved_guarded_planning,
    )
    save_dir = tmp_path / "run"
    pipeline_module.task_planner_pipeline(
        image_path=_image(tmp_path),
        instruction="Put the egg in the bowl.",
        meta_domain_dir=meta_dir,
        save_dir=save_dir,
        require_filtering=False,
    )

    assert guarded_calls
    assert (save_dir / "solution.txt").read_text(encoding="utf-8") == (
        "No verified solution found."
    )
    assert source_plan_text not in (
        save_dir / "solution.txt"
    ).read_text(encoding="utf-8")
    week5_result = json.loads(
        (save_dir / "week5/result.json").read_text(encoding="utf-8")
    )
    assert week5_result["accepted"] is False
    assert week5_result["source_graph_status"] == "FAIL"
