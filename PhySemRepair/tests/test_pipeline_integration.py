import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from physemrepair import pipeline as pipeline_module
from physemrepair.pddl_parsing import parse_problem_json_text

from unidomain.pddl.io import save_problem

BUNDLE_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = BUNDLE_ROOT / "benchmarks" / "failure15"
META_DOMAIN_PATH = BENCHMARK_ROOT / "meta_domain.json"
MANIFEST = json.loads((BENCHMARK_ROOT / "manifest.json").read_text(encoding="utf-8"))


class _NoNetworkAgent:
    model = "fake-vlm"
    _kwargs = {"temperature": 0.0}

    def __init__(self):
        self.calls = 0

    def call(self, *args, **kwargs):
        del args, kwargs
        self.calls += 1
        raise AssertionError("this test must not call a model")


class _InvalidReviewAgent:
    model = "invalid-review-vlm"
    _kwargs = {"temperature": 0.0}

    def __init__(self):
        self.calls = 0

    def call(self, *args, **kwargs):
        del args, kwargs
        self.calls += 1
        return "{}"


class _AgentFailure:
    model = "failing-vlm"
    _kwargs = {"temperature": 0.0}

    def call(self, *args, **kwargs):
        del args, kwargs
        raise ConnectionError("simulated network failure")


def _benchmark_task(task_id):
    return next(task for task in MANIFEST["tasks"] if task["task_id"] == task_id)


def _benchmark_path(value):
    return (BENCHMARK_ROOT / value).resolve()


def _image(tmp_path):
    path = tmp_path / "scene.jpg"
    path.write_bytes(b"image bytes are not decoded on local-only routes")
    return path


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


def test_passthrough_is_zero_review_and_byte_exact(tmp_path, monkeypatch):
    task = _benchmark_task("Combination-8")
    problem_path = _benchmark_path(task["baseline_problem"])
    first_pass_path = _benchmark_path(task["first_pass_problem"])
    source_plan = _benchmark_path(task["baseline_plan"])
    source_bytes = source_plan.read_bytes()
    agent = _NoNetworkAgent()

    def unexpected_planning(*args, **kwargs):
        del args, kwargs
        raise AssertionError("a passthrough route must not replan")

    monkeypatch.setattr(pipeline_module, "planning", unexpected_planning)
    output = tmp_path / "physemrepair"
    outcome = pipeline_module.run_physem_repair(
        instruction=task["instruction"],
        image_path=_benchmark_path(task["image"]),
        meta_domain_path=META_DOMAIN_PATH,
        problem_path=problem_path,
        source_plan_path=source_plan,
        first_pass_problem_path=first_pass_path,
        llm_agent=agent,
        output_directory=output,
    )

    assert outcome.disposition == "verified_exact_passthrough"
    assert outcome.accepted_plan_path == source_plan
    assert outcome.accepted_plan_path.read_bytes() == source_bytes
    assert agent.calls == 0
    report = json.loads((output / "result.json").read_text(encoding="utf-8"))
    assert report["repair_route"] == "passthrough"
    assert report["source_plan_preserved_byte_for_byte"] is True
    assert report["candidate_symbolic_valid"] is True
    assert report["visual_grounding_status"] == "NOT_APPLICABLE"
    assert report["call_accounting"] == {
        "semantic_review_vlm_calls": 0,
        "visual_grounding_vlm_calls": 0,
        "total_extra_vlm_calls": 0,
    }
    assert (output / "route_decision.json").is_file()
    assert not (output / "visual_grounding" / "region_stage").exists()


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

    monkeypatch.setattr(pipeline_module, "planning", unexpected_planning)
    output = tmp_path / "physemrepair"
    outcome = pipeline_module.run_physem_repair(
        instruction="Push the egg.",
        image_path=_image(tmp_path),
        meta_domain_path=META_DOMAIN_PATH,
        problem_path=problem_path,
        source_plan_path=source_plan,
        first_pass_problem_path=None,
        llm_agent=agent,
        output_directory=output,
    )

    assert outcome.disposition == "blocked_invalid_artifact"
    assert outcome.accepted_plan_path is None
    assert agent.calls == 0
    assert not (output / "guarded_replan").exists()


@pytest.mark.parametrize(
    ("task_id", "expected_disposition", "review_directory"),
    [
        ("Desktop-20", "goal_review_abstained", "goal"),
        ("Combination-16", "physical_review_abstained", "physical"),
    ],
)
def test_review_validation_exhaustion_is_safe_abstention(
    tmp_path,
    task_id,
    expected_disposition,
    review_directory,
):
    task = _benchmark_task(task_id)
    agent = _InvalidReviewAgent()
    output = tmp_path / "physemrepair"

    outcome = pipeline_module.run_physem_repair(
        instruction=task["instruction"],
        image_path=_benchmark_path(task["image"]),
        meta_domain_path=META_DOMAIN_PATH,
        problem_path=_benchmark_path(task["baseline_problem"]),
        source_plan_path=_benchmark_path(task["baseline_plan"]),
        first_pass_problem_path=_benchmark_path(task["first_pass_problem"]),
        llm_agent=agent,
        output_directory=output,
        review_max_attempts=2,
    )

    assert outcome.accepted is False
    assert outcome.disposition == expected_disposition
    assert agent.calls == 2
    report = json.loads((output / "result.json").read_text(encoding="utf-8"))
    assert report["accepted"] is False
    assert report["disposition"] == expected_disposition
    assert report["repair_route"] == outcome.gate.route
    assert report["release_mode"] == "four_certificate"
    assert report["call_accounting"] == {
        "semantic_review_vlm_calls": 2,
        "visual_grounding_vlm_calls": 0,
        "total_extra_vlm_calls": 2,
    }
    failure = json.loads((output / "reviews" / review_directory / "failure_manifest.json").read_text(encoding="utf-8"))
    assert failure["failure"] == "schema_validation_exhausted"


def test_agent_failure_is_not_converted_to_review_abstention(tmp_path):
    task = _benchmark_task("Desktop-20")
    output = tmp_path / "physemrepair"

    with pytest.raises(ConnectionError, match="simulated network failure"):
        pipeline_module.run_physem_repair(
            instruction=task["instruction"],
            image_path=_benchmark_path(task["image"]),
            meta_domain_path=META_DOMAIN_PATH,
            problem_path=_benchmark_path(task["baseline_problem"]),
            source_plan_path=_benchmark_path(task["baseline_plan"]),
            first_pass_problem_path=_benchmark_path(task["first_pass_problem"]),
            llm_agent=_AgentFailure(),
            output_directory=output,
        )

    assert not (output / "result.json").exists()
    failure = json.loads((output / "reviews" / "goal" / "failure_manifest.json").read_text(encoding="utf-8"))
    assert failure["failure"] == "agent_error"


def test_guarded_candidate_uses_exact_guarded_inputs(
    tmp_path,
    monkeypatch,
):
    problem_path = tmp_path / "problem.json"
    save_problem(*_bowl_problem(), problem_path)
    source_plan = tmp_path / "source_plan.txt"
    source_plan.write_text(
        "(pick_from_table robot egg1 table1)\n(stack robot egg1 bowl1)\n",
        encoding="utf-8",
    )
    repaired_text = "(pick_from_table robot egg1 table1)\n(put_in_bowl robot egg1 bowl1 table1)\n"

    def fake_planning(meta_domain_path, problems, save_dir):
        del meta_domain_path, problems
        plan_path = Path(save_dir) / "results-0" / "outputs.txt"
        plan_path.parent.mkdir(parents=True)
        plan_path.write_text(repaired_text, encoding="utf-8")
        return plan_path

    exact_inputs = []
    real_exact_validation = pipeline_module.validate_symbolic_plan

    def traced_exact_validation(*, meta_domain, problem, plan):
        exact_inputs.append(
            (
                "(stackable ?o)" in meta_domain["predicates"],
                any(atom.predicate == "stack_supported" for atom in problem.init),
            )
        )
        return real_exact_validation(
            meta_domain=meta_domain,
            problem=problem,
            plan=plan,
        )

    visual_calls = []

    def passing_visual_grounding(**kwargs):
        visual_calls.append(kwargs)
        return SimpleNamespace(
            certificate=SimpleNamespace(status="PASS"),
            actual_vlm_calls=1,
        )

    monkeypatch.setattr(pipeline_module, "planning", fake_planning)
    monkeypatch.setattr(
        pipeline_module,
        "run_visual_grounding_stage",
        passing_visual_grounding,
    )
    monkeypatch.setattr(
        pipeline_module,
        "validate_symbolic_plan",
        traced_exact_validation,
    )
    output = tmp_path / "physemrepair"
    outcome = pipeline_module.run_physem_repair(
        instruction="Put the egg in the bowl.",
        image_path=_image(tmp_path),
        meta_domain_path=META_DOMAIN_PATH,
        problem_path=problem_path,
        source_plan_path=source_plan,
        first_pass_problem_path=problem_path,
        llm_agent=_NoNetworkAgent(),
        output_directory=output,
    )

    assert outcome.disposition == "verified_guarded_replan"
    assert outcome.accepted
    assert visual_calls == []
    assert exact_inputs == [(False, False), (True, True)]
    report = json.loads((output / "result.json").read_text(encoding="utf-8"))
    assert report["source_symbolic_valid"] is False
    assert report["candidate_symbolic_valid"] is True
    assert report["visual_grounding_required"] is True
    assert report["plan_only_replan_visual_exemption_proven"] is True
    assert report["visual_grounding_status"] == "NOT_APPLICABLE"
    assert report["release_mode"] == "four_certificate"
    assert report["call_accounting"]["visual_grounding_vlm_calls"] == 0

    accepted_problem = parse_problem_json_text((output / "accepted_problem.json").read_text(encoding="utf-8"))
    assert accepted_problem.goal
