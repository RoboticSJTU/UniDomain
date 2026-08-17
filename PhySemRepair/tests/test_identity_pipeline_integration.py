import json
from pathlib import Path

from physemrepair import pipeline as pipeline_module

from unidomain.pddl.io import save_problem

BUNDLE_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = BUNDLE_ROOT / "benchmarks" / "failure15"
META_DOMAIN_PATH = BENCHMARK_ROOT / "meta_domain.json"
MANIFEST = json.loads(
    (BENCHMARK_ROOT / "manifest.json").read_text(encoding="utf-8")
)


class _ScriptedReviewAgent:
    model = "scripted-review-vlm"
    _kwargs = {"temperature": 0.0}

    def __init__(self, responses):
        self._responses = [
            json.dumps(response, ensure_ascii=False)
            for response in responses
        ]
        self.calls = 0

    def call(self, *args, **kwargs):
        del args, kwargs
        response = self._responses[self.calls]
        self.calls += 1
        return response


def _benchmark_task(task_id):
    return next(
        task
        for task in MANIFEST["tasks"]
        if task["task_id"] == task_id
    )


def _benchmark_path(value):
    return (BENCHMARK_ROOT / value).resolve()


def _image(tmp_path):
    image = tmp_path / "scene.jpg"
    image.write_bytes(b"structured review tests do not decode image bytes")
    return image


def _goal_literal_evidence(
    *,
    predicate,
    arguments,
    instruction_span,
    groundings,
):
    literal = {
        "predicate": predicate,
        "arguments": arguments,
        "negated": False,
    }
    return literal, {
        "literal": literal,
        "instruction_span": instruction_span,
        "argument_groundings": groundings,
    }


def _desktop_goal_review():
    tissue_goal, tissue_evidence = _goal_literal_evidence(
        predicate="on_table",
        arguments=["tissue", "table"],
        instruction_span="Put it on the table",
        groundings=[
            {
                "argument_index": 0,
                "object_id": "tissue",
                "referring_expression": "it",
                "basis": "instruction_identifier",
                "evidence": "The instruction uniquely identifies the tissue.",
            },
            {
                "argument_index": 1,
                "object_id": "table",
                "referring_expression": "the table",
                "basis": "symbolic_type",
                "evidence": "The roster contains one table.",
            },
        ],
    )
    stack_goal, stack_evidence = _goal_literal_evidence(
        predicate="on",
        arguments=["book_patisserie", "book_jam"],
        instruction_span="put the white book on the pink book",
        groundings=[
            {
                "argument_index": 0,
                "object_id": "book_patisserie",
                "referring_expression": "the white book",
                "basis": "visible_attribute",
                "evidence": "The selected title-bearing book appears white.",
            },
            {
                "argument_index": 1,
                "object_id": "book_jam",
                "referring_expression": "the pink book",
                "basis": "visible_attribute",
                "evidence": "The selected title-bearing book appears pink.",
            },
        ],
    )
    return {
        "schema_version": "unidomain-goal-state-review-v1",
        "status": "resolved",
        "confidence": 0.95,
        "goal": [tissue_goal, stack_goal],
        "evidence": [tissue_evidence, stack_evidence],
        "ambiguity_reasons": [],
    }


def _descriptive_book_goal_review():
    goal, evidence = _goal_literal_evidence(
        predicate="on",
        arguments=["white_book", "pink_book"],
        instruction_span="Put the white book on the pink book",
        groundings=[
            {
                "argument_index": 0,
                "object_id": "white_book",
                "referring_expression": "the white book",
                "basis": "visible_attribute",
                "evidence": "The white cover uniquely identifies the book.",
            },
            {
                "argument_index": 1,
                "object_id": "pink_book",
                "referring_expression": "the pink book",
                "basis": "visible_attribute",
                "evidence": "The pink cover uniquely identifies the book.",
            },
        ],
    )
    return {
        "schema_version": "unidomain-goal-state-review-v1",
        "status": "resolved",
        "confidence": 0.95,
        "goal": [goal],
        "evidence": [evidence],
        "ambiguity_reasons": [],
    }


def _two_books_on_table_review():
    return {
        "schema_version": "unidomain-physical-state-review-v1",
        "decisions": [
            {
                "subject": "white_book",
                "status": "resolved",
                "kind": "direct_support",
                "target": "table",
                "confidence": 0.95,
                "visible_evidence": (
                    "The white book visibly contacts the table surface."
                ),
                "alternatives": [],
            },
            {
                "subject": "pink_book",
                "status": "resolved",
                "kind": "direct_support",
                "target": "table",
                "confidence": 0.95,
                "visible_evidence": (
                    "The pink book visibly contacts the table surface."
                ),
                "alternatives": [],
            },
        ],
        "added_fixtures": [],
        "ordered_support_chains": [],
    }


def test_cross_pass_identity_conflict_stops_before_physical_review_and_planner(
    tmp_path,
    monkeypatch,
):
    task = _benchmark_task("Desktop-20")
    agent = _ScriptedReviewAgent([_desktop_goal_review()])

    def unexpected_planning(*args, **kwargs):
        del args, kwargs
        raise AssertionError("identity conflict must stop before planning")

    monkeypatch.setattr(
        pipeline_module,
        "planning",
        unexpected_planning,
    )
    output = tmp_path / "physemrepair"
    outcome = pipeline_module.run_physem_repair(
        instruction=task["instruction"],
        image_path=_benchmark_path(task["image"]),
        meta_domain_path=META_DOMAIN_PATH,
        problem_path=_benchmark_path(task["baseline_problem"]),
        source_plan_path=_benchmark_path(task["baseline_plan"]),
        first_pass_problem_path=_benchmark_path(
            task["first_pass_problem"]
        ),
        llm_agent=agent,
        output_directory=output,
    )

    assert outcome.accepted is False
    assert outcome.disposition == "cross_pass_identity_unresolved"
    assert agent.calls == 1
    assert not (output / "reviews" / "physical").exists()
    assert not (output / "guarded_replan").exists()
    assert not (output / "reconstruction_result.json").exists()

    scope = json.loads(
        (
            output
            / "identity"
            / "goal_conditioned_physical_scope.json"
        ).read_text(encoding="utf-8")
    )
    assert scope["added_subjects"] == ["book_patisserie"]
    assert scope["subjects_to_review"] == [
        "book_jam",
        "book_patisserie",
    ]

    audit = json.loads(
        (
            output
            / "identity"
            / "cross_pass_identity_audit.json"
        ).read_text(encoding="utf-8")
    )
    assert audit["status"] == "CONFLICT"
    assert {
        conflict["selected_object_id"]
        for conflict in audit["conflicts"]
    } == {"book_jam", "book_patisserie"}

    report = json.loads(
        (output / "result.json").read_text(encoding="utf-8")
    )
    assert report["requested_visual_reviews"] == [
        "goal_review",
        "physical_review",
    ]
    assert report["call_accounting"] == {
        "semantic_review_vlm_calls": 1,
        "visual_grounding_vlm_calls": 0,
        "total_extra_vlm_calls": 1,
    }


def test_clear_identity_audit_can_add_a_physical_review_to_goal_only_route(
    tmp_path,
    monkeypatch,
):
    problem_path = tmp_path / "problem.json"
    save_problem(
        ["robot", "white_book", "pink_book", "table"],
        [
            "(hand_free robot)",
            "(table table)",
            "(on_table white_book table)",
            "(on_table pink_book table)",
            "(clear white_book)",
            "(clear pink_book)",
        ],
        "(and (on pink_book white_book))",
        problem_path,
    )
    source_plan = tmp_path / "source_plan.txt"
    source_plan.write_text("", encoding="utf-8")
    agent = _ScriptedReviewAgent(
        [
            _descriptive_book_goal_review(),
            _two_books_on_table_review(),
        ]
    )

    def unsolved_planning(*args, **kwargs):
        del args, kwargs
        return None

    monkeypatch.setattr(
        pipeline_module,
        "planning",
        unsolved_planning,
    )
    output = tmp_path / "physemrepair"
    outcome = pipeline_module.run_physem_repair(
        instruction="Put the white book on the pink book.",
        image_path=_image(tmp_path),
        meta_domain_path=META_DOMAIN_PATH,
        problem_path=problem_path,
        source_plan_path=source_plan,
        first_pass_problem_path=problem_path,
        llm_agent=agent,
        output_directory=output,
    )

    assert outcome.gate.route == "targeted_joint_review"
    assert outcome.gate.physical_subjects == [
        "pink_book",
        "white_book",
    ]
    assert outcome.disposition == "guarded_replan_unsolved"
    assert agent.calls == 2

    scope = json.loads(
        (
            output
            / "identity"
            / "goal_conditioned_physical_scope.json"
        ).read_text(encoding="utf-8")
    )
    assert scope["existing_subjects"] == []
    assert scope["added_subjects"] == ["pink_book", "white_book"]
    assert scope["subjects_to_review"] == [
        "pink_book",
        "white_book",
    ]

    audit = json.loads(
        (
            output
            / "identity"
            / "cross_pass_identity_audit.json"
        ).read_text(encoding="utf-8")
    )
    assert audit["status"] == "CLEAR"
    physical_input = json.loads(
        (
            output
            / "reviews"
            / "physical"
            / "inference_view.json"
        ).read_text(encoding="utf-8")
    )
    assert physical_input["subjects_to_review"] == [
        "pink_book",
        "white_book",
    ]

    report = json.loads(
        (output / "result.json").read_text(encoding="utf-8")
    )
    assert report["requested_visual_reviews"] == [
        "goal_review",
        "physical_review",
    ]
    assert report["repair_route"] == "targeted_joint_review"
    initial_route = json.loads(
        (output / "route_decision_initial.json").read_text(
            encoding="utf-8"
        )
    )
    effective_route = json.loads(
        (output / "route_decision.json").read_text(encoding="utf-8")
    )
    escalation = json.loads(
        (output / "route_escalation.json").read_text(encoding="utf-8")
    )
    assert initial_route["route"] == "targeted_goal_review"
    assert effective_route["route"] == "targeted_joint_review"
    assert escalation["previous_route"] == "targeted_goal_review"
    assert escalation["effective_route"] == "targeted_joint_review"
    assert report["call_accounting"] == {
        "semantic_review_vlm_calls": 2,
        "visual_grounding_vlm_calls": 0,
        "total_extra_vlm_calls": 2,
    }


def test_dynamic_physical_review_exhaustion_counts_goal_and_physical_calls(
    tmp_path,
    monkeypatch,
):
    problem_path = tmp_path / "problem.json"
    save_problem(
        ["robot", "white_book", "pink_book", "table"],
        [
            "(hand_free robot)",
            "(table table)",
            "(on_table white_book table)",
            "(on_table pink_book table)",
            "(clear white_book)",
            "(clear pink_book)",
        ],
        "(and (on pink_book white_book))",
        problem_path,
    )
    source_plan = tmp_path / "source_plan.txt"
    source_plan.write_text("", encoding="utf-8")
    agent = _ScriptedReviewAgent(
        [
            _descriptive_book_goal_review(),
            {},
            {},
        ]
    )

    def unexpected_planning(*args, **kwargs):
        del args, kwargs
        raise AssertionError("failed physical review must stop before planning")

    monkeypatch.setattr(
        pipeline_module,
        "planning",
        unexpected_planning,
    )
    output = tmp_path / "physemrepair"
    outcome = pipeline_module.run_physem_repair(
        instruction="Put the white book on the pink book.",
        image_path=_image(tmp_path),
        meta_domain_path=META_DOMAIN_PATH,
        problem_path=problem_path,
        source_plan_path=source_plan,
        first_pass_problem_path=problem_path,
        llm_agent=agent,
        output_directory=output,
        review_max_attempts=2,
    )

    assert outcome.disposition == "physical_review_abstained"
    assert outcome.accepted is False
    assert agent.calls == 3
    assert not (output / "guarded_replan").exists()
    failure = json.loads(
        (
            output
            / "reviews"
            / "physical"
            / "failure_manifest.json"
        ).read_text(encoding="utf-8")
    )
    assert failure["failure"] == "schema_validation_exhausted"
    report = json.loads(
        (output / "result.json").read_text(encoding="utf-8")
    )
    assert report["requested_visual_reviews"] == [
        "goal_review",
        "physical_review",
    ]
    assert report["call_accounting"] == {
        "semantic_review_vlm_calls": 3,
        "visual_grounding_vlm_calls": 0,
        "total_extra_vlm_calls": 3,
    }
