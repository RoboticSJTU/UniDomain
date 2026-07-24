import json

import pytest

from unidomain.online_repair.schemas import (
    EntityRosterEntry,
    GoalReviewInput,
    GoalStateReview,
    PhysicalReviewInput,
    PhysicalStateReview,
    PredicateDescriptor,
)
from unidomain.online_repair.structured_stage import (
    StructuredReviewValidationError,
    run_structured_stage,
)


class FakeAgent:
    model = "fake-gpt-4.1"
    kwargs = {"temperature": 0.0}

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def call(self, prompt, image_path_list=None, n=1):
        self.prompts.append(prompt)
        del image_path_list
        assert n == 1
        return self.responses.pop(0)


def _input():
    return GoalReviewInput(
        schema_version="unidomain-goal-review-input-v1",
        instruction="Put a on the table.",
        entity_roster=[
            EntityRosterEntry(object_id="a"),
            EntityRosterEntry(
                object_id="table1",
                type_predicates=["table"],
            ),
        ],
        allowed_goal_predicates=[
            PredicateDescriptor(
                name="on_table",
                arity=2,
                description="directly on table",
            )
        ],
    )


def test_structured_stage_records_invalid_attempt_then_valid_result(tmp_path):
    valid = GoalStateReview(
        schema_version="unidomain-goal-state-review-v1",
        status="ambiguous",
        confidence=0.4,
        ambiguity_reasons=["The referenced object is occluded."],
    ).model_dump_json()
    image = tmp_path / "image.jpg"
    image.write_bytes(b"fake-image-bytes")
    stage_dir = tmp_path / "goal_review"

    result = run_structured_stage(
        agent=FakeAgent(["not-json", valid]),
        prompt="prompt",
        inference_view=_input(),
        image_path=image,
        validator=GoalStateReview,
        stage_dir=stage_dir,
        max_attempts=3,
    )

    assert result.validated.status == "ambiguous"
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["accepted_attempt"] == 2
    assert manifest["sampling"] == {"temperature": 0.0}
    assert (stage_dir / "attempt_01_agent_response.txt").is_file()
    assert (stage_dir / "attempt_02_agent_response.txt").is_file()
    assert (stage_dir / "validated.json").is_file()


def test_structured_stage_never_overwrites_existing_directory(tmp_path):
    valid = GoalStateReview(
        schema_version="unidomain-goal-state-review-v1",
        status="ambiguous",
        confidence=0.4,
        ambiguity_reasons=["The referenced object is occluded."],
    ).model_dump_json()
    image = tmp_path / "image.jpg"
    image.write_bytes(b"fake-image-bytes")
    stage_dir = tmp_path / "goal_review"
    run_structured_stage(
        agent=FakeAgent([valid]),
        prompt="prompt",
        inference_view=_input(),
        image_path=image,
        validator=GoalStateReview,
        stage_dir=stage_dir,
    )
    before = {
        path.name: path.read_bytes()
        for path in stage_dir.iterdir()
        if path.is_file()
    }

    with pytest.raises(FileExistsError):
        run_structured_stage(
            agent=FakeAgent([valid]),
            prompt="different prompt",
            inference_view=_input(),
            image_path=image,
            validator=GoalStateReview,
            stage_dir=stage_dir,
        )

    after = {
        path.name: path.read_bytes()
        for path in stage_dir.iterdir()
        if path.is_file()
    }
    assert after == before


def test_structured_stage_retries_with_validation_feedback(tmp_path):
    invalid = {
        "schema_version": "unidomain-physical-state-review-v1",
        "decisions": [
            {
                "subject": "block1",
                "status": "resolved",
                "kind": "direct_support",
                "target": "floor_support",
                "confidence": 0.95,
                "visible_evidence": "The block touches the floor.",
            }
        ],
    }
    valid = {
        "schema_version": "unidomain-physical-state-review-v1",
        "decisions": [
            {
                "subject": "block1",
                "status": "resolved",
                "kind": "floor_support",
                "target": None,
                "confidence": 0.95,
                "visible_evidence": "The block directly touches the floor.",
            }
        ],
    }
    agent = FakeAgent([json.dumps(invalid), json.dumps(valid)])
    review_input = PhysicalReviewInput(
        schema_version="unidomain-physical-review-input-v1",
        entity_roster=[EntityRosterEntry(object_id="block1")],
        subjects_to_review=["block1"],
        physical_parent_kinds=[
            "direct_support",
            "inside",
            "held",
            "floor_support",
        ],
        allowed_new_fixture_types=[],
    )
    image = tmp_path / "image.jpg"
    image.write_bytes(b"fake-image-bytes")

    result = run_structured_stage(
        agent=agent,
        prompt="Return the physical parent.",
        inference_view=review_input,
        image_path=image,
        validator=PhysicalStateReview,
        stage_dir=tmp_path / "physical_review",
        max_attempts=3,
    )

    assert result.validated.decisions[0].kind == "floor_support"
    assert len(agent.prompts) == 2
    assert "failed validation" in agent.prompts[1]
    assert "kind label cannot be used as a target ID" in agent.prompts[1]
    first_record = json.loads(
        (
            tmp_path
            / "physical_review"
            / "attempt_01_record.json"
        ).read_text(encoding="utf-8")
    )
    assert first_record["status"] == "schema_error"
    assert first_record["validation_feedback"]


def test_structured_stage_retries_schema_valid_semantic_abstention(tmp_path):
    def response(confidence):
        return json.dumps(
            {
                "schema_version": "unidomain-physical-state-review-v1",
                "decisions": [
                    {
                        "subject": "block1",
                        "status": "resolved",
                        "kind": "floor_support",
                        "target": None,
                        "confidence": confidence,
                        "visible_evidence": (
                            "The lower face visibly contacts the floor."
                        ),
                    }
                ],
            }
        )

    agent = FakeAgent([response(0.65), response(0.95)])
    review_input = PhysicalReviewInput(
        schema_version="unidomain-physical-review-input-v1",
        entity_roster=[EntityRosterEntry(object_id="block1")],
        subjects_to_review=["block1"],
        physical_parent_kinds=[
            "direct_support",
            "inside",
            "held",
            "floor_support",
        ],
        allowed_new_fixture_types=[],
    )
    image = tmp_path / "image.jpg"
    image.write_bytes(b"fake-image-bytes")
    stage_dir = tmp_path / "physical_review"

    result = run_structured_stage(
        agent=agent,
        prompt="Return the physical parent.",
        inference_view=review_input,
        image_path=image,
        validator=PhysicalStateReview,
        stage_dir=stage_dir,
        max_attempts=3,
        semantic_validator=lambda review: (
            [
                "location confidence for block1 "
                f"{review.decisions[0].confidence:.3f} below 0.800"
            ]
            if review.decisions[0].confidence < 0.8
            else []
        ),
    )

    assert result.validated.decisions[0].confidence == 0.95
    assert len(agent.prompts) == 2
    assert "matched the schema" in agent.prompts[1]
    assert "location confidence for block1 0.650 below 0.800" in (
        agent.prompts[1]
    )
    first_record = json.loads(
        (stage_dir / "attempt_01_record.json").read_text(encoding="utf-8")
    )
    assert first_record["status"] == "semantic_error"
    assert first_record["validation_feedback"] == [
        "location confidence for block1 0.650 below 0.800"
    ]
    assert (
        stage_dir / "attempt_01_validated_candidate.json"
    ).is_file()
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["accepted_attempt"] == 2


def test_structured_stage_records_semantic_exhaustion(tmp_path):
    response = json.dumps(
        {
            "schema_version": "unidomain-physical-state-review-v1",
            "decisions": [
                {
                    "subject": "block1",
                    "status": "not_visible",
                    "kind": None,
                    "target": None,
                    "confidence": 0.0,
                    "visible_evidence": "The block is fully occluded.",
                }
            ],
        }
    )
    review_input = PhysicalReviewInput(
        schema_version="unidomain-physical-review-input-v1",
        entity_roster=[EntityRosterEntry(object_id="block1")],
        subjects_to_review=["block1"],
        physical_parent_kinds=[
            "direct_support",
            "inside",
            "held",
            "floor_support",
        ],
        allowed_new_fixture_types=[],
    )
    image = tmp_path / "image.jpg"
    image.write_bytes(b"fake-image-bytes")
    stage_dir = tmp_path / "physical_review"

    with pytest.raises(
        StructuredReviewValidationError,
        match="failed after 2 attempts",
    ):
        run_structured_stage(
            agent=FakeAgent([response, response]),
            prompt="Return the physical parent.",
            inference_view=review_input,
            image_path=image,
            validator=PhysicalStateReview,
            stage_dir=stage_dir,
            max_attempts=2,
            semantic_validator=lambda _review: [
                "physical location unresolved for block1: not_visible"
            ],
        )

    failure = json.loads(
        (stage_dir / "failure_manifest.json").read_text(encoding="utf-8")
    )
    assert failure["failure"] == "semantic_validation_exhausted"
    assert len(failure["attempts"]) == 2


def test_ambiguous_goal_can_preserve_only_certain_partial_literals():
    atom = {
        "predicate": "on_table",
        "arguments": ["a", "table1"],
        "negated": False,
    }
    review = GoalStateReview.model_validate(
        {
            "schema_version": "unidomain-goal-state-review-v1",
            "status": "ambiguous",
            "confidence": 0.7,
            "goal": [atom],
            "evidence": [
                {
                    "literal": atom,
                    "instruction_span": "Put a on the table.",
                    "argument_groundings": [
                        {
                            "argument_index": 0,
                            "object_id": "a",
                            "referring_expression": "a",
                            "basis": "instruction_identifier",
                            "evidence": "The object is explicitly named.",
                        },
                        {
                            "argument_index": 1,
                            "object_id": "table1",
                            "referring_expression": "the table",
                            "basis": "symbolic_type",
                            "evidence": "The roster has one table.",
                        },
                    ],
                }
            ],
            "ambiguity_reasons": [
                "A second requested relation cannot be grounded."
            ],
        }
    )

    assert review.status == "ambiguous"
    assert [item.canonical() for item in review.goal] == [
        "(on_table a table1)"
    ]
