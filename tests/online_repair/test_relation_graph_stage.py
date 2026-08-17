"""Tests for the independent, candidate-edge-blind relation graph stage."""

import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from unidomain.online_repair.relation_graph_stage import (
    CandidateRelationClaim,
    PhysicalParentAssignment,
    RelationGraphObservation,
    build_relation_graph_request,
    evaluate_candidate_relation_evidence,
    run_relation_graph_stage,
)
from unidomain.online_repair.visual_grounding import image_receipt
from unidomain.online_repair.visual_stage import (
    VisualRegionEntitySpec,
    VisualRegionRequest,
)


def _image(path: Path) -> Path:
    Image.new("RGB", (40, 30), (220, 220, 220)).save(path)
    return path


def _request(image: Path) -> VisualRegionRequest:
    return VisualRegionRequest(
        schema_version="unidomain-visual-region-request-v1",
        image=image_receipt(image),
        gravity_axis="positive_y",
        entities=[
            VisualRegionEntitySpec(
                object_id="cup",
                type_predicates=["cup"],
                evidence_role="required",
            ),
            VisualRegionEntitySpec(
                object_id="table",
                type_predicates=["table"],
                evidence_role="competitor_context",
                request_support_surfaces=True,
            ),
            VisualRegionEntitySpec(
                object_id="rack",
                type_predicates=["rack"],
                evidence_role="competitor_context",
                request_support_surfaces=True,
            ),
        ],
    )


def _assignments(*, evidence_kind: str = "visible_contact"):
    return [
        {
            "child_id": "cup",
            "status": "RESOLVED",
            "parent_id": "table",
            "relation_kind": "direct_support",
            "evidence_kind": evidence_kind,
            "confidence": 0.94,
            "evidence_cues": ["bottom rim visibly contacts table top"],
            "competing_parent_ids": [],
        },
        {
            "child_id": "table",
            "status": "UNOBSERVED",
            "parent_id": None,
            "relation_kind": None,
            "evidence_kind": None,
            "confidence": 0.93,
            "evidence_cues": ["table is a visible scene root"],
            "competing_parent_ids": [],
        },
        {
            "child_id": "rack",
            "status": "UNOBSERVED",
            "parent_id": None,
            "relation_kind": None,
            "evidence_kind": None,
            "confidence": 0.91,
            "evidence_cues": ["rack is a visible scene root"],
            "competing_parent_ids": [],
        },
    ]


class _RelationAgent:
    model = "trusted-relation-reviewer"
    _kwargs = {"temperature": 0.0}

    def __init__(
        self,
        *,
        wrong_id_first: bool = False,
        forged_producer_first: bool = False,
        always_invalid: bool = False,
        evidence_kind: str = "visible_contact",
    ):
        self.wrong_id_first = wrong_id_first
        self.forged_producer_first = forged_producer_first
        self.always_invalid = always_invalid
        self.evidence_kind = evidence_kind
        self.calls = 0
        self.prompts = []
        self.image_paths = []

    def call(self, prompt, image_path_list=None, n=1):
        assert image_path_list and len(image_path_list) == 1
        assert n == 1
        self.calls += 1
        self.prompts.append(prompt)
        self.image_paths.append(Path(image_path_list[0]))
        if self.always_invalid:
            return "{}"

        marker = "FROZEN EDGE-FREE ENTITY REQUEST:\n"
        encoded_request = prompt.split(marker, 1)[1].split(
            "\n\nOUTPUT JSON SCHEMA:",
            1,
        )[0]
        request = json.loads(encoded_request)
        assignments = _assignments(evidence_kind=self.evidence_kind)
        if self.wrong_id_first and self.calls == 1:
            assignments[0]["child_id"] = "invented_cup"
        response = {
            "schema_version": (
                "unidomain-relation-graph-observation-draft-v1"
            ),
            "image": request["image"],
            "gravity_axis": request["gravity_axis"],
            "assignments": assignments,
        }
        if self.forged_producer_first and self.calls == 1:
            response["producer"] = "forged-model-name"
        return json.dumps(response)


def _claim() -> CandidateRelationClaim:
    return CandidateRelationClaim(
        claim_id="never-show-this-candidate-edge",
        child_id="cup",
        parent_id="table",
        relation_kind="direct_support",
    )


def test_stage_is_edge_blind_runtime_binds_producer_and_accounts_artifacts(
    tmp_path,
):
    image = _image(tmp_path / "scene.png")
    request = _request(image)
    claim = _claim()
    agent = _RelationAgent()

    result = run_relation_graph_stage(
        request=request,
        image_path=image,
        agent=agent,
        output_directory=tmp_path / "relation_review",
    )

    assert result.observation is not None
    assert result.observation.producer == agent.model
    assert result.actual_vlm_calls == 1
    assert result.accounting.status == "COMPLETE"
    assert result.accounting.actual_vlm_calls == 1
    assert agent.calls == 1
    assert claim.claim_id not in agent.prompts[0]
    assert '"claims"' not in agent.prompts[0]
    assert "candidate_initial" not in agent.prompts[0]
    assert "evidence_role" not in agent.prompts[0]
    assert "request_support_surfaces" not in agent.prompts[0]
    assert "competitor_context" not in agent.prompts[0]

    inference = json.loads(
        (
            tmp_path
            / "relation_review/review_stage/inference_view.json"
        ).read_text(encoding="utf-8")
    )
    relation_request = build_relation_graph_request(request)
    assert inference == relation_request.model_dump(mode="json")
    assert "claims" not in inference
    assert all(
        set(entity) == {"object_id", "type_predicates"}
        for entity in inference["entities"]
    )
    persisted_request = json.loads(
        (tmp_path / "relation_review/request.json").read_text(
            encoding="utf-8"
        )
    )
    assert persisted_request == inference
    assert result.request == relation_request

    decision = evaluate_candidate_relation_evidence(
        claim=claim,
        observation=result.observation,
    )
    assert decision.status == "PASS"
    assert decision.reason == "strong_independent_evidence"

    for receipt in result.accounting.artifacts.values():
        artifact = tmp_path / "relation_review" / receipt.path
        assert artifact.is_file()
        assert hashlib.sha256(artifact.read_bytes()).hexdigest() == (
            receipt.sha256
        )


def test_wrong_entity_id_is_context_error_and_retried(tmp_path):
    image = _image(tmp_path / "scene.png")
    agent = _RelationAgent(wrong_id_first=True)

    result = run_relation_graph_stage(
        request=_request(image),
        image_path=image,
        agent=agent,
        output_directory=tmp_path / "relation_review",
        max_attempts=2,
    )

    assert result.observation is not None
    assert result.actual_vlm_calls == 2
    assert agent.calls == 2
    first_record = json.loads(
        (
            tmp_path
            / "relation_review/review_stage/attempt_01_record.json"
        ).read_text(encoding="utf-8")
    )
    assert first_record["status"] == "semantic_error"
    feedback = "\n".join(first_record["validation_feedback"])
    assert "missing requested entity assignments" in feedback
    assert "unexpected entity assignments" in feedback
    assert "invented_cup" in feedback
    assert "invented_cup" in agent.prompts[1]


def test_model_cannot_forge_runtime_producer(tmp_path):
    image = _image(tmp_path / "scene.png")
    agent = _RelationAgent(forged_producer_first=True)

    result = run_relation_graph_stage(
        request=_request(image),
        image_path=image,
        agent=agent,
        output_directory=tmp_path / "relation_review",
        max_attempts=2,
    )

    assert result.observation is not None
    assert result.observation.producer == agent.model
    assert result.actual_vlm_calls == 2
    first_record = json.loads(
        (
            tmp_path
            / "relation_review/review_stage/attempt_01_record.json"
        ).read_text(encoding="utf-8")
    )
    assert first_record["status"] == "schema_error"
    assert any(
        "producer" in row
        for row in first_record["validation_feedback"]
    )
    validated_draft = json.loads(
        (
            tmp_path / "relation_review/review_stage/validated.json"
        ).read_text(encoding="utf-8")
    )
    assert "producer" not in validated_draft


def test_projection_only_evidence_never_releases_candidate_claim():
    observation = RelationGraphObservation(
        schema_version="unidomain-relation-graph-observation-v1",
        image={
            "sha256": "0" * 64,
            "width": 40,
            "height": 30,
        },
        gravity_axis="positive_y",
        producer="runtime-model",
        assignments=[
            PhysicalParentAssignment.model_validate(item)
            for item in _assignments(evidence_kind="projection_only")
        ],
    )

    decision = evaluate_candidate_relation_evidence(
        claim=_claim(),
        observation=observation,
        min_confidence=0.80,
    )

    assert decision.status == "UNKNOWN"
    assert decision.reason == "projection_only"
    assert decision.observed_confidence == pytest.approx(0.94)


def test_projection_only_stage_output_is_valid_but_remains_unknown(tmp_path):
    image = _image(tmp_path / "scene.png")
    result = run_relation_graph_stage(
        request=_request(image),
        image_path=image,
        agent=_RelationAgent(evidence_kind="projection_only"),
        output_directory=tmp_path / "relation_review",
    )

    assert result.observation is not None
    assert result.actual_vlm_calls == 1
    decision = evaluate_candidate_relation_evidence(
        claim=_claim(),
        observation=result.observation,
    )
    assert decision.status == "UNKNOWN"
    assert decision.reason == "projection_only"


@pytest.mark.parametrize(
    ("relation_kind", "parent_id", "evidence_kind"),
    [
        ("direct_support", "table", "enclosure"),
        ("inside", "table", "visible_contact"),
        ("rack_membership", "rack", "visible_contact"),
    ],
)
def test_incompatible_evidence_kind_never_releases_candidate_claim(
    relation_kind,
    parent_id,
    evidence_kind,
):
    observation = RelationGraphObservation(
        schema_version="unidomain-relation-graph-observation-v1",
        image={
            "sha256": "0" * 64,
            "width": 40,
            "height": 30,
        },
        gravity_axis="positive_y",
        producer="runtime-model",
        assignments=[
            PhysicalParentAssignment(
                child_id="cup",
                status="RESOLVED",
                parent_id=parent_id,
                relation_kind=relation_kind,
                evidence_kind=evidence_kind,
                confidence=0.99,
                evidence_cues=["visually asserted but semantically wrong cue"],
            )
        ],
    )
    claim = CandidateRelationClaim(
        claim_id="typed-evidence-claim",
        child_id="cup",
        parent_id=parent_id,
        relation_kind=relation_kind,
    )

    decision = evaluate_candidate_relation_evidence(
        claim=claim,
        observation=observation,
    )

    assert decision.status == "UNKNOWN"
    assert decision.reason == "evidence_kind_incompatible"


def test_incompatible_evidence_kind_is_semantic_error_and_exhausts(tmp_path):
    image = _image(tmp_path / "scene.png")
    agent = _RelationAgent(evidence_kind="enclosure")

    result = run_relation_graph_stage(
        request=_request(image),
        image_path=image,
        agent=agent,
        output_directory=tmp_path / "relation_review",
        max_attempts=2,
    )

    assert result.observation is None
    assert result.actual_vlm_calls == 2
    first_record = json.loads(
        (
            tmp_path
            / "relation_review/review_stage/attempt_01_record.json"
        ).read_text(encoding="utf-8")
    )
    assert first_record["status"] == "semantic_error"
    assert any(
        "incompatible with direct_support" in feedback
        for feedback in first_record["validation_feedback"]
    )


@pytest.mark.parametrize(
    ("assignment", "reason"),
    [
        (
            {
                "child_id": "cup",
                "status": "AMBIGUOUS",
                "confidence": 0.7,
                "competing_parent_ids": ["table", "rack"],
            },
            "parent_ambiguous",
        ),
        (
            {
                "child_id": "cup",
                "status": "UNOBSERVED",
                "confidence": 0.2,
            },
            "relation_unobserved",
        ),
        (
            {
                "child_id": "cup",
                "status": "RESOLVED",
                "parent_id": "rack",
                "relation_kind": "rack_membership",
                "evidence_kind": "rack_slot",
                "confidence": 0.95,
                "evidence_cues": ["cup intersects a visible rack slot"],
            },
            "conflicting_parent_or_kind",
        ),
    ],
)
def test_ambiguity_missing_pixels_and_conflicts_remain_unknown(
    assignment,
    reason,
):
    observation = RelationGraphObservation(
        schema_version="unidomain-relation-graph-observation-v1",
        image={
            "sha256": "0" * 64,
            "width": 40,
            "height": 30,
        },
        gravity_axis="positive_y",
        producer="runtime-model",
        assignments=[PhysicalParentAssignment.model_validate(assignment)],
    )

    decision = evaluate_candidate_relation_evidence(
        claim=_claim(),
        observation=observation,
    )

    assert decision.status == "UNKNOWN"
    assert decision.reason == reason


def test_validation_exhaustion_is_auditable_unknown_result(tmp_path):
    image = _image(tmp_path / "scene.png")
    agent = _RelationAgent(always_invalid=True)

    result = run_relation_graph_stage(
        request=_request(image),
        image_path=image,
        agent=agent,
        output_directory=tmp_path / "relation_review",
        max_attempts=2,
    )

    assert result.observation is None
    assert result.actual_vlm_calls == 2
    assert result.accounting.status == "VALIDATION_EXHAUSTED"
    assert set(result.accounting.artifacts) == {
        "request",
        "failure_manifest",
    }
    decision = evaluate_candidate_relation_evidence(
        claim=_claim(),
        observation=result.observation,
    )
    assert decision.status == "UNKNOWN"
    assert decision.reason == "missing_child_observation"


def test_image_must_match_edge_free_request_receipt(tmp_path):
    first = _image(tmp_path / "first.png")
    request = _request(first)
    second = tmp_path / "second.png"
    Image.new("RGB", (40, 30), (10, 20, 30)).save(second)

    with pytest.raises(ValueError, match="do not match"):
        run_relation_graph_stage(
            request=request,
            image_path=second,
            agent=_RelationAgent(),
            output_directory=tmp_path / "relation_review",
        )

    assert not (tmp_path / "relation_review").exists()
