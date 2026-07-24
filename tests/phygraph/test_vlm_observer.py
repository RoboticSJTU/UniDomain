from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import List, Optional, Union

import pytest

from unidomain.phygraph.vlm_observer import (
    DEFAULT_INVENTORY_PROMPT,
    InventoryMode,
    ReplayAgent,
    VLMOutputValidationError,
    observe_image_only_candidates,
)
from unidomain.phygraph.vlm_schemas import VLMInventoryOutput, VLMRelationOutput


class FakeAgent:
    def __init__(self, responses: List[Union[str, Exception]]) -> None:
        self.model = "fake-vlm"
        self._kwargs = {
            "temperature": 0.0,
            "api_key": "must-not-be-recorded",
            "nested": {"authorization": "must-not-be-recorded"},
        }
        self.responses = list(responses)
        self.calls = []

    def call(
        self,
        prompt: str,
        image_path_list: Optional[List[Path]] = None,
        n: int = 1,
    ) -> str:
        self.calls.append(
            {
                "prompt": prompt,
                "image_path_list": image_path_list,
                "n": n,
            }
        )
        if not self.responses:
            raise AssertionError("FakeAgent response queue exhausted")
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


@pytest.fixture
def image_path(tmp_path: Path) -> Path:
    path = tmp_path / "scene.png"
    path.write_bytes(b"offline-image-fixture")
    return path


def _inventory_dict() -> dict:
    return {
        "entities": [
            {
                "id": "plate_red",
                "category": "plate",
                "confidence": 0.9,
                "evidence": "visible red round object",
            },
            {
                "id": "rack1",
                "category": "rack",
                "confidence": 0.85,
                "evidence": "visible white rack",
            },
        ]
    }


def _inventory_json() -> str:
    return json.dumps(_inventory_dict())


def _relations_dict() -> dict:
    return {
        "relation_candidates": [
            {
                "kind": "direct_support",
                "subject": "plate_red",
                "target": "rack1",
                "query_group": "location:plate_red",
                "rank": 1,
                "judgment": "true",
                "confidence": 0.8,
                "probabilities": {
                    "true": 0.8,
                    "false": 0.05,
                    "unknown": 0.15,
                },
                "evidence": "plate base visibly contacts rack shelf",
                "uncertainty_reason": None,
            }
        ],
        "property_candidates": [],
    }


def _relations_json() -> str:
    return json.dumps(_relations_dict())


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def test_open_inventory_is_two_stage_image_only_and_audited(
    image_path: Path,
    tmp_path: Path,
) -> None:
    agent = FakeAgent([_inventory_json(), _relations_json()])
    save_dir = tmp_path / "open_run"

    result = observe_image_only_candidates(
        image_path,
        save_dir,
        scene_id="open_scene",
        source_task="Source-Task-Must-Not-Reach-Prompt",
        agent=agent,
    )

    assert result.inventory_mode == InventoryMode.OPEN
    assert isinstance(result.inventory, VLMInventoryOutput)
    assert isinstance(result.relations, VLMRelationOutput)
    assert result.candidate_scene.scene_id == "open_scene"
    assert result.candidate_scene.source_task == "Source-Task-Must-Not-Reach-Prompt"
    assert result.candidate_scene.input.observation_scope == "image_only"
    assert result.candidate_scene.input.instruction_supplied is False
    assert result.candidate_scene.input.goal_supplied is False
    assert [sample.sample_id for sample in result.candidate_scene.samples] == [
        "inventory_attempt_01",
        "relations_attempt_01",
    ]
    assert all(entity.origin == "vlm_detected" for entity in result.candidate_scene.entities)
    assert all(not entity.role_judgments for entity in result.candidate_scene.entities)
    assert result.candidate_scene.relation_candidates[0].sample_id == "relations_attempt_01"
    assert {item.evidence_type for item in result.candidate_scene.evidence} == {
        "full_image"
    }
    assert result.closed_inventory == ()
    assert len(agent.calls) == 2
    assert all(call["n"] == 1 for call in agent.calls)
    assert all(call["image_path_list"] == [image_path.resolve()] for call in agent.calls)

    inventory_prompt = agent.calls[0]["prompt"]
    relation_prompt = agent.calls[1]["prompt"]
    assert "{output_schema}" not in inventory_prompt
    assert "{inventory_json}" not in relation_prompt
    assert '"id": "plate_red"' in relation_prompt
    assert '"category": "plate"' in relation_prompt
    assert "visible red round object" not in relation_prompt
    assert "Source-Task-Must-Not-Reach-Prompt" not in inventory_prompt
    assert "Source-Task-Must-Not-Reach-Prompt" not in relation_prompt

    manifest = _load_json(result.manifest_path)
    assert manifest["status"] == "complete"
    assert manifest["scene_id"] == "open_scene"
    assert manifest["inventory_mode"] == "open_inventory"
    assert manifest["offline_replay"] is False
    assert manifest["model"] == "fake-vlm"
    assert manifest["kwargs"]["temperature"] == 0.0
    assert manifest["kwargs"]["api_key"] == "<redacted>"
    assert manifest["kwargs"]["nested"]["authorization"] == "<redacted>"
    assert manifest["image_sha256"] == hashlib.sha256(image_path.read_bytes()).hexdigest()
    assert manifest["total_latency_seconds"] >= 0.0
    assert result.candidate_scene_path == save_dir / "raw_candidate_scene.json"
    assert manifest["raw_candidate_scene_sha256"] == hashlib.sha256(
        result.candidate_scene_path.read_bytes()
    ).hexdigest()
    assert _load_json(result.candidate_scene_path) == result.candidate_scene.model_dump(
        mode="json"
    )

    for stage_name, expected_response in (
        ("inventory", _inventory_json()),
        ("relations", _relations_json()),
    ):
        stage = manifest["stages"][stage_name]
        prompt = (save_dir / stage["prompt_path"]).read_text(encoding="utf-8")
        assert stage["prompt_sha256"] == _sha256_text(prompt)
        assert stage["final_response_sha256"] == _sha256_text(expected_response)
        assert stage["latency_seconds"] >= 0.0
        assert len(stage["attempts"]) == 1
        attempt = stage["attempts"][0]
        assert attempt["valid"] is True
        assert (save_dir / attempt["raw_path"]).read_text(encoding="utf-8") == expected_response

    assert not (save_dir / "problem.pddl").exists()
    assert not (save_dir / "solution.txt").exists()
    assert not (save_dir / "phygraph.json").exists()


def test_closed_inventory_skips_inventory_call_and_accepts_only_id_category(
    image_path: Path,
    tmp_path: Path,
) -> None:
    agent = FakeAgent([_relations_json()])
    save_dir = tmp_path / "closed_run"
    hints = [
        {"id": "plate_red", "category": "plate"},
        {"id": "rack1", "category": "rack"},
    ]

    result = observe_image_only_candidates(
        image_path,
        save_dir,
        scene_id="closed_scene",
        inventory_mode="closed_inventory",
        closed_inventory=hints,
        agent=agent,
    )

    assert result.inventory is None
    assert [hint.as_dict() for hint in result.closed_inventory] == hints
    assert result.candidate_scene.input.inventory_mode == "closed_inventory"
    assert result.candidate_scene.samples[0].model == "system_closed_inventory"
    assert all(
        entity.origin == "supplied_inventory"
        for entity in result.candidate_scene.entities
    )
    assert {
        item.evidence_type
        for item in result.candidate_scene.evidence
        if item.sample_id == "inventory_system_0001"
    } == {"inventory"}
    assert len(agent.calls) == 1
    assert '"id": "plate_red"' in agent.calls[0]["prompt"]
    manifest = _load_json(result.manifest_path)
    assert manifest["stages"]["inventory"]["source"] == "system_id_category_hints"
    assert manifest["stages"]["inventory"]["attempts"] == []
    assert _load_json(save_dir / "inventory" / "validated.json") == {"entities": hints}

    closed_replay = observe_image_only_candidates(
        image_path,
        tmp_path / "closed_replay",
        scene_id="closed_scene",
        inventory_mode="closed_inventory",
        replay_dir=save_dir,
    )
    assert [hint.as_dict() for hint in closed_replay.closed_inventory] == hints
    assert closed_replay.relations == result.relations
    assert _load_json(closed_replay.manifest_path)["offline_replay"] is True

    rejected_agent = FakeAgent([_relations_json()])
    with pytest.raises(ValueError, match="exactly id/category"):
        observe_image_only_candidates(
            image_path,
            tmp_path / "leaky_closed_run",
            scene_id="leaky_closed_scene",
            inventory_mode="closed_inventory",
            closed_inventory=[
                {
                    "id": "plate_red",
                    "category": "plate",
                    "role": "movable",
                }
            ],
            agent=rejected_agent,
        )
    assert rejected_agent.calls == []


def test_strict_validation_retries_and_preserves_every_raw_attempt(
    image_path: Path,
    tmp_path: Path,
) -> None:
    invalid_inventory = _inventory_dict()
    invalid_inventory["unexpected"] = "strict schemas must reject this"
    invalid_json = json.dumps(invalid_inventory)
    agent = FakeAgent([invalid_json, _inventory_json(), _relations_json()])
    save_dir = tmp_path / "retry_run"

    result = observe_image_only_candidates(
        image_path,
        save_dir,
        scene_id="retry_scene",
        agent=agent,
        max_validation_attempts=2,
    )

    manifest = _load_json(result.manifest_path)
    attempts = manifest["stages"]["inventory"]["attempts"]
    assert [attempt["valid"] for attempt in attempts] == [False, True]
    assert (save_dir / attempts[0]["raw_path"]).read_text(encoding="utf-8") == invalid_json
    assert (save_dir / attempts[1]["raw_path"]).read_text(encoding="utf-8") == _inventory_json()
    assert manifest["stages"]["inventory"]["final_response_sha256"] == _sha256_text(
        _inventory_json()
    )


def test_validation_exhaustion_writes_failed_manifest(
    image_path: Path,
    tmp_path: Path,
) -> None:
    agent = FakeAgent(["{}", "{}"])
    save_dir = tmp_path / "failed_run"

    with pytest.raises(VLMOutputValidationError, match="strict validation"):
        observe_image_only_candidates(
            image_path,
            save_dir,
            scene_id="failed_scene",
            agent=agent,
            max_validation_attempts=2,
        )

    manifest = _load_json(save_dir / "run_manifest.json")
    assert manifest["status"] == "failed"
    attempts = manifest["stages"]["inventory"]["attempts"]
    assert len(attempts) == 2
    assert all(attempt["valid"] is False for attempt in attempts)
    assert manifest["stages"]["inventory"]["final_response_sha256"] is None


def test_api_error_is_audited_without_recording_exception_message(
    image_path: Path,
    tmp_path: Path,
) -> None:
    save_dir = tmp_path / "api_error_run"

    with pytest.raises(RuntimeError, match="sensitive-provider-message"):
        observe_image_only_candidates(
            image_path,
            save_dir,
            scene_id="api_error_scene",
            agent=FakeAgent([RuntimeError("sensitive-provider-message")]),
        )

    manifest = _load_json(save_dir / "run_manifest.json")
    attempt = manifest["stages"]["inventory"]["attempts"][0]
    assert attempt["sample_status"] == "api_error"
    assert attempt["call_error"] == "RuntimeError"
    assert "sensitive-provider-message" not in json.dumps(manifest)


def test_failed_rerun_removes_previous_scorable_candidate(
    image_path: Path,
    tmp_path: Path,
) -> None:
    save_dir = tmp_path / "reused_run"
    first = observe_image_only_candidates(
        image_path,
        save_dir,
        scene_id="reused_scene",
        inventory_mode="closed_inventory",
        closed_inventory=[
            {"id": "plate_red", "category": "plate"},
            {"id": "rack1", "category": "rack"},
        ],
        agent=FakeAgent([_relations_json()]),
    )
    assert first.candidate_scene_path.is_file()

    with pytest.raises(RuntimeError, match="provider-down"):
        observe_image_only_candidates(
            image_path,
            save_dir,
            scene_id="reused_scene",
            inventory_mode="closed_inventory",
            closed_inventory=[
                {"id": "plate_red", "category": "plate"},
                {"id": "rack1", "category": "rack"},
            ],
            agent=FakeAgent([RuntimeError("provider-down")]),
        )

    assert not first.candidate_scene_path.exists()
    assert _load_json(save_dir / "run_manifest.json")["status"] == "failed"

    restarted = observe_image_only_candidates(
        image_path,
        save_dir,
        scene_id="reused_scene",
        inventory_mode="closed_inventory",
        closed_inventory=[
            {"id": "plate_red", "category": "plate"},
            {"id": "rack1", "category": "rack"},
        ],
        agent=FakeAgent([_relations_json()]),
    )
    assert restarted.candidate_scene_path.is_file()
    with pytest.raises(FileNotFoundError):
        observe_image_only_candidates(
            tmp_path / "missing.png",
            save_dir,
            scene_id="reused_scene",
            inventory_mode="closed_inventory",
            closed_inventory=[
                {"id": "plate_red", "category": "plate"},
                {"id": "rack1", "category": "rack"},
            ],
            agent=FakeAgent([_relations_json()]),
        )
    assert not restarted.candidate_scene_path.exists()


def test_offline_replay_revalidates_recorded_responses_without_source_agent(
    image_path: Path,
    tmp_path: Path,
) -> None:
    source_dir = tmp_path / "source_run"
    source = observe_image_only_candidates(
        image_path,
        source_dir,
        scene_id="replay_scene",
        agent=FakeAgent([_inventory_json(), _relations_json()]),
    )
    replay_agent = ReplayAgent.from_run(source_dir)
    assert replay_agent.remaining == 2
    with pytest.raises(ValueError, match="through replay_dir"):
        observe_image_only_candidates(
            image_path,
            tmp_path / "unsafe_replay_agent",
            scene_id="replay_scene",
            agent=replay_agent,
        )

    replay_dir = tmp_path / "replay_run"
    replay = observe_image_only_candidates(
        image_path,
        replay_dir,
        scene_id="replay_scene",
        replay_dir=source_dir,
    )

    assert replay.inventory == source.inventory
    assert replay.relations == source.relations
    replay_manifest = _load_json(replay.manifest_path)
    assert replay_manifest["offline_replay"] is True
    assert replay_manifest["model"] == "offline-replay:fake-vlm"
    assert replay_manifest["source_run_model"] == "fake-vlm"
    assert replay_manifest["kwargs"]["source_manifest_sha256"] == hashlib.sha256(
        source.manifest_path.read_bytes()
    ).hexdigest()


def test_replay_rejects_source_directory_as_output_without_mutation(
    image_path: Path,
    tmp_path: Path,
) -> None:
    source_dir = tmp_path / "same_dir_source"
    source = observe_image_only_candidates(
        image_path,
        source_dir,
        scene_id="same_dir_scene",
        agent=FakeAgent([_inventory_json(), _relations_json()]),
    )
    manifest_before = source.manifest_path.read_bytes()
    candidate_before = source.candidate_scene_path.read_bytes()

    with pytest.raises(ValueError, match="must differ"):
        observe_image_only_candidates(
            image_path,
            source_dir,
            scene_id="same_dir_scene",
            replay_dir=source_dir,
        )

    assert source.manifest_path.read_bytes() == manifest_before
    assert source.candidate_scene_path.read_bytes() == candidate_before


@pytest.mark.parametrize(
    "mutation",
    ["prompt_bytes", "prompt_hash", "protocol_version"],
)
def test_replay_rejects_source_prompt_and_protocol_tampering(
    image_path: Path,
    tmp_path: Path,
    mutation: str,
) -> None:
    source_dir = tmp_path / f"tampered_source_{mutation}"
    source = observe_image_only_candidates(
        image_path,
        source_dir,
        scene_id="tampered_protocol_scene",
        agent=FakeAgent([_inventory_json(), _relations_json()]),
    )
    manifest = _load_json(source.manifest_path)
    if mutation == "prompt_bytes":
        prompt_path = source_dir / manifest["stages"]["inventory"]["prompt_path"]
        prompt_path.write_text(
            prompt_path.read_text(encoding="utf-8") + "\ntampered",
            encoding="utf-8",
        )
    elif mutation == "prompt_hash":
        manifest["stages"]["inventory"]["prompt_sha256"] = "0" * 64
        source.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    else:
        manifest["replay_protocol_version"] = "tampered_protocol"
        source.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="prompt|protocol"):
        observe_image_only_candidates(
            image_path,
            tmp_path / f"rejected_{mutation}",
            scene_id="tampered_protocol_scene",
            replay_dir=source_dir,
        )


def test_replay_requires_source_prompt_to_equal_current_rendering(
    image_path: Path,
    tmp_path: Path,
) -> None:
    template = DEFAULT_INVENTORY_PROMPT.read_text(encoding="utf-8")
    source_template = tmp_path / "source_inventory_prompt.txt"
    current_template = tmp_path / "current_inventory_prompt.txt"
    source_template.write_text(template + "\nSource prompt revision.\n", encoding="utf-8")
    current_template.write_text(template + "\nCurrent prompt revision.\n", encoding="utf-8")
    source_dir = tmp_path / "prompt_revision_source"
    observe_image_only_candidates(
        image_path,
        source_dir,
        scene_id="prompt_revision_scene",
        agent=FakeAgent([_inventory_json(), _relations_json()]),
        inventory_prompt_path=source_template,
    )

    with pytest.raises(ValueError, match="current rendered prompt"):
        observe_image_only_candidates(
            image_path,
            tmp_path / "prompt_revision_replay",
            scene_id="prompt_revision_scene",
            replay_dir=source_dir,
            inventory_prompt_path=current_template,
        )


@pytest.mark.parametrize(
    "mutation",
    ["inventory_bytes", "inventory_hash", "inventory_and_hash"],
)
def test_closed_replay_rejects_inventory_tampering(
    image_path: Path,
    tmp_path: Path,
    mutation: str,
) -> None:
    source_dir = tmp_path / f"closed_tamper_source_{mutation}"
    hints = [
        {"id": "plate_red", "category": "plate"},
        {"id": "rack1", "category": "rack"},
    ]
    source = observe_image_only_candidates(
        image_path,
        source_dir,
        scene_id="closed_tamper_scene",
        inventory_mode="closed_inventory",
        closed_inventory=hints,
        agent=FakeAgent([_relations_json()]),
    )
    manifest = _load_json(source.manifest_path)
    inventory_stage = manifest["stages"]["inventory"]
    inventory_path = source_dir / inventory_stage["validated_path"]
    if mutation == "inventory_hash":
        inventory_stage["validated_sha256"] = "0" * 64
    else:
        inventory_data = _load_json(inventory_path)
        inventory_data["entities"][1]["category"] = "table"
        inventory_path.write_text(
            json.dumps(inventory_data, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )
        if mutation == "inventory_and_hash":
            inventory_stage["validated_sha256"] = hashlib.sha256(
                inventory_path.read_bytes()
            ).hexdigest()
    source.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="inventory"):
        observe_image_only_candidates(
            image_path,
            tmp_path / f"closed_tamper_rejected_{mutation}",
            scene_id="closed_tamper_scene",
            inventory_mode="closed_inventory",
            replay_dir=source_dir,
        )


def test_closed_replay_rejects_different_supplied_hints(
    image_path: Path,
    tmp_path: Path,
) -> None:
    source_dir = tmp_path / "closed_hint_source"
    observe_image_only_candidates(
        image_path,
        source_dir,
        scene_id="closed_hint_scene",
        inventory_mode="closed_inventory",
        closed_inventory=[
            {"id": "plate_red", "category": "plate"},
            {"id": "rack1", "category": "rack"},
        ],
        agent=FakeAgent([_relations_json()]),
    )

    with pytest.raises(ValueError, match="differs from the source"):
        observe_image_only_candidates(
            image_path,
            tmp_path / "closed_hint_replay",
            scene_id="closed_hint_scene",
            inventory_mode="closed_inventory",
            closed_inventory=[
                {"id": "plate_red", "category": "plate"},
                {"id": "rack1", "category": "table"},
            ],
            replay_dir=source_dir,
        )


def test_no_agent_never_constructs_an_implicit_api_client(
    image_path: Path,
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="no API client is created implicitly"):
        observe_image_only_candidates(
            image_path,
            tmp_path / "no_agent",
            scene_id="no_agent_scene",
        )
