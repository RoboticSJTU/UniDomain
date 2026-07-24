import json
from pathlib import Path

import pytest

from unidomain.phygraph.cli import _closed_inventory_hints
from unidomain.phygraph.cli import main as cli_main
from unidomain.phygraph.vlm_observer import observe_image_only_candidates

ROOT = Path(__file__).resolve().parents[2]
ORACLE_DIR = ROOT / "data" / "phygraph" / "oracle"


class _FakeAgent:
    model = "offline-cli-test"
    _kwargs = {"temperature": 0.0}

    def __init__(self, responses):
        self.responses = list(responses)

    def call(self, prompt, image_path_list=None, n=1):
        del prompt, image_path_list
        assert n == 1
        return self.responses.pop(0)


def _relation_response():
    return json.dumps(
        {
            "relation_candidates": [
                {
                    "kind": "direct_support",
                    "subject": "block_bottom",
                    "target": "table1",
                    "query_group": "location:block_bottom",
                    "rank": 1,
                    "judgment": "true",
                    "confidence": 0.9,
                    "probabilities": {
                        "true": 0.9,
                        "false": 0.05,
                        "unknown": 0.05,
                    },
                    "evidence": "block bottom touches the table",
                },
                {
                    "kind": "direct_support",
                    "subject": "block_top",
                    "target": "block_bottom",
                    "query_group": "location:block_top",
                    "rank": 1,
                    "judgment": "true",
                    "confidence": 0.9,
                    "probabilities": {
                        "true": 0.9,
                        "false": 0.05,
                        "unknown": 0.05,
                    },
                    "evidence": "top block touches the bottom block",
                },
            ],
            "property_candidates": [],
        }
    )


def _empty_relation_response():
    return json.dumps({"relation_candidates": [], "property_candidates": []})


def _strict_combination_run(tmp_path, name, image=None):
    oracle_path = ORACLE_DIR / "combination_16.json"
    hints, source_task = _closed_inventory_hints(oracle_path)
    return observe_image_only_candidates(
        image or ROOT / "data" / "tasks" / "Combination" / "task_16.jpg",
        tmp_path / name,
        scene_id="combination_16",
        source_task=source_task,
        inventory_mode="closed_inventory",
        closed_inventory=hints,
        agent=_FakeAgent([_empty_relation_response()]),
    )


def _strict_evaluate_args(run, output):
    return [
        "evaluate",
        "--candidate",
        str(run.candidate_scene_path),
        "--manifest",
        str(ROOT / "data" / "phygraph" / "week2_manifest.json"),
        "--manifest-scene",
        "combination_16",
        "--root",
        str(ROOT),
        "--output",
        str(output),
    ]


def test_closed_inventory_helper_exposes_only_visible_ids_and_categories():
    hints, source_task = _closed_inventory_hints(
        ORACLE_DIR / "desktop_16_image_only.json"
    )

    assert source_task == "Desktop-16"
    assert {hint["id"] for hint in hints}.isdisjoint({"robot1", "tissue1"})
    assert all(set(hint) == {"id", "category"} for hint in hints)


@pytest.mark.dataset
def test_verify_week2_cli():
    exit_code = cli_main(
        [
            "verify-week2",
            "--manifest",
            str(ROOT / "data" / "phygraph" / "week2_manifest.json"),
            "--root",
            str(ROOT),
        ]
    )

    assert exit_code == 0


def test_observe_replay_and_evaluate_cli(tmp_path):
    image = tmp_path / "scene.png"
    image.write_bytes(b"offline-cli-image")
    oracle_path = ORACLE_DIR / "stack_chain_synthetic.json"
    hints, source_task = _closed_inventory_hints(oracle_path)
    source_run = observe_image_only_candidates(
        image,
        tmp_path / "source",
        scene_id="stack_chain_synthetic",
        source_task=source_task,
        inventory_mode="closed_inventory",
        closed_inventory=hints,
        agent=_FakeAgent([_relation_response()]),
    )

    replay_dir = tmp_path / "replay"
    exit_code = cli_main(
        [
            "observe",
            "--image",
            str(image),
            "--scene-id",
            "stack_chain_synthetic",
            "--source-task",
            source_task,
            "--output",
            str(replay_dir),
            "--inventory-mode",
            "closed_inventory",
            "--replay-dir",
            str(source_run.save_dir),
        ]
    )
    assert exit_code == 0

    evaluation_path = tmp_path / "evaluation.json"
    exit_code = cli_main(
        [
            "evaluate",
            "--candidate",
            str(replay_dir / "raw_candidate_scene.json"),
            "--oracle",
            str(oracle_path),
            "--output",
            str(evaluation_path),
        ]
    )
    assert exit_code == 0
    report = json.loads(evaluation_path.read_text(encoding="utf-8"))
    assert len(report["samples"]) == 1
    assert report["samples"][0]["direct_parent"]["top1_accuracy"] == 1.0


@pytest.mark.dataset
def test_strict_evaluate_binds_manifest_image_candidate_and_oracle(tmp_path):
    run = _strict_combination_run(tmp_path, "strict_source")
    evaluation_path = tmp_path / "strict_evaluation.json"

    assert cli_main(_strict_evaluate_args(run, evaluation_path)) == 0
    report = json.loads(evaluation_path.read_text(encoding="utf-8"))
    assert report["strict_input_binding"]["verified"] is True
    assert report["strict_input_binding"]["gold_scope"] == (
        "visible_relations_from_oracle_fused"
    )
    assert report["strict_input_binding"]["scored_relation_count"] == 13


@pytest.mark.dataset
def test_strict_evaluate_rejects_wrong_image_even_with_matching_task_name(tmp_path):
    wrong_image = tmp_path / "wrong.jpg"
    wrong_image.write_bytes(b"a different image")
    run = _strict_combination_run(tmp_path, "wrong_image_source", wrong_image)

    with pytest.raises(ValueError, match="image checksum"):
        cli_main(_strict_evaluate_args(run, tmp_path / "wrong_image_eval.json"))


@pytest.mark.dataset
def test_strict_evaluate_rejects_tampered_candidate(tmp_path):
    run = _strict_combination_run(tmp_path, "tampered_source")
    run.candidate_scene_path.write_text(
        run.candidate_scene_path.read_text(encoding="utf-8") + "\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Candidate checksum"):
        cli_main(_strict_evaluate_args(run, tmp_path / "tampered_eval.json"))


@pytest.mark.dataset
def test_strict_evaluate_rejects_failed_run_manifest(tmp_path):
    run = _strict_combination_run(tmp_path, "failed_manifest_source")
    manifest = json.loads(run.manifest_path.read_text(encoding="utf-8"))
    manifest["status"] = "failed"
    run.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match="failed run manifest"):
        cli_main(_strict_evaluate_args(run, tmp_path / "failed_manifest_eval.json"))


def test_evaluate_returns_two_when_no_relation_attempt_is_schema_valid(tmp_path):
    image = tmp_path / "failed_sample.png"
    image.write_bytes(b"offline-cli-image")
    oracle_path = ORACLE_DIR / "stack_chain_synthetic.json"
    hints, source_task = _closed_inventory_hints(oracle_path)
    run = observe_image_only_candidates(
        image,
        tmp_path / "failed_sample_source",
        scene_id="stack_chain_synthetic",
        source_task=source_task,
        inventory_mode="closed_inventory",
        closed_inventory=hints,
        agent=_FakeAgent([_empty_relation_response()]),
    )
    candidate = json.loads(run.candidate_scene_path.read_text(encoding="utf-8"))
    relation_sample = next(
        sample for sample in candidate["samples"] if sample["stage"] == "relations"
    )
    relation_sample["status"] = "schema_error"
    run.candidate_scene_path.write_text(json.dumps(candidate), encoding="utf-8")
    evaluation_path = tmp_path / "failed_sample_evaluation.json"

    exit_code = cli_main(
        [
            "evaluate",
            "--candidate",
            str(run.candidate_scene_path),
            "--oracle",
            str(oracle_path),
            "--output",
            str(evaluation_path),
        ]
    )

    assert exit_code == 2
    report = json.loads(evaluation_path.read_text(encoding="utf-8"))
    assert report["protocol"]["has_schema_valid_sample"] is False
