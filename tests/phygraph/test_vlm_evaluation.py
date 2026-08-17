import json
from pathlib import Path

import pytest

from unidomain.phygraph.schemas import OracleScene, RelationKind, TruthValue
from unidomain.phygraph.vlm_evaluation import evaluate_closed_inventory
from unidomain.phygraph.vlm_observer import observe_image_only_candidates
from unidomain.phygraph.vlm_schemas import RawVLMCandidateScene

ROOT = Path(__file__).resolve().parents[2]
ORACLE_DIR = ROOT / "data" / "phygraph" / "oracle"


class _EmptyRelationAgent:
    model = "offline-empty-relation-test"
    kwargs = {"temperature": 0.0}

    def call(self, prompt, image_path_list=None, n=1):
        return json.dumps(
            {
                "relation_candidates": [],
                "property_candidates": [],
            }
        )


def _oracle(name):
    return OracleScene.model_validate(
        json.loads((ORACLE_DIR / name).read_text(encoding="utf-8"))
    )


def _candidate(
    candidate_id,
    sample_id,
    kind,
    subject,
    target,
    judgment,
    probabilities,
    *,
    rank=1,
    query_group=None,
):
    return {
        "candidate_id": candidate_id,
        "sample_id": sample_id,
        "kind": RelationKind(kind).value,
        "subject": subject,
        "target": target,
        "judgment": TruthValue(judgment).value,
        "confidence": probabilities[judgment],
        "probabilities": probabilities,
        "query_group": query_group or f"location:{subject}",
        "rank": rank,
        "evidence_ids": [f"e_{candidate_id}"],
        "uncertainty_reason": (
            "visually_uncertain" if judgment == "unknown" else None
        ),
    }


def _prediction(
    scene_id,
    candidates_by_sample,
    *,
    source_task=None,
    inventory_mode="closed_inventory",
    inventory_ids=None,
    extra_sample_ids=(),
):
    sample_ids = list(candidates_by_sample) + list(extra_sample_ids)
    samples = [
        {
            "sample_id": sample_id,
            "stage": (
                "relations"
                if sample_id in candidates_by_sample
                else "system_inventory"
            ),
            "model": "offline-test-model",
            "sample_index": index,
            "temperature": 0.0,
            "prompt_sha256": "1" * 64,
            "raw_response_sha256": "2" * 64,
            "status": "valid",
        }
        for index, sample_id in enumerate(sample_ids)
    ]
    candidates = [
        candidate
        for sample_candidates in candidates_by_sample.values()
        for candidate in sample_candidates
    ]
    evidence = [
        {
            "evidence_id": candidate["evidence_ids"][0],
            "sample_id": candidate["sample_id"],
            "evidence_type": "full_image",
            "observation": "offline evaluator test evidence",
        }
        for candidate in candidates
    ]
    candidate_entity_ids = {
        endpoint
        for candidate in candidates
        for endpoint in (candidate["subject"], candidate["target"])
    }
    entity_ids = sorted(
        candidate_entity_ids
        if inventory_ids is None
        else candidate_entity_ids | set(inventory_ids)
    )
    return RawVLMCandidateScene.model_validate(
        {
            "scene_id": scene_id,
            "source_task": source_task,
            "input": {
                "image": "offline-test.jpg",
                "image_sha256": "0" * 64,
                "observation_scope": "image_only",
                "inventory_mode": inventory_mode,
                "instruction_supplied": False,
                "goal_supplied": False,
                "prompt_version": "test-prompt-v1",
                "ontology_version": "test-ontology-v1",
            },
            "samples": samples,
            "evidence": evidence,
            "entities": [
                {"id": entity_id, "origin": "supplied_inventory"}
                for entity_id in entity_ids
            ],
            "relation_candidates": candidates,
        }
    )


def _prediction_with_attempt_statuses(oracle, statuses):
    prediction = _prediction(
        oracle.scene_id,
        {"placeholder": []},
        inventory_ids=[entity.id for entity in oracle.entities],
    )
    data = prediction.model_dump(mode="json")
    data["samples"] = [
        {
            "sample_id": f"relations_attempt_{index:02d}",
            "stage": "relations",
            "model": "offline-test-model",
            "sample_index": index - 1,
            "temperature": 0.0,
            "prompt_sha256": "1" * 64,
            "raw_response_sha256": (
                None if status == "api_error" else "2" * 64
            ),
            "status": status,
        }
        for index, status in enumerate(statuses, start=1)
    ]
    return RawVLMCandidateScene.model_validate(data)


def test_primary_metrics_use_planning_gold_and_keep_all_edge_diagnostics():
    oracle = _oracle("unknown_location_synthetic.json")
    candidates = [
        _candidate(
            "c1",
            "sample_a",
            "direct_support",
            "rack1",
            "table1",
            "true",
            {"true": 0.8, "false": 0.1, "unknown": 0.1},
        ),
        _candidate(
            "c2",
            "sample_a",
            "direct_support",
            "plate_red",
            "rack1",
            "unknown",
            {"true": 0.1, "false": 0.2, "unknown": 0.7},
        ),
        # This triple has no explicit Oracle T/F/U label.  It must never become
        # an implicit false example, regardless of its VLM judgment.
        _candidate(
            "c3",
            "sample_a",
            "held",
            "plate_red",
            "robot1",
            "false",
            {"true": 0.1, "false": 0.8, "unknown": 0.1},
            rank=2,
        ),
    ]
    prediction = _prediction(oracle.scene_id, {"sample_a": candidates})

    report = evaluate_closed_inventory(prediction, oracle)
    sample = report.samples[0]
    metrics = sample.ternary

    assert report.primary_gold_scope == "planning_relevant_only"
    assert metrics.explicit_gold_count == 2
    assert metrics.covered_count == 1
    assert metrics.coverage == 0.5
    assert metrics.strict_accuracy == 0.5
    assert metrics.covered_accuracy == 1.0
    assert metrics.macro_f1 == pytest.approx(2 / 3)
    assert metrics.multiclass_brier == pytest.approx(0.14)
    assert metrics.gold_unknown_count == 2
    assert metrics.gold_unknown_coverage == 0.5
    assert metrics.gold_unknown_recall == 0.5
    assert metrics.predicted_unknown_fraction == 1.0
    assert metrics.missing_prediction_triples == [
        "direct_support(plate_red, table1)"
    ]
    assert metrics.unscored_prediction_triples == [
        "direct_support(rack1, table1)",
        "held(plate_red, robot1)",
    ]
    assert sample.direct_parent.query_count == 0
    assert sample.direct_parent.top1_accuracy is None

    all_edges = sample.all_edge_ternary
    assert all_edges.explicit_gold_count == 3
    assert all_edges.covered_count == 2
    assert all_edges.coverage == pytest.approx(2 / 3)
    assert all_edges.strict_accuracy == pytest.approx(2 / 3)
    assert all_edges.multiclass_brier == pytest.approx((0.06 + 0.14) / 2)
    assert all_edges.unscored_prediction_triples == [
        "held(plate_red, robot1)"
    ]
    assert sample.all_edge_direct_parent.query_count == 1
    assert sample.all_edge_direct_parent.top1_accuracy == 1.0


def test_desktop_image_only_unknown_is_not_scored_as_instruction_truth():
    oracle = _oracle("desktop_16_image_only.json")
    candidate = _candidate(
        "c1",
        "sample_a",
        "direct_support",
        "book_white",
        "rack1",
        "true",
        {"true": 0.9, "false": 0.05, "unknown": 0.05},
    )
    visible_inventory = [entity.id for entity in oracle.entities if entity.observed]
    prediction = _prediction(
        "desktop_16",
        {"sample_a": [candidate]},
        source_task="Desktop-16",
        inventory_ids=visible_inventory,
    )

    result = evaluate_closed_inventory(prediction, oracle)
    metrics = result.samples[0].ternary

    assert result.oracle_observation_scope == "image_only"
    assert result.excluded_gold_count == 3
    assert result.excluded_gold_triples == [
        "direct_support(tissue1, table1)",
        "held(tissue1, robot1)",
        "inside(tissue1, drawer_yellow)",
    ]
    assert result.all_edge_excluded_gold_count == 3
    assert result.all_edge_excluded_gold_triples == result.excluded_gold_triples
    assert metrics.explicit_gold_count == 4
    assert result.samples[0].all_edge_ternary.explicit_gold_count == 7
    assert metrics.gold_unknown_count == 0
    assert metrics.gold_unknown_coverage is None
    assert metrics.gold_unknown_recall is None
    assert metrics.correct_count == 1


def test_protocol_metrics_count_failed_retries_in_schema_valid_denominator():
    oracle = _oracle("stack_chain_synthetic.json")
    prediction = _prediction_with_attempt_statuses(
        oracle,
        ["invalid_json", "schema_error", "api_error", "valid"],
    )

    report = evaluate_closed_inventory(prediction, oracle)

    assert report.protocol.attempt_count == 4
    assert report.protocol.schema_valid_count == 1
    assert report.protocol.schema_invalid_count == 3
    assert report.protocol.schema_valid_rate == 0.25
    assert report.protocol.retry_count == 3
    assert report.protocol.has_schema_valid_sample is True
    assert report.protocol.status_counts == {
        "valid": 1,
        "invalid_json": 1,
        "schema_error": 1,
        "api_error": 1,
    }
    assert report.protocol.failed_sample_ids == [
        "relations_attempt_01",
        "relations_attempt_02",
        "relations_attempt_03",
    ]
    assert [sample.status for sample in report.samples] == [
        "invalid_json",
        "schema_error",
        "api_error",
        "valid",
    ]
    assert [sample.schema_valid for sample in report.samples] == [
        False,
        False,
        False,
        True,
    ]
    assert all(sample.num_candidates == 0 for sample in report.samples)
    assert all(
        sample.ternary.strict_accuracy == 0.0 for sample in report.samples
    )


def test_all_failed_relation_attempts_remain_reportable():
    oracle = _oracle("stack_chain_synthetic.json")
    prediction = _prediction_with_attempt_statuses(
        oracle,
        ["invalid_json", "schema_error", "api_error"],
    )

    report = evaluate_closed_inventory(prediction, oracle)

    assert report.protocol.attempt_count == 3
    assert report.protocol.schema_valid_count == 0
    assert report.protocol.schema_valid_rate == 0.0
    assert report.protocol.has_schema_valid_sample is False
    assert len(report.samples) == 3
    assert all(sample.schema_valid is False for sample in report.samples)
    assert all(sample.ternary.coverage == 0.0 for sample in report.samples)
    assert all(
        sample.direct_parent.top1_accuracy == 0.0
        for sample in report.samples
    )


def test_missing_relation_stage_is_rejected_instead_of_returning_empty_samples():
    oracle = _oracle("stack_chain_synthetic.json")
    prediction = _prediction(
        oracle.scene_id,
        {},
        inventory_ids=[entity.id for entity in oracle.entities],
        extra_sample_ids=("inventory_only",),
    )

    with pytest.raises(ValueError, match="no relation-stage attempts"):
        evaluate_closed_inventory(prediction, oracle)


def test_exact_immediate_parent_ranking_and_transitive_shortcut():
    data = json.loads(
        (ORACLE_DIR / "stack_chain_synthetic.json").read_text(encoding="utf-8")
    )
    data["relations"].append(
        {
            "kind": "direct_support",
            "subject": "block_top",
            "target": "table1",
            "truth": "false",
            "provenance": "test",
        }
    )
    oracle = OracleScene.model_validate(data)
    candidates = [
        _candidate(
            "bottom_parent",
            "sample_a",
            "direct_support",
            "block_bottom",
            "table1",
            "true",
            {"true": 0.95, "false": 0.02, "unknown": 0.03},
            rank=1,
        ),
        _candidate(
            "top_parent",
            "sample_a",
            "direct_support",
            "block_top",
            "block_bottom",
            "true",
            {"true": 0.7, "false": 0.1, "unknown": 0.2},
            rank=2,
        ),
        _candidate(
            "top_shortcut",
            "sample_a",
            "direct_support",
            "block_top",
            "table1",
            "true",
            {"true": 0.9, "false": 0.05, "unknown": 0.05},
            rank=1,
        ),
    ]
    prediction = _prediction(oracle.scene_id, {"sample_a": candidates})

    sample = evaluate_closed_inventory(
        prediction, oracle, recall_ks=(1, 2)
    ).samples[0]

    assert sample.direct_parent.query_count == 2
    assert sample.direct_parent.hit_count == 2
    assert sample.direct_parent.top1_count == 1
    assert sample.direct_parent.top1_accuracy == 0.5
    assert sample.direct_parent.recall_at_k == {1: 0.5, 2: 1.0}
    assert sample.direct_parent.mean_reciprocal_rank == pytest.approx(0.75)
    assert sample.structural.transitive_shortcuts == [
        "direct_support(block_top, table1)"
    ]
    assert set(sample.structural.multi_location_subjects) == {"block_top"}


def test_samples_are_scored_independently_without_pooling_or_best_of_n():
    oracle = _oracle("stack_chain_synthetic.json")
    good = [
        _candidate(
            f"good_{index}",
            "good",
            relation.kind.value,
            relation.subject,
            relation.target,
            "true",
            {"true": 0.9, "false": 0.05, "unknown": 0.05},
        )
        for index, relation in enumerate(oracle.relations)
    ]
    bad = [
        _candidate(
            f"bad_{index}",
            "bad",
            relation.kind.value,
            relation.subject,
            relation.target,
            "false",
            {"true": 0.05, "false": 0.9, "unknown": 0.05},
        )
        for index, relation in enumerate(oracle.relations)
    ]
    prediction = _prediction(
        oracle.scene_id,
        {"good": good, "bad": bad},
        extra_sample_ids=("inventory_only",),
    )

    report = evaluate_closed_inventory(prediction, oracle)

    assert [sample.sample_id for sample in report.samples] == ["good", "bad"]
    assert report.samples[0].ternary.strict_accuracy == 1.0
    assert report.samples[0].direct_parent.top1_accuracy == 1.0
    assert report.samples[1].ternary.strict_accuracy == 0.0
    assert report.samples[1].direct_parent.top1_accuracy == 0.0
    assert json.loads(json.dumps(report.as_dict()))["samples"][0]["sample_id"] == "good"


def test_observer_empty_relation_output_is_scored_as_full_noncoverage(tmp_path):
    oracle = _oracle("stack_chain_synthetic.json")
    image_path = tmp_path / "scene.png"
    image_path.write_bytes(b"offline-image-fixture")

    observed = observe_image_only_candidates(
        image_path,
        tmp_path / "observer_run",
        scene_id=oracle.scene_id,
        inventory_mode="closed_inventory",
        closed_inventory=[
            {"id": "robot", "category": "robot"},
            {"id": "table1", "category": "table"},
            {"id": "block_top", "category": "block"},
            {"id": "block_bottom", "category": "block"},
        ],
        agent=_EmptyRelationAgent(),
        max_validation_attempts=1,
    )

    assert [
        sample.sample_id for sample in observed.candidate_scene.samples
    ] == ["inventory_system_0001", "relations_attempt_01"]
    assert observed.candidate_scene.relation_candidates == []

    report = evaluate_closed_inventory(observed.candidate_scene, oracle)

    assert [sample.sample_id for sample in report.samples] == [
        "relations_attempt_01"
    ]
    sample = report.samples[0]
    assert sample.num_candidates == 0
    assert sample.ternary.explicit_gold_count == 2
    assert sample.ternary.covered_count == 0
    assert sample.ternary.coverage == 0.0
    assert sample.ternary.strict_accuracy == 0.0
    assert sample.ternary.covered_accuracy is None
    assert sample.ternary.missing_prediction_triples == [
        "direct_support(block_bottom, table1)",
        "direct_support(block_top, block_bottom)",
    ]
    assert sample.direct_parent.query_count == 2
    assert sample.direct_parent.hit_count == 0
    assert sample.direct_parent.top1_accuracy == 0.0
    assert sample.direct_parent.mean_reciprocal_rank == 0.0
    assert sample.structural.duplicate_triple_count == 0
    assert sample.structural.multi_location_subject_count == 0
    assert sample.structural.cycle_component_count == 0


def test_raw_structural_violations_are_reported_without_repair():
    oracle = _oracle("stack_chain_synthetic.json")
    true_probs = {"true": 0.9, "false": 0.05, "unknown": 0.05}
    false_probs = {"true": 0.05, "false": 0.9, "unknown": 0.05}
    candidates = [
        _candidate(
            "top_on_bottom",
            "sample_a",
            "direct_support",
            "block_top",
            "block_bottom",
            "true",
            true_probs,
            rank=1,
        ),
        _candidate(
            "top_on_table_true",
            "sample_a",
            "direct_support",
            "block_top",
            "table1",
            "true",
            true_probs,
            rank=2,
        ),
        _candidate(
            "top_on_table_false",
            "sample_a",
            "direct_support",
            "block_top",
            "table1",
            "false",
            false_probs,
            rank=3,
        ),
        _candidate(
            "bottom_on_top",
            "sample_a",
            "direct_support",
            "block_bottom",
            "block_top",
            "true",
            true_probs,
            rank=1,
        ),
        _candidate(
            "self_edge",
            "sample_a",
            "direct_support",
            "block_top",
            "block_top",
            "true",
            true_probs,
            rank=4,
        ),
        _candidate(
            "wrong_role",
            "sample_a",
            "direct_support",
            "block_top",
            "robot",
            "true",
            true_probs,
            rank=5,
        ),
        _candidate(
            "unknown_subject",
            "sample_a",
            "direct_support",
            "ghost",
            "table1",
            "true",
            true_probs,
            rank=1,
        ),
    ]
    prediction = _prediction(oracle.scene_id, {"sample_a": candidates})

    structural = evaluate_closed_inventory(prediction, oracle).samples[0].structural

    assert structural.duplicate_triple_count == 1
    assert structural.duplicate_triples == [
        "direct_support(block_top, table1)"
    ]
    assert structural.triple_conflict_count == 1
    assert structural.triple_conflicts == [
        "direct_support(block_top, table1)"
    ]
    assert set(structural.multi_location_subjects) == {"block_top"}
    assert structural.multi_location_subject_count == 1
    assert structural.self_edge_count == 1
    assert structural.self_edges == ["direct_support(block_top, block_top)"]
    assert structural.cycle_components == [["block_bottom", "block_top"]]
    assert structural.cycle_component_count == 1
    assert structural.target_role_mismatch_count == 1
    assert structural.target_role_mismatches == [
        "direct_support(block_top, robot)"
    ]
    assert structural.unknown_endpoint_triples == [
        "direct_support(ghost, table1)"
    ]
    assert structural.unknown_endpoint_count == 1
    assert structural.transitive_shortcut_count == 1
    assert structural.transitive_shortcuts == [
        "direct_support(block_top, table1)"
    ]


def test_duplicate_gold_triple_is_not_silently_selected_for_scoring():
    oracle = _oracle("stack_chain_synthetic.json")
    probabilities = {"true": 0.9, "false": 0.05, "unknown": 0.05}
    candidates = [
        _candidate(
            "duplicate_1",
            "sample_a",
            "direct_support",
            "block_top",
            "block_bottom",
            "true",
            probabilities,
            rank=1,
        ),
        _candidate(
            "duplicate_2",
            "sample_a",
            "direct_support",
            "block_top",
            "block_bottom",
            "true",
            probabilities,
            rank=2,
        ),
    ]
    prediction = _prediction(oracle.scene_id, {"sample_a": candidates})

    sample = evaluate_closed_inventory(prediction, oracle).samples[0]

    assert sample.ternary.covered_count == 0
    assert sample.ternary.strict_accuracy == 0.0
    assert sample.ternary.multiclass_brier is None
    assert sample.ternary.duplicate_prediction_triples == [
        "direct_support(block_top, block_bottom)"
    ]
    assert sample.ternary.conflicted_prediction_triples == []
    assert sample.direct_parent.hit_count == 0
    assert sample.structural.duplicate_triples == [
        "direct_support(block_top, block_bottom)"
    ]


def test_recall_cutoffs_must_be_positive():
    oracle = _oracle("stack_chain_synthetic.json")
    prediction = _prediction(oracle.scene_id, {"sample_a": []})

    with pytest.raises(ValueError, match="positive integers"):
        evaluate_closed_inventory(prediction, oracle, recall_ks=(0, 1))


def test_evaluator_rejects_open_inventory_and_scene_mismatch():
    oracle = _oracle("stack_chain_synthetic.json")
    candidate = _candidate(
        "parent",
        "sample_a",
        "direct_support",
        "block_top",
        "block_bottom",
        "true",
        {"true": 0.9, "false": 0.05, "unknown": 0.05},
    )
    open_prediction = _prediction(
        oracle.scene_id,
        {"sample_a": [candidate]},
        inventory_mode="open_inventory",
    )
    wrong_scene = _prediction("other_scene", {"sample_a": [candidate]})

    with pytest.raises(ValueError, match="closed_inventory"):
        evaluate_closed_inventory(open_prediction, oracle)
    with pytest.raises(ValueError, match="different scenes"):
        evaluate_closed_inventory(wrong_scene, oracle)


def test_explicit_scored_relation_whitelist_limits_primary_and_all_edge_gold():
    oracle = _oracle("stack_chain_synthetic.json")
    candidates = [
        _candidate(
            "top_parent",
            "sample_a",
            "direct_support",
            "block_top",
            "block_bottom",
            "true",
            {"true": 0.9, "false": 0.05, "unknown": 0.05},
        )
    ]
    prediction = _prediction(oracle.scene_id, {"sample_a": candidates})
    whitelist = [
        (RelationKind.DIRECT_SUPPORT, "block_top", "block_bottom")
    ]

    sample = evaluate_closed_inventory(
        prediction,
        oracle,
        scored_relations=whitelist,
    ).samples[0]

    assert sample.ternary.explicit_gold_count == 1
    assert sample.all_edge_ternary.explicit_gold_count == 1
    assert sample.direct_parent.query_count == 1
    assert sample.all_edge_direct_parent.query_count == 1

    with pytest.raises(ValueError, match="absent from Oracle"):
        evaluate_closed_inventory(
            prediction,
            oracle,
            scored_relations=[
                (RelationKind.DIRECT_SUPPORT, "block_top", "ghost_surface")
            ],
        )
