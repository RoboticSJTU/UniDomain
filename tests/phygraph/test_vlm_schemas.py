import copy

import pytest
from pydantic import ValidationError

from unidomain.phygraph.vlm_schemas import (
    RawVLMCandidateScene,
    VLMInventoryOutput,
    VLMRelationOutput,
)

HASH_A = "a" * 64
HASH_B = "b" * 64


def _probabilities(judgment="true"):
    distributions = {
        "true": {"true": 0.7, "false": 0.2, "unknown": 0.1},
        "false": {"true": 0.2, "false": 0.7, "unknown": 0.1},
        "unknown": {"true": 0.1, "false": 0.2, "unknown": 0.7},
    }
    return distributions[judgment]


def _relation_output_candidate(judgment="true"):
    return {
        "kind": "direct_support",
        "subject": "plate_red",
        "target": "rack1",
        "query_group": "location:plate_red",
        "rank": 1,
        "judgment": judgment,
        "confidence": 0.7,
        "probabilities": _probabilities(judgment),
        "evidence": "the lower plate boundary meets the rack shelf",
        "uncertainty_reason": (
            "the contact boundary is occluded" if judgment == "unknown" else None
        ),
    }


def _audited_relation(
    candidate_id,
    subject,
    target,
    rank,
    *,
    kind="direct_support",
    judgment="true",
    query_group=None,
):
    return {
        "candidate_id": candidate_id,
        "sample_id": "sample_0",
        "kind": kind,
        "subject": subject,
        "target": target,
        "query_group": query_group or f"location:{subject}",
        "rank": rank,
        "judgment": judgment,
        "confidence": 0.7,
        "probabilities": _probabilities(judgment),
        "evidence_ids": [] if judgment == "unknown" else ["ev_0"],
        "uncertainty_reason": "occluded contact" if judgment == "unknown" else None,
    }


def _raw_scene():
    return {
        "schema_version": "0.2",
        "stage": "raw_vlm_candidates",
        "scene_id": "raw_conflicts",
        "source_task": "Synthetic-Raw",
        "input": {
            "image": "scene.jpg",
            "image_sha256": HASH_A,
            "observation_scope": "image_only",
            "inventory_mode": "closed_inventory",
            "instruction_supplied": False,
            "goal_supplied": False,
            "prompt_version": "phygraph-vlm-v1",
            "ontology_version": "phygraph-0.1",
        },
        "samples": [
            {
                "sample_id": "sample_0",
                "stage": "relations",
                "model": "fake-vlm",
                "sample_index": 0,
                "temperature": 0.0,
                "seed": 7,
                "prompt_sha256": HASH_A,
                "raw_response_sha256": HASH_B,
                "status": "valid",
            }
        ],
        "evidence": [
            {
                "evidence_id": "ev_0",
                "sample_id": "sample_0",
                "evidence_type": "region",
                "observation": "a visible contact boundary",
                "bbox_normalized": [0.1, 0.2, 0.8, 0.9],
            }
        ],
        "entities": [
            {
                "id": "plate_red",
                "origin": "supplied_inventory",
                "category_judgments": [
                    {
                        "candidate_id": "cat_plate",
                        "sample_id": "sample_0",
                        "label": "plate",
                        "judgment": "true",
                        "confidence": 0.7,
                        "probabilities": _probabilities(),
                        "evidence_ids": ["ev_0"],
                    }
                ],
                "role_judgments": [],
            },
            {
                "id": "rack1",
                "origin": "supplied_inventory",
                "category_judgments": [],
                "role_judgments": [],
            },
            {
                "id": "table1",
                "origin": "supplied_inventory",
                "category_judgments": [],
                "role_judgments": [],
            },
            {
                "id": "robot1",
                "origin": "supplied_inventory",
                "category_judgments": [],
                "role_judgments": [
                    {
                        "candidate_id": "role_robot",
                        "sample_id": "sample_0",
                        "role": "robot",
                        "judgment": "true",
                        "confidence": 0.7,
                        "probabilities": _probabilities(),
                        "evidence_ids": ["ev_0"],
                    }
                ],
            },
        ],
        "relation_candidates": [
            _audited_relation("rel_rack", "plate_red", "rack1", 1),
            _audited_relation("rel_table", "plate_red", "table1", 2),
        ],
        "property_candidates": [],
    }


def test_inventory_wrapper_is_strict_and_accepts_minimal_visual_inventory():
    output = VLMInventoryOutput.model_validate(
        {
            "entities": [
                {
                    "id": "plate_red",
                    "category": "plate",
                    "confidence": 0.85,
                    "evidence": "a visible red circular object",
                }
            ]
        }
    )
    assert output.entities[0].category == "plate"

    bad = output.model_dump(mode="json")
    bad["entities"][0]["unexpected"] = True
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        VLMInventoryOutput.model_validate(bad)


def test_relation_wrapper_accepts_competing_location_candidates():
    rack = _relation_output_candidate()
    table = copy.deepcopy(rack)
    table["target"] = "table1"
    table["rank"] = 2

    output = VLMRelationOutput.model_validate(
        {"relation_candidates": [rack, table], "property_candidates": []}
    )
    assert [candidate.target for candidate in output.relation_candidates] == [
        "rack1",
        "table1",
    ]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -0.1, 1.1])
def test_confidence_rejects_nonfinite_and_out_of_range_values(value):
    data = _relation_output_candidate()
    data["confidence"] = value
    with pytest.raises(ValidationError):
        VLMRelationOutput.model_validate(
            {"relation_candidates": [data], "property_candidates": []}
        )


def test_probability_distribution_and_selected_confidence_are_audited():
    data = _relation_output_candidate()
    data["probabilities"] = {"true": 0.7, "false": 0.7, "unknown": 0.1}
    with pytest.raises(ValidationError, match="sum to 1"):
        VLMRelationOutput.model_validate(
            {"relation_candidates": [data], "property_candidates": []}
        )

    data = _relation_output_candidate()
    data["confidence"] = 0.6
    with pytest.raises(ValidationError, match="selected judgment"):
        VLMRelationOutput.model_validate(
            {"relation_candidates": [data], "property_candidates": []}
        )


def test_unknown_requires_an_explicit_uncertainty_reason():
    data = _relation_output_candidate("unknown")
    data["uncertainty_reason"] = None
    with pytest.raises(ValidationError, match="requires uncertainty_reason"):
        VLMRelationOutput.model_validate(
            {"relation_candidates": [data], "property_candidates": []}
        )

    data["uncertainty_reason"] = "the contact boundary is occluded"
    assert (
        VLMRelationOutput.model_validate(
            {"relation_candidates": [data], "property_candidates": []}
        ).relation_candidates[0].judgment.value
        == "unknown"
    )


def test_raw_scene_intentionally_accepts_physical_inconsistencies():
    data = _raw_scene()
    data["relation_candidates"].extend(
        [
            # Same triple with a contradictory judgment is retained.
            _audited_relation(
                "rel_rack_false", "plate_red", "rack1", 3, judgment="false"
            ),
            # Self edge and a two-node cycle are retained.
            _audited_relation("rel_self", "rack1", "rack1", 1),
            _audited_relation("rel_cycle_a", "rack1", "table1", 2),
            _audited_relation("rel_cycle_b", "table1", "rack1", 1),
            # A direct-support target predicted as a robot is not schema-rejected.
            _audited_relation("rel_bad_type", "plate_red", "robot1", 4),
            # Multiple held subjects for one robot remain visible to evaluation.
            _audited_relation(
                "rel_held_plate",
                "plate_red",
                "robot1",
                5,
                kind="held",
            ),
            _audited_relation(
                "rel_held_rack", "rack1", "robot1", 3, kind="held"
            ),
        ]
    )

    scene = RawVLMCandidateScene.model_validate(data)
    assert len(scene.relation_candidates) == 9
    assert scene.relation_candidates[3].subject == scene.relation_candidates[3].target


def test_raw_scene_accepts_unknown_without_visual_evidence_but_with_reason():
    data = _raw_scene()
    data["relation_candidates"].append(
        _audited_relation(
            "rel_unknown",
            "plate_red",
            "robot1",
            3,
            kind="held",
            judgment="unknown",
        )
    )
    scene = RawVLMCandidateScene.model_validate(data)
    assert scene.relation_candidates[-1].evidence_ids == []


def test_image_only_scene_rejects_instruction_evidence():
    data = _raw_scene()
    data["evidence"][0]["evidence_type"] = "instruction_span"
    data["evidence"][0]["bbox_normalized"] = None
    with pytest.raises(ValidationError, match="cannot contain instruction evidence"):
        RawVLMCandidateScene.model_validate(data)


def test_raw_scene_rejects_dangling_entity_evidence_and_sample_references():
    data = _raw_scene()
    data["relation_candidates"][0]["target"] = "hallucinated_without_declaration"
    with pytest.raises(ValidationError, match="unknown entities"):
        RawVLMCandidateScene.model_validate(data)

    data = _raw_scene()
    data["relation_candidates"][0]["evidence_ids"] = ["missing_evidence"]
    with pytest.raises(ValidationError, match="unknown evidence"):
        RawVLMCandidateScene.model_validate(data)

    data = _raw_scene()
    data["relation_candidates"][0]["sample_id"] = "missing_sample"
    with pytest.raises(ValidationError, match="unknown sample"):
        RawVLMCandidateScene.model_validate(data)


def test_candidate_ids_are_globally_unique_but_semantic_duplicates_are_allowed():
    data = _raw_scene()
    duplicate = copy.deepcopy(data["relation_candidates"][0])
    duplicate["candidate_id"] = "cat_plate"
    duplicate["rank"] = 3
    data["relation_candidates"].append(duplicate)
    with pytest.raises(ValidationError, match="globally unique"):
        RawVLMCandidateScene.model_validate(data)

    data = _raw_scene()
    duplicate = copy.deepcopy(data["relation_candidates"][0])
    duplicate["candidate_id"] = "rel_duplicate_semantics"
    duplicate["rank"] = 3
    data["relation_candidates"].append(duplicate)
    assert len(RawVLMCandidateScene.model_validate(data).relation_candidates) == 3


def test_rank_is_unique_per_sample_query_group_without_forcing_contiguity():
    data = _raw_scene()
    data["relation_candidates"][1]["rank"] = 1
    with pytest.raises(ValidationError, match="ranks must be unique"):
        RawVLMCandidateScene.model_validate(data)

    data = _raw_scene()
    data["relation_candidates"][1]["rank"] = 8
    scene = RawVLMCandidateScene.model_validate(data)
    assert scene.relation_candidates[1].rank == 8


@pytest.mark.parametrize(
    "bbox",
    [
        [0.1, 0.2, 0.8],
        [-0.1, 0.2, 0.8, 0.9],
        [0.8, 0.2, 0.1, 0.9],
        [0.1, float("nan"), 0.8, 0.9],
    ],
)
def test_region_evidence_bbox_is_structurally_validated(bbox):
    data = _raw_scene()
    data["evidence"][0]["bbox_normalized"] = bbox
    with pytest.raises(ValidationError, match="bbox_normalized"):
        RawVLMCandidateScene.model_validate(data)


def test_raw_scene_rejects_extra_fields_without_applying_physical_repairs():
    data = _raw_scene()
    data["relation_candidates"][0]["planning_relevant"] = False
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        RawVLMCandidateScene.model_validate(data)
