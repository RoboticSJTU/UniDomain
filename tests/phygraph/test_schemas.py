import copy
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from unidomain.phygraph.schemas import (
    GenericSupportRule,
    OracleScene,
    RelationRule,
    StackContextGuard,
)

ROOT = Path(__file__).resolve().parents[2]
ORACLE_DIR = ROOT / "data" / "phygraph" / "oracle"


def _fixture(name: str):
    return json.loads((ORACLE_DIR / name).read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    "fixture_name",
    [
        "combination_16.json",
        "desktop_16.json",
        "desktop_16_image_only.json",
        "held_synthetic.json",
        "kitchen_12.json",
        "stack_chain_synthetic.json",
        "unknown_location_synthetic.json",
    ],
)
def test_oracle_fixtures_satisfy_schema(fixture_name):
    scene = OracleScene.model_validate(_fixture(fixture_name))
    assert scene.entities
    assert scene.goal.startswith("(")


def test_rejects_multiple_true_locations():
    data = _fixture("stack_chain_synthetic.json")
    data["relations"].append(
        {
            "kind": "direct_support",
            "subject": "block_top",
            "target": "table1",
            "truth": "true",
            "provenance": "test",
        }
    )
    with pytest.raises(ValidationError, match="multiple true physical locations"):
        OracleScene.model_validate(data)


def test_rejects_support_cycles():
    data = _fixture("stack_chain_synthetic.json")
    data["relations"] = [
        relation
        for relation in data["relations"]
        if relation["subject"] != "block_bottom"
    ]
    data["relations"].append(
        {
            "kind": "direct_support",
            "subject": "block_bottom",
            "target": "block_top",
            "truth": "true",
            "provenance": "test",
        }
    )
    with pytest.raises(ValidationError, match="Cyclic physical parent graph"):
        OracleScene.model_validate(data)


def test_rejects_non_surface_support_target():
    data = _fixture("stack_chain_synthetic.json")
    mutated = copy.deepcopy(data)
    for entity in mutated["entities"]:
        if entity["id"] == "block_bottom":
            entity["roles"] = ["movable"]
    with pytest.raises(ValidationError, match="is not a surface"):
        OracleScene.model_validate(mutated)


def test_rejects_unlocated_movable_entity():
    data = _fixture("stack_chain_synthetic.json")
    data["relations"] = [
        relation for relation in data["relations"] if relation["subject"] != "block_top"
    ]
    with pytest.raises(ValidationError, match="needs one true location"):
        OracleScene.model_validate(data)


def test_unknown_candidates_are_not_collapsed_during_validation():
    scene = OracleScene.model_validate(_fixture("unknown_location_synthetic.json"))
    unknown = [relation for relation in scene.relations if relation.truth.value == "unknown"]
    assert len(unknown) == 2


def test_image_only_occlusion_is_separate_from_instruction_fusion():
    image_only = OracleScene.model_validate(_fixture("desktop_16_image_only.json"))
    fused = OracleScene.model_validate(_fixture("desktop_16.json"))

    image_tissue = [
        relation
        for relation in image_only.relations
        if relation.subject == "tissue1"
    ]
    fused_tissue = [
        relation for relation in fused.relations if relation.subject == "tissue1"
    ]
    assert all(relation.truth.value == "unknown" for relation in image_tissue)
    assert len(fused_tissue) == 1
    assert fused_tissue[0].truth.value == "true"
    assert fused_tissue[0].provenance == "instruction_explicit"


def test_rejects_case_colliding_pddl_identifier():
    data = _fixture("stack_chain_synthetic.json")
    data["entities"][2]["id"] = "Block_top"
    with pytest.raises(ValidationError, match="Invalid PDDL-compatible entity id"):
        OracleScene.model_validate(data)


def test_rejects_duplicate_entity_id():
    data = _fixture("stack_chain_synthetic.json")
    data["entities"].append(copy.deepcopy(data["entities"][0]))
    with pytest.raises(ValidationError, match="Entity ids must be unique"):
        OracleScene.model_validate(data)


def test_rejects_inside_non_container():
    data = _fixture("combination_16.json")
    for relation in data["relations"]:
        if relation["subject"] == "egg1" and relation["truth"] == "true":
            relation["target"] = "table1"
    with pytest.raises(ValidationError, match="is not a container"):
        OracleScene.model_validate(data)


def test_rejects_held_non_robot():
    data = _fixture("held_synthetic.json")
    data["relations"][0]["target"] = "table1"
    with pytest.raises(ValidationError, match="is not a robot"):
        OracleScene.model_validate(data)


def test_rejects_two_objects_held_by_one_robot():
    data = _fixture("held_synthetic.json")
    data["entities"].append(
        {
            "id": "block_blue",
            "categories": ["block"],
            "roles": ["movable"],
            "roles_complete": True,
            "incoming_support_complete": True,
        }
    )
    data["relations"].append(
        {
            "kind": "held",
            "subject": "block_blue",
            "target": "robot1",
            "truth": "true",
            "provenance": "test",
        }
    )
    with pytest.raises(ValidationError, match="holds both"):
        OracleScene.model_validate(data)


def test_rejects_true_location_with_unknown_candidate():
    data = _fixture("unknown_location_synthetic.json")
    data["relations"][1]["truth"] = "true"
    with pytest.raises(ValidationError, match="true location and an unknown"):
        OracleScene.model_validate(data)


def test_rejects_conflicting_truth_for_same_relation():
    data = _fixture("stack_chain_synthetic.json")
    conflicting = copy.deepcopy(data["relations"][0])
    conflicting["truth"] = "false"
    data["relations"].append(conflicting)
    with pytest.raises(ValidationError, match="multiple truth values"):
        OracleScene.model_validate(data)


def test_rejects_misspelled_extra_field():
    data = _fixture("stack_chain_synthetic.json")
    data["entities"][0]["obseved"] = True
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        OracleScene.model_validate(data)


def test_relation_truth_is_required_in_gold_annotations():
    data = _fixture("stack_chain_synthetic.json")
    del data["relations"][0]["truth"]
    with pytest.raises(ValidationError, match="Field required"):
        OracleScene.model_validate(data)


def test_movable_location_cannot_bypass_planning_relevance_check():
    data = _fixture("stack_chain_synthetic.json")
    data["relations"][0]["planning_relevant"] = False
    with pytest.raises(ValidationError, match="cannot hide a true/unknown location"):
        OracleScene.model_validate(data)


@pytest.mark.parametrize(
    "field_name", ["roles_complete", "incoming_support_complete"]
)
def test_entity_completeness_is_required_in_gold_annotations(field_name):
    data = _fixture("stack_chain_synthetic.json")
    del data["entities"][0][field_name]
    with pytest.raises(ValidationError, match="Field required"):
        OracleScene.model_validate(data)


@pytest.mark.parametrize(
    "field_name,value",
    [
        ("bridge_predicate", "BadPredicate"),
        ("unary_base_location_predicates", ["BadPredicate"]),
        ("unary_base_location_predicates", ["on_floor", "on_floor"]),
    ],
)
def test_stack_context_rejects_invalid_bridge_and_unary_predicates(
    field_name,
    value,
):
    with pytest.raises(ValidationError):
        StackContextGuard.model_validate({field_name: value})


def test_stack_context_accepts_unary_only_base_location():
    guard = StackContextGuard(
        unary_base_location_predicates=["on_floor"],
    )
    assert guard.unary_base_location_predicates == ["on_floor"]


def test_relation_rule_rejects_duplicate_or_missing_subject_arguments():
    with pytest.raises(ValidationError, match="subject exactly once"):
        RelationRule(
            target_category="table",
            predicate="on_table",
            arguments=["subject", "subject"],
        )
    with pytest.raises(ValidationError, match="subject exactly once"):
        RelationRule(
            target_category="floor",
            predicate="on_floor",
            arguments=["target"],
        )


def test_generic_support_rule_requires_stack_argument_order():
    with pytest.raises(ValidationError, match="subject, target"):
        GenericSupportRule(arguments=["target", "subject"])
