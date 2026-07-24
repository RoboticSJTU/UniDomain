import json
from pathlib import Path

import pytest

from unidomain.phygraph import (
    build_observation_domain,
    compile_oracle_scene,
    load_observation_spec,
    load_oracle_scene,
)
from unidomain.phygraph.compiler import CompilationError, load_domain_signatures
from unidomain.phygraph.schemas import OracleScene, PropertyObservation, TruthValue

ROOT = Path(__file__).resolve().parents[2]
ORACLE_DIR = ROOT / "data" / "phygraph" / "oracle"
DOMAIN = ROOT / "data" / "meta_domain" / "meta_domain.json"


@pytest.fixture
def observation_domain(tmp_path):
    path = tmp_path / "observation_domain.json"
    return build_observation_domain(DOMAIN, load_observation_spec(), path)


def _compile(name: str, domain):
    return compile_oracle_scene(load_oracle_scene(ORACLE_DIR / name), domain)


def test_combination16_uses_immediate_support_not_transitive_ancestor(observation_domain):
    compiled = _compile("combination_16.json", observation_domain)
    init = set(compiled.init)

    assert "(on_rack plate_red rack_right)" in init
    assert "(on_rack plate_yellow rack_right)" in init
    assert "(on_table rack_right table1)" not in init
    assert "(on_table plate_red table1)" not in init
    assert "(on_table plate_yellow table1)" not in init
    assert compiled.derived.support_ancestors["plate_red"] == ["rack_right", "table1"]
    assert "(on_table plate_red table1)" in compiled.known_false


def test_clear_remains_top_free_while_stack_context_is_separate(observation_domain):
    compiled = _compile("combination_16.json", observation_domain)
    init = set(compiled.init)

    assert "book_bread" in compiled.derived.top_free
    assert "plate_red" in compiled.derived.top_free
    assert "(clear book_bread)" in init
    assert "(clear plate_red)" in init
    assert "(clear book_yellow)" in init
    assert "(clear bowl_blue)" in init
    assert "book_bread" not in compiled.derived.stack_accessible
    assert "book_yellow" in compiled.derived.stack_accessible
    assert "(valid_stack_context book_bread)" not in init
    assert "(valid_stack_context book_yellow)" in init


def test_table_stack_chain_derives_only_top_block_clear(observation_domain):
    compiled = _compile("stack_chain_synthetic.json", observation_domain)
    init = set(compiled.init)

    assert "(on block_top block_bottom)" in init
    assert "(on_table block_bottom table1)" in init
    assert "(clear block_top)" in init
    assert "(clear block_bottom)" not in init
    assert "(clear block_bottom)" in compiled.known_false
    assert "(intrinsic_stack_target block_top)" in init
    assert "(intrinsic_stack_target block_bottom)" in init
    assert "(valid_stack_context block_top)" in init
    assert "(valid_stack_context block_bottom)" in init


def test_containment_and_closed_drawer_properties_are_compiled_separately(
    observation_domain,
):
    compiled = _compile("desktop_16.json", observation_domain)
    init = set(compiled.init)

    assert "(in_drawer tissue1 drawer_yellow)" in init
    assert "(not (is_open drawer_yellow))" in init
    assert "(not (is_open drawer_pink))" in init
    assert "(clear book_white)" in init
    assert "(clear book_pink)" in init
    assert "(intrinsic_stack_target book_white)" in init
    assert "(intrinsic_stack_target book_pink)" in init
    assert "(intrinsic_stack_target tissue1)" not in init
    assert "direct_support(drawer_yellow, drawer_pink)" in compiled.unmapped_true_relations


def test_held_relation_suppresses_hand_free(observation_domain):
    compiled = _compile("held_synthetic.json", observation_domain)
    init = set(compiled.init)

    assert "(holding robot1 block_red)" in init
    assert "(hand_free robot1)" not in init
    assert "(hand_free robot1)" in compiled.known_false
    assert "(clear block_red)" not in init
    assert "(clear block_red)" in compiled.known_false


def test_unknown_location_remains_in_sidecar_and_out_of_init(observation_domain):
    compiled = _compile("unknown_location_synthetic.json", observation_domain)
    init = set(compiled.init)

    assert "(on_rack plate_red rack1)" not in init
    assert "(on_table plate_red table1)" not in init
    assert "(on_rack plate_red rack1)" in compiled.unknown
    assert "(on_table plate_red table1)" in compiled.unknown
    assert "(clear plate_red)" in compiled.unknown
    assert "(hand_free robot1)" in compiled.unknown


def test_image_only_hidden_tissue_does_not_copy_instruction_into_init(
    observation_domain,
):
    compiled = _compile("desktop_16_image_only.json", observation_domain)
    assert "(in_drawer tissue1 drawer_yellow)" not in compiled.init
    assert "(in_drawer tissue1 drawer_yellow)" in compiled.unknown
    assert "(holding robot1 tissue1)" in compiled.unknown
    assert "(hand_free robot1)" in compiled.unknown
    assert "(intrinsic_stack_target tissue1)" in compiled.unknown


def test_compiler_owned_spatial_predicate_cannot_be_injected_as_property(
    observation_domain,
):
    scene = load_oracle_scene(ORACLE_DIR / "stack_chain_synthetic.json")
    scene.properties.append(
        PropertyObservation(
            predicate="on_table",
            arguments=["block_top", "table1"],
            truth=TruthValue.TRUE,
            provenance="test_injection",
        )
    )
    with pytest.raises(CompilationError, match="owned by the physical observation compiler"):
        compile_oracle_scene(scene, observation_domain)


def test_property_arity_is_checked_before_planning(observation_domain):
    scene = load_oracle_scene(ORACLE_DIR / "stack_chain_synthetic.json")
    scene.properties.append(
        PropertyObservation(
            predicate="is_open",
            arguments=["block_top", "block_bottom"],
            truth=TruthValue.TRUE,
            provenance="test_bad_arity",
        )
    )
    with pytest.raises(CompilationError, match="expects 1 arguments, got 2"):
        compile_oracle_scene(scene, observation_domain)


def test_non_stackable_bridge_does_not_generate_generic_on(observation_domain):
    data = json.loads(
        (ORACLE_DIR / "stack_chain_synthetic.json").read_text(encoding="utf-8")
    )
    for entity in data["entities"]:
        if entity["id"] == "block_bottom":
            entity["roles"] = ["movable", "surface"]
    scene = OracleScene.model_validate(data)
    compiled = compile_oracle_scene(scene, observation_domain)

    assert "(on block_top block_bottom)" not in compiled.init
    assert "direct_support(block_top, block_bottom)" in compiled.unmapped_planning_relevant


def test_incomplete_top_surface_makes_clear_unknown(observation_domain):
    data = json.loads(
        (ORACLE_DIR / "stack_chain_synthetic.json").read_text(encoding="utf-8")
    )
    for entity in data["entities"]:
        if entity["id"] == "block_top":
            entity["incoming_support_complete"] = False
    compiled = compile_oracle_scene(OracleScene.model_validate(data), observation_domain)
    assert "(clear block_top)" in compiled.unknown
    assert compiled.derived.top_free_truth["block_top"] == TruthValue.UNKNOWN


def test_typed_predicate_signature_counts_variables_not_type_tokens(tmp_path):
    domain = {
        "predicates": {"(at ?x - object ?l - location)": "typed predicate"},
        "operators": {},
    }
    path = tmp_path / "typed_domain.json"
    path.write_text(json.dumps(domain), encoding="utf-8")
    assert load_domain_signatures(path) == {"at": 2}


def test_unmapped_unknown_relation_is_preserved_as_unsafe(observation_domain):
    data = json.loads(
        (ORACLE_DIR / "unknown_location_synthetic.json").read_text(encoding="utf-8")
    )
    for entity in data["entities"]:
        if entity["id"] == "rack1":
            entity["categories"] = ["unknown_surface"]
    compiled = compile_oracle_scene(OracleScene.model_validate(data), observation_domain)
    relation = "direct_support(plate_red, rack1)"
    assert relation in compiled.unmapped_unknown_relations
    assert relation in compiled.unmapped_planning_relevant


def test_stable_root_role_generalizes_beyond_table_category(observation_domain):
    data = json.loads(
        (ORACLE_DIR / "stack_chain_synthetic.json").read_text(encoding="utf-8")
    )
    for entity in data["entities"]:
        if entity["id"] == "table1":
            entity["categories"] = ["counter"]
    compiled = compile_oracle_scene(OracleScene.model_validate(data), observation_domain)
    assert "block_bottom" in compiled.derived.stack_accessible
    assert "block_top" in compiled.derived.stack_accessible
    assert "(on_counter block_bottom table1)" in compiled.init
    assert "(on block_top block_bottom)" in compiled.init
    assert "(stable_support_root table1)" in compiled.init


def test_lid_on_pot_uses_explicit_support_rule_not_stack_affordance(
    observation_domain,
):
    data = json.loads(
        (ORACLE_DIR / "stack_chain_synthetic.json").read_text(encoding="utf-8")
    )
    for entity in data["entities"]:
        if entity["id"] == "table1":
            entity["categories"] = ["pot"]
            entity["roles"] = ["fixture", "surface", "container"]
        elif entity["id"] == "block_bottom":
            entity["categories"] = ["lid"]
            entity["roles"] = ["movable", "surface"]

    compiled = compile_oracle_scene(OracleScene.model_validate(data), observation_domain)

    assert "(on block_bottom table1)" in compiled.init
    assert "(intrinsic_stack_target block_bottom)" not in compiled.init
    assert "block_bottom" not in compiled.derived.stack_accessible
    assert "(valid_stack_context block_bottom)" not in compiled.init


def test_intrinsic_stack_target_on_rooted_unary_base_is_compiled(
    observation_domain,
):
    data = json.loads(
        (ORACLE_DIR / "stack_chain_synthetic.json").read_text(encoding="utf-8")
    )
    for entity in data["entities"]:
        if entity["id"] == "table1":
            entity["categories"] = ["floor"]

    compiled = compile_oracle_scene(OracleScene.model_validate(data), observation_domain)

    assert "(on_floor block_bottom)" in compiled.init
    assert "block_bottom" in compiled.derived.stack_accessible
    assert "(valid_stack_context block_bottom)" in compiled.init


def test_intrinsic_stack_target_on_unrooted_unary_base_is_rejected(
    observation_domain,
):
    data = json.loads(
        (ORACLE_DIR / "stack_chain_synthetic.json").read_text(encoding="utf-8")
    )
    for entity in data["entities"]:
        if entity["id"] == "table1":
            entity["categories"] = ["floor"]
            entity["roles"] = ["fixture", "surface"]

    with pytest.raises(CompilationError, match="lacks root role"):
        compile_oracle_scene(OracleScene.model_validate(data), observation_domain)


def test_target_specific_false_does_not_negate_true_unary_projection(
    observation_domain,
):
    data = json.loads(
        (ORACLE_DIR / "stack_chain_synthetic.json").read_text(encoding="utf-8")
    )
    for entity in data["entities"]:
        if entity["id"] == "table1":
            entity["categories"] = ["floor"]
    data["entities"].append(
        {
            "id": "floor2",
            "categories": ["floor"],
            "roles": ["fixture", "surface", "stable_support_root"],
            "roles_complete": True,
            "incoming_support_complete": True,
        }
    )
    data["relations"].append(
        {
            "kind": "direct_support",
            "subject": "block_bottom",
            "target": "floor2",
            "truth": "false",
            "provenance": "synthetic",
        }
    )

    compiled = compile_oracle_scene(OracleScene.model_validate(data), observation_domain)

    assert "(on_floor block_bottom)" in compiled.init
    assert "(on_floor block_bottom)" not in compiled.known_false


def test_stack_context_lints_unary_base_predicate_arity(observation_domain):
    spec = load_observation_spec().model_copy(deep=True)
    spec.stack_context_guards[0].unary_base_location_predicates = ["on_table"]

    with pytest.raises(CompilationError, match="maps 1 arguments to 'on_table'/2"):
        compile_oracle_scene(
            load_oracle_scene(ORACLE_DIR / "stack_chain_synthetic.json"),
            observation_domain,
            spec,
        )


def test_stack_context_bridge_predicate_must_match_static_affordance(
    observation_domain,
):
    spec = load_observation_spec().model_copy(deep=True)
    spec.stack_context_guards[0].bridge_predicate = "stable_support_root"

    with pytest.raises(CompilationError, match="requires static affordance"):
        compile_oracle_scene(
            load_oracle_scene(ORACLE_DIR / "stack_chain_synthetic.json"),
            observation_domain,
            spec,
        )


def test_stack_context_bridge_affordance_must_guard_target(observation_domain):
    spec = load_observation_spec().model_copy(deep=True)
    spec.static_affordances[0].action_guards = []

    with pytest.raises(CompilationError, match="to guard 'stack' parameter"):
        compile_oracle_scene(
            load_oracle_scene(ORACLE_DIR / "stack_chain_synthetic.json"),
            observation_domain,
            spec,
        )


def test_static_affordance_predicates_must_be_unique(observation_domain):
    spec = load_observation_spec().model_copy(deep=True)
    spec.static_affordances.append(spec.static_affordances[0].model_copy(deep=True))

    with pytest.raises(CompilationError, match="must be unique"):
        compile_oracle_scene(
            load_oracle_scene(ORACLE_DIR / "stack_chain_synthetic.json"),
            observation_domain,
            spec,
        )


def test_exclusive_support_rejects_multiple_true_occupants(observation_domain):
    data = json.loads(
        (ORACLE_DIR / "stack_chain_synthetic.json").read_text(encoding="utf-8")
    )
    data["entities"].append(
        {
            "id": "block_other",
            "categories": ["block"],
            "roles": ["movable"],
            "roles_complete": True,
            "incoming_support_complete": True,
        }
    )
    data["relations"].append(
        {
            "kind": "direct_support",
            "subject": "block_other",
            "target": "block_bottom",
            "truth": "true",
            "provenance": "synthetic",
        }
    )

    with pytest.raises(CompilationError, match="Exclusive support.*both"):
        compile_oracle_scene(OracleScene.model_validate(data), observation_domain)


def test_multicategory_target_cannot_select_rule_by_file_order(observation_domain):
    data = json.loads(
        (ORACLE_DIR / "stack_chain_synthetic.json").read_text(encoding="utf-8")
    )
    for entity in data["entities"]:
        if entity["id"] == "table1":
            entity["categories"].append("counter")

    with pytest.raises(CompilationError, match="ambiguous observation rules"):
        compile_oracle_scene(OracleScene.model_validate(data), observation_domain)


def test_entity_category_cannot_inject_dynamic_unary_predicate(observation_domain):
    data = json.loads(
        (ORACLE_DIR / "stack_chain_synthetic.json").read_text(encoding="utf-8")
    )
    data["entities"][2]["categories"].append("is_open")

    compiled = compile_oracle_scene(OracleScene.model_validate(data), observation_domain)

    assert "(is_open block_top)" not in compiled.init
