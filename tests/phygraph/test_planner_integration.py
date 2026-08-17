import json
import os
from pathlib import Path

import pytest
from dotenv import load_dotenv

from unidomain.pddl.planner import parse_plans
from unidomain.phygraph import oracle_phygraph_pipeline

ROOT = Path(__file__).resolve().parents[2]
ORACLE_DIR = ROOT / "data" / "phygraph" / "oracle"
DOMAIN = ROOT / "data" / "meta_domain" / "meta_domain.json"


def _require_planner():
    load_dotenv(ROOT / ".env")
    planner = os.environ.get("FAST_DOWNWARD_PATH")
    if not planner or not Path(planner).is_file():
        if os.environ.get("REQUIRE_PLANNER") == "1":
            pytest.fail("FAST_DOWNWARD_PATH is required but unavailable")
        pytest.skip("FAST_DOWNWARD_PATH is not configured")


def _one_step_stack_scene(tmp_path, root_category, stable):
    data = json.loads(
        (ORACLE_DIR / "stack_chain_synthetic.json").read_text(encoding="utf-8")
    )
    root = next(entity for entity in data["entities"] if entity["id"] == "table1")
    root["categories"] = [root_category]
    root["roles"] = ["fixture", "surface"]
    if stable:
        root["roles"].append("stable_support_root")

    data["scene_id"] = f"{root_category}_{stable}_stack_guard"
    data["relations"] = [
        {
            "kind": "direct_support",
            "subject": "block_bottom",
            "target": "table1",
            "truth": "true",
            "provenance": "synthetic",
        },
        {
            "kind": "held",
            "subject": "block_top",
            "target": "robot",
            "truth": "true",
            "provenance": "synthetic",
        },
    ]
    data["goal"] = "(and (on block_top block_bottom))"

    path = tmp_path / "scene.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _entity(entity_id, categories, roles):
    return {
        "id": entity_id,
        "categories": categories,
        "roles": roles,
        "roles_complete": True,
        "incoming_support_complete": True,
    }


@pytest.mark.planner
@pytest.mark.parametrize(
    "fixture_name",
    ["combination_16.json", "desktop_16.json", "kitchen_12.json"],
)
def test_real_failure_oracle_scenes_are_solvable(fixture_name, tmp_path):
    _require_planner()
    result = oracle_phygraph_pipeline(
        ORACLE_DIR / fixture_name,
        DOMAIN,
        tmp_path / fixture_name.removesuffix(".json"),
        run_planner=True,
    )
    assert result.plan_path is not None
    steps = parse_plans(result.plan_path)
    assert steps
    expected_cost = {
        "combination_16.json": 6,
        "desktop_16.json": 7,
        "kitchen_12.json": 8,
    }
    assert len(steps) == expected_cost[fixture_name]


@pytest.mark.planner
def test_combination16_repositions_rack_plate_before_using_it(tmp_path):
    _require_planner()
    result = oracle_phygraph_pipeline(
        ORACLE_DIR / "combination_16.json",
        DOMAIN,
        tmp_path,
        run_planner=True,
    )
    steps = parse_plans(result.plan_path)

    pick_index = next(
        index
        for index, step in enumerate(steps)
        if step.startswith("pick_from_rack ") and " plate_red " in f" {step} "
    )
    place_index = next(
        index
        for index, step in enumerate(steps)
        if step.startswith("place_on_table ") and " plate_red " in f" {step} "
    )
    use_index = next(
        index
        for index, step in enumerate(steps)
        if step.startswith("put_on_plate ") and " plate_red " in f" {step} "
    )
    assert pick_index < place_index < use_index


@pytest.mark.planner
def test_desktop16_repositions_rack_book_before_stack(tmp_path):
    _require_planner()
    result = oracle_phygraph_pipeline(
        ORACLE_DIR / "desktop_16.json",
        DOMAIN,
        tmp_path,
        run_planner=True,
    )
    steps = parse_plans(result.plan_path)

    pick_index = next(
        index
        for index, step in enumerate(steps)
        if step.startswith("pick_from_rack ") and " book_pink " in f" {step} "
    )
    place_index = next(
        index
        for index, step in enumerate(steps)
        if step.startswith("place_on_table ") and " book_pink " in f" {step} "
    )
    stack_index = next(
        index
        for index, step in enumerate(steps)
        if step.startswith("stack ") and step.endswith("book_white book_pink")
    )
    assert pick_index < place_index < stack_index
    assert not any(
        step.startswith("stack ") and step.endswith(" tissue1") for step in steps
    )

    planner_problem = json.loads(
        (tmp_path / "results-0" / "problem.json").read_text(encoding="utf-8")
    )
    assert "(not (is_open drawer_yellow))" in planner_problem["init"]
    assert "(not (is_open drawer_pink))" in planner_problem["init"]


@pytest.mark.planner
def test_kitchen12_repositions_both_rack_plates_before_use(tmp_path):
    _require_planner()
    result = oracle_phygraph_pipeline(
        ORACLE_DIR / "kitchen_12.json",
        DOMAIN,
        tmp_path,
        run_planner=True,
    )
    steps = parse_plans(result.plan_path)

    for plate in ("red_plate", "orange_plate"):
        pick_index = next(
            index
            for index, step in enumerate(steps)
            if step.startswith("pick_from_rack ") and f" {plate} " in f" {step} "
        )
        place_index = next(
            index
            for index, step in enumerate(steps)
            if step.startswith("place_on_table ") and f" {plate} " in f" {step} "
        )
        use_index = next(
            index
            for index, step in enumerate(steps)
            if step.startswith("put_on_plate ") and f" {plate} " in f" {step} "
        )
        assert pick_index < place_index < use_index


@pytest.mark.planner
def test_exclusive_support_clear_invariant_blocks_double_occupancy(tmp_path):
    _require_planner()
    scene = {
        "schema_version": "0.1",
        "scene_id": "exclusive_support_counterexample",
        "observation_scope": "synthetic",
        "held_candidates_complete": True,
        "hand_state_provenance": "synthetic",
        "entities": [
            {
                "id": "robot1",
                "categories": ["robot"],
                "roles": ["robot"],
                "roles_complete": True,
                "incoming_support_complete": True,
            },
            {
                "id": "table1",
                "categories": ["table"],
                "roles": ["fixture", "surface", "stable_support_root"],
                "roles_complete": True,
                "incoming_support_complete": True,
            },
            {
                "id": "plate1",
                "categories": ["plate"],
                "roles": ["movable", "surface", "intrinsic_stack_target"],
                "roles_complete": True,
                "incoming_support_complete": True,
            },
            {
                "id": "item1",
                "categories": ["egg"],
                "roles": ["movable"],
                "roles_complete": True,
                "incoming_support_complete": True,
            },
            {
                "id": "item2",
                "categories": ["block"],
                "roles": ["movable"],
                "roles_complete": True,
                "incoming_support_complete": True,
            },
        ],
        "relations": [
            {
                "kind": "direct_support",
                "subject": subject,
                "target": "table1",
                "truth": "true",
                "provenance": "synthetic",
            }
            for subject in ("plate1", "item1", "item2")
        ],
        "properties": [],
        "goal": "(and (on_plate item1 plate1) (on item2 plate1))",
    }
    scene_path = tmp_path / "scene.json"
    scene_path.write_text(json.dumps(scene), encoding="utf-8")

    result = oracle_phygraph_pipeline(
        scene_path,
        DOMAIN,
        tmp_path / "output",
        run_planner=True,
    )

    assert result.plan_path is None
    assert (result.save_dir / "solution.txt").read_text(encoding="utf-8") == (
        "No solution found.\n"
    )


@pytest.mark.planner
def test_stable_counter_root_permits_stack(tmp_path):
    _require_planner()
    result = oracle_phygraph_pipeline(
        _one_step_stack_scene(tmp_path, "counter", stable=True),
        DOMAIN,
        tmp_path / "run",
        run_planner=True,
    )

    assert "(on_counter block_bottom table1)" in result.compilation.init
    assert "(stable_support_root table1)" in result.compilation.init
    assert result.plan_path is not None
    assert parse_plans(result.plan_path) == ["stack robot block_top block_bottom"]


@pytest.mark.planner
def test_non_root_table_blocks_stack_as_unsolvable(tmp_path):
    _require_planner()
    result = oracle_phygraph_pipeline(
        _one_step_stack_scene(tmp_path, "table", stable=False),
        DOMAIN,
        tmp_path / "run",
        run_planner=True,
    )

    assert "(on_table block_bottom table1)" in result.compilation.init
    assert "(stable_support_root table1)" not in result.compilation.init
    assert result.compilation.unknown == []
    assert result.compilation.unmapped_planning_relevant == []
    assert result.plan_path is None


@pytest.mark.planner
def test_unary_floor_root_permits_stack(tmp_path):
    _require_planner()
    run_dir = tmp_path / "run"
    result = oracle_phygraph_pipeline(
        _one_step_stack_scene(tmp_path, "floor", stable=True),
        DOMAIN,
        run_dir,
        run_planner=True,
    )

    assert "(on_floor block_bottom)" in result.compilation.init
    observation_domain = json.loads(
        (run_dir / "observation_domain.json").read_text(encoding="utf-8")
    )
    stack = observation_domain["operators"]["stack"]
    assert "(valid_stack_context ?o2)" in stack
    assert "(on_floor ?o2 ?support)" not in stack
    assert result.plan_path is not None
    assert parse_plans(result.plan_path) == ["stack robot block_top block_bottom"]


@pytest.mark.planner
def test_certified_context_follows_rooted_on_plate_chain(tmp_path):
    _require_planner()
    scene = {
        "schema_version": "0.1",
        "scene_id": "rooted_on_plate_chain",
        "observation_scope": "synthetic",
        "held_candidates_complete": True,
        "hand_state_provenance": "synthetic",
        "entities": [
            _entity("robot1", ["robot"], ["robot"]),
            _entity(
                "table1",
                ["table"],
                ["fixture", "surface", "stable_support_root"],
            ),
            _entity(
                "plate1",
                ["plate"],
                ["movable", "surface", "intrinsic_stack_target"],
            ),
            _entity(
                "block_bottom",
                ["block"],
                ["movable", "surface", "intrinsic_stack_target"],
            ),
            _entity("block_top", ["block"], ["movable"]),
        ],
        "relations": [
            {
                "kind": "direct_support",
                "subject": "plate1",
                "target": "table1",
                "truth": "true",
                "provenance": "synthetic",
            },
            {
                "kind": "direct_support",
                "subject": "block_bottom",
                "target": "plate1",
                "truth": "true",
                "provenance": "synthetic",
            },
            {
                "kind": "held",
                "subject": "block_top",
                "target": "robot1",
                "truth": "true",
                "provenance": "synthetic",
            },
        ],
        "properties": [],
        "goal": "(and (on block_top block_bottom))",
    }
    scene_path = tmp_path / "scene.json"
    scene_path.write_text(json.dumps(scene), encoding="utf-8")

    result = oracle_phygraph_pipeline(
        scene_path,
        DOMAIN,
        tmp_path / "run",
        run_planner=True,
    )

    assert "(on_plate block_bottom plate1)" in result.compilation.init
    assert "(valid_stack_context block_bottom)" in result.compilation.init
    assert result.plan_path is not None
    assert parse_plans(result.plan_path) == [
        "stack robot1 block_top block_bottom"
    ]


@pytest.mark.planner
def test_uncertified_lid_on_pot_cannot_seed_stack_chain(tmp_path):
    _require_planner()
    scene = {
        "schema_version": "0.1",
        "scene_id": "unrooted_lid_on_pot",
        "observation_scope": "synthetic",
        "held_candidates_complete": True,
        "hand_state_provenance": "synthetic",
        "entities": [
            _entity("robot1", ["robot"], ["robot"]),
            _entity("rack1", ["rack"], ["fixture", "surface"]),
            _entity(
                "pot1",
                ["pot"],
                [
                    "movable",
                    "surface",
                    "container",
                    "intrinsic_stack_target",
                ],
            ),
            _entity(
                "lid1",
                ["lid"],
                ["movable", "surface", "intrinsic_stack_target"],
            ),
            _entity("block1", ["block"], ["movable"]),
        ],
        "relations": [
            {
                "kind": "direct_support",
                "subject": "pot1",
                "target": "rack1",
                "truth": "true",
                "provenance": "synthetic",
            },
            {
                "kind": "direct_support",
                "subject": "lid1",
                "target": "pot1",
                "truth": "true",
                "provenance": "synthetic",
            },
            {
                "kind": "held",
                "subject": "block1",
                "target": "robot1",
                "truth": "true",
                "provenance": "synthetic",
            },
        ],
        "properties": [],
        "goal": "(and (on block1 lid1))",
    }
    scene_path = tmp_path / "scene.json"
    scene_path.write_text(json.dumps(scene), encoding="utf-8")

    result = oracle_phygraph_pipeline(
        scene_path,
        DOMAIN,
        tmp_path / "run",
        run_planner=True,
    )

    assert "(on lid1 pot1)" in result.compilation.init
    assert "(valid_stack_context lid1)" not in result.compilation.init
    assert result.plan_path is None


@pytest.mark.planner
def test_support_certificate_cannot_outlive_removed_ancestor(tmp_path):
    _require_planner()
    scene = {
        "schema_version": "0.1",
        "scene_id": "remove_loaded_lid_counterexample",
        "observation_scope": "synthetic",
        "held_candidates_complete": True,
        "hand_state_provenance": "synthetic",
        "entities": [
            _entity("robot1", ["robot"], ["robot"]),
            _entity(
                "table1",
                ["table"],
                ["fixture", "surface", "stable_support_root"],
            ),
            _entity(
                "pot1",
                ["pot"],
                [
                    "movable",
                    "surface",
                    "container",
                    "intrinsic_stack_target",
                ],
            ),
            _entity(
                "lid1",
                ["lid"],
                ["movable", "surface", "intrinsic_stack_target"],
            ),
            _entity(
                "top1",
                ["block"],
                ["movable", "surface", "intrinsic_stack_target"],
            ),
            _entity("block1", ["block"], ["movable"]),
        ],
        "relations": [
            {
                "kind": "direct_support",
                "subject": "pot1",
                "target": "table1",
                "truth": "true",
                "provenance": "synthetic",
            },
            {
                "kind": "direct_support",
                "subject": "lid1",
                "target": "pot1",
                "truth": "true",
                "provenance": "synthetic",
            },
            {
                "kind": "direct_support",
                "subject": "top1",
                "target": "lid1",
                "truth": "true",
                "provenance": "synthetic",
            },
            {
                "kind": "held",
                "subject": "block1",
                "target": "robot1",
                "truth": "true",
                "provenance": "synthetic",
            },
        ],
        "properties": [
            {
                "predicate": "is_open",
                "arguments": ["pot1"],
                "truth": "false",
                "provenance": "synthetic",
            }
        ],
        "goal": "(and (is_open pot1) (on block1 top1))",
    }
    scene_path = tmp_path / "scene.json"
    scene_path.write_text(json.dumps(scene), encoding="utf-8")

    result = oracle_phygraph_pipeline(
        scene_path,
        DOMAIN,
        tmp_path / "run",
        run_planner=True,
    )
    steps = parse_plans(result.plan_path)

    unstack_index = steps.index("unstack robot1 top1 lid1")
    remove_index = steps.index("remove_lid robot1 lid1 pot1")
    assert unstack_index < remove_index
    assert len(steps) == 6


@pytest.mark.planner
def test_unsolvable_rerun_cannot_reuse_stale_plan(tmp_path):
    _require_planner()
    run_dir = tmp_path / "run"
    first = oracle_phygraph_pipeline(
        ORACLE_DIR / "combination_16.json",
        DOMAIN,
        run_dir,
        run_planner=True,
    )
    assert first.plan_path is not None

    second = oracle_phygraph_pipeline(
        _one_step_stack_scene(tmp_path, "table", stable=False),
        DOMAIN,
        run_dir,
        run_planner=True,
    )

    assert second.plan_path is None
    assert (run_dir / "solution.txt").read_text(encoding="utf-8") == (
        "No solution found.\n"
    )

    third = oracle_phygraph_pipeline(
        ORACLE_DIR / "combination_16.json",
        DOMAIN,
        run_dir,
        run_planner=False,
    )
    assert third.plan_path is None
    assert not (run_dir / "solution.txt").exists()
    assert not (run_dir / "results-0" / "outputs.txt").exists()


@pytest.mark.planner
def test_initially_satisfied_goal_returns_valid_zero_step_plan(tmp_path):
    _require_planner()
    data = json.loads(
        (ORACLE_DIR / "combination_16.json").read_text(encoding="utf-8")
    )
    data["scene_id"] = "already_satisfied_goal"
    data["goal"] = "(and (on_rack plate_red rack_right))"
    scene_path = tmp_path / "scene.json"
    scene_path.write_text(json.dumps(data), encoding="utf-8")

    result = oracle_phygraph_pipeline(
        scene_path,
        DOMAIN,
        tmp_path / "run",
        run_planner=True,
    )

    assert result.plan_path is not None
    assert parse_plans(result.plan_path) == []
    assert "; cost = 0" in result.plan_path.read_text(encoding="utf-8")
