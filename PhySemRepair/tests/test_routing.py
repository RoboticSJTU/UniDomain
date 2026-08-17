import json
from pathlib import Path

import pytest
from physemrepair.models import Atom, ProblemView
from physemrepair.pddl_parsing import parse_plan_text, parse_problem_text
from physemrepair.physical_contract import load_physical_contract
from physemrepair.routing import (
    SelectiveRepairDecision,
    apply_deterministic_ordered_goal,
    compare_perception_passes,
    decide_selective_repair,
)
from pydantic import ValidationError

ROOT = Path(__file__).resolve().parent / "fixtures"
CONTRACT = load_physical_contract(ROOT / "data/physemrepair/physical_semantics.json")
if not (ROOT / "data/tasks/tasks.json").is_file():
    pytest.skip("requires `unidomain download tasks`", allow_module_level=True)
TASKS = json.loads((ROOT / "data/tasks/tasks.json").read_text(encoding="utf-8"))


def _released(task_id):
    task_root = ROOT / "data/results/Unidomain" / task_id
    return (
        parse_problem_text((task_root / "problem.pddl").read_text(encoding="utf-8")),
        parse_plan_text((task_root / "results.txt").read_text(encoding="utf-8")),
    )


@pytest.mark.parametrize("task_number", range(1, 21))
def test_released_blockworld_passes_without_extra_vlm_or_rewrite(task_number):
    task_id = f"BlockWorld-{task_number}"
    problem, plan = _released(task_id)

    decision = decide_selective_repair(
        instruction=TASKS[task_id]["instruction"],
        problem=problem,
        plan=plan,
        contract=CONTRACT,
    )

    assert decision.route == "passthrough"
    assert decision.extra_vlm_call_count == 0
    assert decision.deterministic_goal is None
    assert decision.physical_subjects == []
    assert decision.locked_components == [
        "initial_state",
        "goal_state",
        "released_plan",
    ]


def test_combination_8_uses_deterministic_goal_repair_without_vlm():
    task_id = "Combination-8"
    problem, plan = _released(task_id)

    decision = decide_selective_repair(
        instruction=TASKS[task_id]["instruction"],
        problem=problem,
        plan=plan,
        contract=CONTRACT,
    )

    assert decision.route == "deterministic_goal_repair"
    assert decision.extra_vlm_call_count == 0
    assert decision.deterministic_goal is not None
    goal = {atom.canonical() for atom in decision.deterministic_goal}
    assert "(on block1 block2)" in goal
    assert "(on_table block8 table)" in goal
    assert "(clear block1)" in goal
    assert "(clear block8)" not in goal


def test_deterministic_goal_repair_preserves_complete_initial_state():
    task_id = "Combination-8"
    problem, _ = _released(task_id)
    decision = decide_selective_repair(
        instruction=TASKS[task_id]["instruction"],
        problem=problem,
        plan=[],
        contract=CONTRACT,
    )

    repaired = apply_deterministic_ordered_goal(
        problem=problem,
        verification=decision.ordered_goal_certificate,
        contract=CONTRACT,
    )

    assert repaired.objects == problem.objects
    assert repaired.init == problem.init


@pytest.mark.parametrize("task_id", ["Combination-38", "Combination-39"])
def test_macro_ancestor_duplicates_use_deterministic_projection(task_id):
    problem, plan = _released(task_id)

    decision = decide_selective_repair(
        instruction=TASKS[task_id]["instruction"],
        problem=problem,
        plan=plan,
        contract=CONTRACT,
    )

    assert decision.graph_certificate.initial.status == "FAIL"
    assert decision.projected_graph_certificate is not None
    assert decision.projected_graph_certificate.initial.status == "PASS"
    assert decision.route == "replan_only"
    assert decision.extra_vlm_stages == []
    assert decision.physical_subjects == []
    assert decision.deterministic_initial is not None
    init = {atom.canonical() for atom in decision.deterministic_initial}
    assert "(on block_yellow block_purple)" in init
    assert "(on block_purple block_green)" in init
    assert "(on block_red block_orange)" in init
    assert "(on block_orange block_blue)" in init
    assert "(on_table block_yellow table1)" not in init
    assert "(on_table block_red table1)" not in init


def test_projected_pass_locks_kitchen_rack_edges_without_extra_vlm():
    task_id = "Kitchen-13"
    problem, plan = _released(task_id)

    decision = decide_selective_repair(
        instruction=TASKS[task_id]["instruction"],
        problem=problem,
        plan=plan,
        contract=CONTRACT,
    )

    assert decision.graph_certificate.status == "FAIL"
    assert decision.projected_graph_certificate is not None
    assert decision.projected_graph_certificate.status == "PASS"
    assert decision.route == "replan_only"
    assert decision.extra_vlm_stages == []
    assert decision.physical_subjects == []
    init = {atom.canonical() for atom in decision.deterministic_initial}
    assert "(on_rack red_plate rack1)" in init
    assert "(on_rack blue_plate rack1)" in init
    assert "(on_rack yellow_plate rack1)" in init
    assert "(on_table red_plate table1)" not in init


def test_self_consistent_passive_plate_is_reviewed_when_pass_agreement_is_absent():
    task_id = "Combination-16"
    problem, plan = _released(task_id)

    decision = decide_selective_repair(
        instruction=TASKS[task_id]["instruction"],
        problem=problem,
        plan=plan,
        contract=CONTRACT,
    )

    assert decision.graph_certificate.status == "PASS"
    assert decision.perception_agreement.status == "NOT_PROVIDED"
    assert decision.route == "targeted_physical_review"
    assert decision.physical_subjects == ["plate_red"]
    assert decision.extra_vlm_call_count == 1


def test_two_normal_passes_agreeing_on_critical_edges_suppress_extra_review():
    task_id = "Combination-16"
    problem, plan = _released(task_id)

    decision = decide_selective_repair(
        instruction=TASKS[task_id]["instruction"],
        problem=problem,
        plan=plan,
        contract=CONTRACT,
        first_pass_problem=problem,
    )

    assert decision.perception_agreement.status == "AGREE"
    assert "plate_red" in decision.perception_agreement.agreed_subjects
    assert decision.route == "passthrough"
    assert decision.extra_vlm_call_count == 0


def test_disagreement_between_normal_passes_opens_only_disputed_component():
    task_id = "Combination-16"
    problem, plan = _released(task_id)
    first_init = [
        atom
        for atom in problem.init
        if not (atom.predicate == "on_table" and atom.arguments and atom.arguments[0] == "plate_red")
    ]
    first_init.append(Atom(predicate="on_rack", arguments=["plate_red", "rack_right"]))
    first_problem = ProblemView(
        objects=list(problem.objects),
        init=first_init,
        goal=list(problem.goal),
    )

    decision = decide_selective_repair(
        instruction=TASKS[task_id]["instruction"],
        problem=problem,
        plan=plan,
        contract=CONTRACT,
        first_pass_problem=first_problem,
    )

    assert decision.perception_agreement.status == "DISAGREE"
    assert decision.perception_agreement.disagreement_subjects == ["plate_red"]
    assert decision.physical_subjects == ["plate_red"]
    assert decision.extra_vlm_stages == ["physical_review"]


def test_empty_plan_compares_movable_goal_support_before_replanning():
    task_id = "Combination-16"
    problem, _ = _released(task_id)
    first_init = [
        atom
        for atom in problem.init
        if not (atom.predicate == "on_table" and atom.arguments and atom.arguments[0] == "plate_red")
    ]
    first_init.append(Atom(predicate="on_rack", arguments=["plate_red", "rack_right"]))
    first_problem = ProblemView(
        objects=list(problem.objects),
        init=first_init,
        goal=list(problem.goal),
    )

    decision = decide_selective_repair(
        instruction=TASKS[task_id]["instruction"],
        problem=problem,
        plan=[],
        contract=CONTRACT,
        first_pass_problem=first_problem,
    )

    assert "plate_red" in decision.perception_agreement.critical_subjects
    assert decision.perception_agreement.status == "DISAGREE"
    assert decision.perception_agreement.disagreement_subjects == ["plate_red"]
    assert decision.route == "targeted_physical_review"
    assert decision.physical_subjects == ["plate_red"]
    assert decision.extra_vlm_stages == ["physical_review"]
    assert decision.plan_only_visual_exemption_proven is False


def test_empty_plan_with_agreed_goal_support_remains_plan_only():
    task_id = "Combination-16"
    problem, _ = _released(task_id)

    decision = decide_selective_repair(
        instruction=TASKS[task_id]["instruction"],
        problem=problem,
        plan=[],
        contract=CONTRACT,
        first_pass_problem=problem,
    )

    assert "plate_red" in decision.perception_agreement.critical_subjects
    assert decision.perception_agreement.status == "AGREE"
    assert decision.route == "replan_only"
    assert decision.physical_subjects == []
    assert decision.extra_vlm_call_count == 0
    assert decision.plan_only_visual_exemption_proven is True


def test_empty_plan_does_not_open_a_fixed_goal_parent():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 egg1)
          (:init
            (table table1)
            (hand_free robot)
            (on_table egg1 table1))
          (:goal (and (on_table egg1 table1)))
        )
        """
    )

    decision = decide_selective_repair(
        instruction="Put the egg on the table.",
        problem=problem,
        plan=[],
        contract=CONTRACT,
        first_pass_problem=problem,
    )

    assert "table1" not in decision.perception_agreement.critical_subjects
    assert decision.physical_subjects == []
    assert decision.extra_vlm_call_count == 0


def test_transparent_object_aliases_are_aligned_before_edge_comparison():
    final_problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table cup spoon bowl1 bowl2)
          (:init
            (table table)
            (cup cup)
            (scoop spoon)
            (bowl bowl1)
            (bowl bowl2)
            (on_table cup table)
            (on_table bowl1 table)
            (on_table bowl2 table)
            (in_cup spoon cup)
            (hand_free robot))
          (:goal (and (in_cup spoon cup)))
        )
        """
    )
    first_problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table cup1 spoon1 bowl1 bowl2)
          (:init
            (table table)
            (cup cup1)
            (scoop spoon1)
            (bowl bowl1)
            (bowl bowl2)
            (on_table cup1 table)
            (on_table bowl1 table)
            (on_table bowl2 table)
            (in_cup spoon1 cup1)
            (hand_free robot))
          (:goal (and (in_cup spoon1 cup1)))
        )
        """
    )

    decision = decide_selective_repair(
        instruction="Put the spoon in the cup.",
        problem=final_problem,
        plan=parse_plan_text("(stir robot spoon bowl1)"),
        contract=CONTRACT,
        first_pass_problem=first_problem,
    )

    assert decision.perception_agreement.status == "AGREE"
    assert decision.perception_agreement.agreed_subjects == ["spoon"]
    assert any("cup1 -> cup" in reason and "spoon1 -> spoon" in reason for reason in decision.perception_agreement.reasons)
    assert decision.route == "passthrough"
    assert decision.extra_vlm_call_count == 0


def test_unique_numeric_ids_align_with_prefixed_block_ids():
    final_problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table block1 block2)
          (:init
            (table table)
            (hand_free robot)
            (on block1 block2)
            (on_table block2 table))
          (:goal
            (and (on block1 block2) (on_table block2 table)))
        )
        """
    )
    first_problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table 1 2)
          (:init
            (table table)
            (hand_free robot)
            (on 1 2)
            (on_table 2 table))
          (:goal (and (on 1 2) (on_table 2 table)))
        )
        """
    )

    agreement = compare_perception_passes(
        final_problem=final_problem,
        first_pass_problem=first_problem,
        plan=parse_plan_text("(unstack robot block1 block2)"),
        contract=CONTRACT,
    )

    assert agreement.status == "AGREE"
    assert agreement.agreed_subjects == ["block1", "block2"]
    assert any("1 -> block1" in reason and "2 -> block2" in reason for reason in agreement.reasons)


def test_ambiguous_aliases_are_not_guessed():
    final_problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table cup spoon)
          (:init
            (table table)
            (cup cup)
            (scoop spoon)
            (on_table cup table)
            (in_cup spoon cup)
            (hand_free robot))
          (:goal (and (in_cup spoon cup)))
        )
        """
    )
    first_problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table cup1 cup2 spoon1 spoon2)
          (:init
            (table table)
            (cup cup1)
            (cup cup2)
            (scoop spoon1)
            (scoop spoon2)
            (on_table cup1 table)
            (on_table cup2 table)
            (in_cup spoon1 cup1)
            (in_cup spoon2 cup2)
            (hand_free robot))
          (:goal (and (in_cup spoon1 cup1)))
        )
        """
    )

    agreement = compare_perception_passes(
        final_problem=final_problem,
        first_pass_problem=first_problem,
        plan=parse_plan_text("(stir robot spoon cup)"),
        contract=CONTRACT,
    )

    assert agreement.status == "UNKNOWN"
    assert agreement.missing_subjects == ["spoon"]
    assert not any("spoon1 -> spoon" in reason for reason in agreement.reasons)


def test_container_parent_is_read_only_context_not_a_mutable_review_subject():
    final_problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table cup spoon)
          (:init
            (table table)
            (cup cup)
            (scoop spoon)
            (on_table cup table)
            (in_cup spoon cup)
            (hand_free robot))
          (:goal (and (in_cup spoon cup)))
        )
        """
    )
    first_problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table cup spoon)
          (:init
            (table table)
            (cup cup)
            (scoop spoon)
            (on_table cup table)
            (on_table spoon table)
            (hand_free robot))
          (:goal (and (in_cup spoon cup)))
        )
        """
    )

    decision = decide_selective_repair(
        instruction="Return the spoon to the cup.",
        problem=final_problem,
        plan=parse_plan_text("(stir robot spoon cup)"),
        contract=CONTRACT,
        first_pass_problem=first_problem,
    )

    assert decision.perception_agreement.status == "DISAGREE"
    assert decision.physical_subjects == ["spoon"]
    assert "cup" not in decision.physical_subjects


@pytest.mark.parametrize("task_id", ["Combination-36", "Combination-40"])
def test_valid_initial_graph_but_invalid_replay_routes_to_replan_only(task_id):
    problem, plan = _released(task_id)

    decision = decide_selective_repair(
        instruction=TASKS[task_id]["instruction"],
        problem=problem,
        plan=plan,
        contract=CONTRACT,
    )

    assert decision.graph_certificate.initial.status == "PASS"
    assert decision.graph_certificate.replay.status == "FAIL"
    assert decision.route == "replan_only"
    assert decision.extra_vlm_call_count == 0
    assert decision.locked_components == ["initial_state", "goal_state"]


def test_remove_lid_graph_projection_preserves_verified_passthrough():
    task_id = "Kitchen-1"
    problem, plan = _released(task_id)

    decision = decide_selective_repair(
        instruction=TASKS[task_id]["instruction"],
        problem=problem,
        plan=plan,
        contract=CONTRACT,
        first_pass_problem=problem,
    )

    assert decision.graph_certificate.status == "PASS"
    assert decision.route == "passthrough"
    assert decision.extra_vlm_call_count == 0


def test_coverage_only_unknown_proves_byte_exact_passthrough_exemption():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot bed1 blanket)
          (:init
            (bed bed1)
            (hand_free robot)
            (on_floor bed1)
            (on_bed blanket bed1))
          (:goal (and (is_pulled blanket)))
        )
        """
    )
    plan = parse_plan_text("(pull_from_bed robot blanket bed1)")

    decision = decide_selective_repair(
        instruction="Pull the blanket from the bed.",
        problem=problem,
        plan=plan,
        contract=CONTRACT,
        first_pass_problem=problem,
    )

    assert decision.graph_certificate.status == "UNKNOWN"
    assert decision.route == "passthrough_unverified"
    assert decision.coverage_only_passthrough_exemption_proven is True
    assert decision.extra_vlm_call_count == 0


def test_visual_attribute_with_several_unlabeled_candidates_opens_goal_review():
    task_id = "Desktop-20"
    problem, plan = _released(task_id)

    decision = decide_selective_repair(
        instruction=TASKS[task_id]["instruction"],
        problem=problem,
        plan=plan,
        contract=CONTRACT,
    )

    assert decision.graph_certificate.status == "PASS"
    assert decision.route == "targeted_goal_review"
    assert decision.extra_vlm_stages == ["goal_review"]
    assert "initial_state" in decision.locked_components
    assert any("white book" in reason or "pink book" in reason for reason in decision.reasons)


def test_graph_failure_with_no_roster_bound_slice_is_blocked_not_passed():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 egg1)
          (:init
            (table table1)
            (hand_free robot)
            (on_table egg1 table1)
            (on_table ghost table1))
          (:goal (and (on_table egg1 table1)))
        )
        """
    )

    decision = decide_selective_repair(
        instruction="Push the egg.",
        problem=problem,
        plan=parse_plan_text("(push robot egg1)"),
        contract=CONTRACT,
    )

    assert decision.graph_certificate.initial.status == "FAIL"
    assert decision.route == "blocked_invalid_artifact"
    assert decision.extra_vlm_call_count == 0


def test_route_schema_rejects_stage_and_lock_state_drift():
    task_id = "BlockWorld-1"
    problem, plan = _released(task_id)
    decision = decide_selective_repair(
        instruction=TASKS[task_id]["instruction"],
        problem=problem,
        plan=plan,
        contract=CONTRACT,
    )
    payload = decision.model_dump(mode="json")
    payload["extra_vlm_stages"] = ["goal_review"]
    with pytest.raises(ValidationError, match="requires extra_vlm_stages"):
        SelectiveRepairDecision.model_validate(payload)

    payload = decision.model_dump(mode="json")
    payload["locked_components"] = ["initial_state"]
    with pytest.raises(ValidationError, match="requires locked_components"):
        SelectiveRepairDecision.model_validate(payload)

    payload = decision.model_dump(mode="json")
    payload["route"] = "passthrough_unverified"
    with pytest.raises(
        ValidationError,
        match="requires an UNKNOWN graph certificate",
    ):
        SelectiveRepairDecision.model_validate(payload)

    payload = decision.model_dump(mode="json")
    payload["route"] = "blocked_invalid_artifact"
    payload["locked_components"] = ["goal_state", "released_plan"]
    with pytest.raises(
        ValidationError,
        match="cannot carry a PASS graph certificate",
    ):
        SelectiveRepairDecision.model_validate(payload)


def test_ordinary_instruction_goal_mismatch_routes_to_goal_review():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 bowl1 egg1)
          (:init
            (table table1)
            (bowl bowl1)
            (hand_free robot)
            (on_table egg1 table1))
          (:goal (and (on_table egg1 table1)))
        )
        """
    )

    decision = decide_selective_repair(
        instruction="Put the egg in the bowl.",
        problem=problem,
        plan=parse_plan_text("(push robot egg1)"),
        contract=CONTRACT,
    )

    assert decision.graph_certificate.status == "PASS"
    assert decision.instruction_goal_certificate.status == "FAIL"
    assert decision.route == "targeted_goal_review"


def test_ordered_repair_does_not_suppress_independent_identity_review():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 block1 block2 book_a book_b)
          (:init
            (table table1)
            (hand_free robot)
            (on block2 block1)
            (on_table block1 table1)
            (on book_a book_b)
            (on_table book_b table1))
          (:goal
            (and
              (on block2 block1)
              (on_table block1 table1)
              (on book_a book_b)))
        )
        """
    )

    decision = decide_selective_repair(
        instruction=("Arrange all blocks in a single stack (from top to bottom): 1, 2. Put the white book on the pink book."),
        problem=problem,
        plan=parse_plan_text("(push robot block1)"),
        contract=CONTRACT,
    )

    assert decision.deterministic_goal is not None
    assert decision.instruction_goal_certificate.status == "UNKNOWN"
    assert decision.route == "targeted_goal_review"
    assert decision.extra_vlm_stages == ["goal_review"]
