import json
from copy import deepcopy
from pathlib import Path

from physemrepair.affordance_guard import (
    STACK_SUPPORTED_PREDICATE,
    UNSTACK_SUPPORT_PREDICATE,
    compile_stack_affordance_guard,
    infer_stack_supported_objects,
    infer_stackable_objects,
    infer_unstack_support_objects,
)
from physemrepair.pddl_parsing import (
    parse_plan_text,
    parse_problem_text,
)
from physemrepair.physical_contract import load_physical_contract

ROOT = Path(__file__).resolve().parent / "fixtures"
CONTRACT = load_physical_contract(ROOT / "data/physemrepair/physical_semantics.json")
META_DOMAIN = json.loads((ROOT / "data/meta_domain/meta_domain.json").read_text(encoding="utf-8"))


def test_goal_stack_certifies_books_but_not_unrelated_tissue():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 tissue1 book_white book_pink)
          (:init
            (table table1)
            (rack rack1)
            (on_table tissue1 table1)
            (on_rack book_white rack1)
            (on_rack book_pink rack1))
          (:goal
            (and
              (on_table tissue1 table1)
              (on book_white book_pink)))
        )
        """
    )

    assert infer_stackable_objects(
        problem=problem,
        contract=CONTRACT,
    ) == {"book_white", "book_pink"}

    domain, guarded_problem, stackable = compile_stack_affordance_guard(
        meta_domain=META_DOMAIN,
        problem=problem,
        contract=CONTRACT,
    )

    assert stackable == {"book_white", "book_pink"}
    init = {atom.canonical() for atom in guarded_problem.init}
    assert "(stackable book_white)" in init
    assert "(stackable book_pink)" in init
    assert "(stackable tissue1)" not in init
    assert "(stack_supported tissue1)" in init
    assert "(stack_supported book_white)" not in init
    assert "(stack_supported book_pink)" not in init
    assert "(stackable ?o1)" in domain["operators"]["stack"]
    assert "(stackable ?o2)" in domain["operators"]["stack"]
    assert "(stack_supported ?o2)" in domain["operators"]["stack"]
    assert "(stackable ?o1)" in domain["operators"]["unstack"]
    assert "(unstack_support ?o2)" in domain["operators"]["unstack"]


def test_existing_movable_stack_is_certified_for_unstacking():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 block_a block_b drawer1)
          (:init
            (table table1)
            (drawer drawer1)
            (on block_a block_b)
            (on_table block_b table1))
          (:goal
            (and
              (in_drawer block_a drawer1)
              (in_drawer block_b drawer1)))
        )
        """
    )

    assert infer_stackable_objects(
        problem=problem,
        contract=CONTRACT,
    ) == {"block_a", "block_b"}


def test_observed_drawer_top_is_unstack_only_fallback_support():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot drawer1 block_a)
          (:init
            (drawer drawer1)
            (on block_a drawer1))
          (:goal (and (in_drawer block_a drawer1)))
        )
        """
    )

    stackable = infer_stackable_objects(
        problem=problem,
        contract=CONTRACT,
    )
    supports = infer_unstack_support_objects(
        problem=problem,
        contract=CONTRACT,
        stackable=stackable,
    )
    domain, guarded_problem, compiled_stackable = compile_stack_affordance_guard(
        meta_domain=META_DOMAIN,
        problem=problem,
        contract=CONTRACT,
    )

    assert CONTRACT.generic_support_fallback_types == {"drawer"}
    assert stackable == {"block_a"}
    assert compiled_stackable == stackable
    assert supports == {"block_a", "drawer1"}
    init = {atom.canonical() for atom in guarded_problem.init}
    assert "(stackable block_a)" in init
    assert "(stackable drawer1)" not in init
    assert "(unstack_support block_a)" in init
    assert "(unstack_support drawer1)" in init
    assert "(unstack_support ?o2)" in domain["operators"]["unstack"]
    assert "(stackable ?o2)" in domain["operators"]["stack"]


def test_generic_lid_on_typed_pot_is_not_a_stack_affordance():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot pot1 lid1)
          (:init
            (pot pot1)
            (on lid1 pot1))
          (:goal (and (is_open pot1)))
        )
        """
    )

    assert (
        infer_stackable_objects(
            problem=problem,
            contract=CONTRACT,
        )
        == set()
    )


def test_typed_fixture_cannot_be_a_generic_stack_subject_or_support_bridge():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 bowl1)
          (:init
            (table table1)
            (rack rack1)
            (bowl bowl1)
            (on_table rack1 table1)
            (on bowl1 rack1))
          (:goal (and (on rack1 bowl1)))
        )
        """
    )

    assert (
        infer_stackable_objects(
            problem=problem,
            contract=CONTRACT,
        )
        == set()
    )
    assert (
        infer_stack_supported_objects(
            problem=problem,
            contract=CONTRACT,
        )
        == set()
    )


def test_dynamic_support_closes_generic_on_chain_from_table_only():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 a b c x y)
          (:init
            (table table1)
            (rack rack1)
            (on_table c table1)
            (on b c)
            (on a b)
            (on_rack y rack1)
            (on x y))
          (:goal (and (on a b)))
        )
        """
    )

    assert infer_stack_supported_objects(
        problem=problem,
        contract=CONTRACT,
    ) == {"a", "b", "c"}


def test_dynamic_support_requires_unique_location_and_typed_table_root():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 unknown_root a b c)
          (:init
            (table table1)
            (on_table a table1)
            (on a b)
            (on_table b table1)
            (on_table c unknown_root))
          (:goal (and (on_table b table1)))
        )
        """
    )

    assert infer_stack_supported_objects(
        problem=problem,
        contract=CONTRACT,
    ) == {"b"}


def test_rack_bowls_are_static_affordances_but_not_dynamic_supports():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 bowl_orange bowl_green)
          (:init
            (table table1)
            (rack rack1)
            (bowl bowl_orange)
            (bowl bowl_green)
            (on_rack bowl_orange rack1)
            (on_rack bowl_green rack1))
          (:goal
            (and
              (on bowl_orange bowl_green)
              (on_table bowl_green table1)))
        )
        """
    )

    domain, guarded_problem, stackable = compile_stack_affordance_guard(
        meta_domain=META_DOMAIN,
        problem=problem,
        contract=CONTRACT,
    )

    assert stackable == {"bowl_orange", "bowl_green"}
    assert (
        infer_stack_supported_objects(
            problem=problem,
            contract=CONTRACT,
        )
        == set()
    )
    init = {atom.canonical() for atom in guarded_problem.init}
    assert "(stack_supported bowl_orange)" not in init
    assert "(stack_supported bowl_green)" not in init
    assert "(stack_supported ?o2)" in domain["operators"]["stack"]


def test_dynamic_support_effects_follow_table_rooted_motion():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 drawer1 a b)
          (:init
            (table table1)
            (rack rack1)
            (drawer drawer1)
            (on_table b table1)
            (on a b))
          (:goal (and (on a b)))
        )
        """
    )

    domain, _, _ = compile_stack_affordance_guard(
        meta_domain=META_DOMAIN,
        problem=problem,
        contract=CONTRACT,
    )
    operators = domain["operators"]

    assert "(stack_supported ?o2)" in operators["stack"]
    assert "(stack_supported ?o1)" in operators["stack"]
    assert "(not (stack_supported ?o1))" in operators["unstack"]
    assert "(not (stack_supported ?o))" in operators["pick_from_table"]
    assert "(stack_supported ?o)" in operators["place_on_table"]
    assert "(not (stack_supported ?o))" in operators["place_on_rack"]
    assert "(not (stack_supported ?o))" in operators["place_in_drawer"]
    assert "(not (stack_supported ?o))" in operators["put_on_plate"]
    assert "(clear ?o)" in operators["pick_from_floor"]


def test_typed_stack_parameters_are_guarded_by_variable_not_type_tokens():
    meta_domain = deepcopy(META_DOMAIN)
    meta_domain["operators"]["stack"] = (
        "(:action stack "
        ":parameters (?r - robot ?o1 ?o2 - object) "
        ":precondition (and (holding ?r ?o1) (clear ?o2)) "
        ":effect (and (on ?o1 ?o2) (hand_free ?r)))"
    )
    meta_domain["operators"]["unstack"] = (
        "(:action unstack "
        ":parameters (?r - robot ?o1 ?o2 - object) "
        ":precondition (and (on ?o1 ?o2) (clear ?o1) (hand_free ?r)) "
        ":effect (and (holding ?r ?o1) (not (on ?o1 ?o2))))"
    )
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 a b)
          (:init (table table1) (on_table b table1) (on a b))
          (:goal (and (on a b)))
        )
        """
    )

    domain, _, _ = compile_stack_affordance_guard(
        meta_domain=meta_domain,
        problem=problem,
        contract=CONTRACT,
    )

    stack = domain["operators"]["stack"]
    assert "(stackable ?o1)" in stack
    assert "(stackable ?o2)" in stack
    assert "(stackable -)" not in stack
    assert "(stackable object)" not in stack


def test_non_stack_generic_on_effect_cannot_mint_dynamic_support():
    meta_domain = deepcopy(META_DOMAIN)
    meta_domain["operators"]["place_on_object"] = (
        "(:action place_on_object "
        ":parameters (?r ?o ?support) "
        ":precondition (holding ?r ?o) "
        ":effect (and (on ?o ?support) (hand_free ?r)))"
    )
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 a b)
          (:init (table table1) (on_table b table1))
          (:goal (and (on a b)))
        )
        """
    )

    domain, _, _ = compile_stack_affordance_guard(
        meta_domain=meta_domain,
        problem=problem,
        contract=CONTRACT,
    )

    operator = domain["operators"]["place_on_object"]
    assert "(stack_supported ?o)" not in operator.replace(
        "(not (stack_supported ?o))",
        "",
    )
    assert "(not (stack_supported ?o))" in operator


def test_released_blockworld_plans_keep_supported_stack_targets():
    for task_number in range(1, 21):
        task_root = ROOT / "data/results/Unidomain" / f"BlockWorld-{task_number}"
        problem = parse_problem_text((task_root / "problem.pddl").read_text(encoding="utf-8"))
        plan = parse_plan_text((task_root / "results.txt").read_text(encoding="utf-8"))
        supported = infer_stack_supported_objects(
            problem=problem,
            contract=CONTRACT,
        )

        for step in plan:
            if step.action == "stack":
                subject, target = step.arguments[-2:]
                assert target in supported, f"BlockWorld-{task_number} stacks onto unsupported target {target}"
                supported.add(subject)
            elif step.action == "unstack":
                supported.discard(step.arguments[-2])
            elif step.action == "pick_from_table":
                supported.discard(step.arguments[-2])
            elif step.action == "place_on_table":
                supported.add(step.arguments[-2])


def test_dynamic_predicate_name_is_stable_for_artifacts():
    assert STACK_SUPPORTED_PREDICATE == "stack_supported"
    assert UNSTACK_SUPPORT_PREDICATE == "unstack_support"
