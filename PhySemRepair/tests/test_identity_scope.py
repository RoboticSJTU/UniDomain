from pathlib import Path

from physemrepair.identity_scope import (
    detect_cross_pass_identity_conflicts,
    expand_goal_conditioned_physical_scope,
)
from physemrepair.models import (
    ArgumentGroundingEvidence,
    Atom,
    GoalLiteralEvidence,
    GoalStateReview,
    ProblemView,
)
from physemrepair.physical_contract import load_physical_contract

ROOT = Path(__file__).resolve().parent / "fixtures"
CONTRACT = load_physical_contract(ROOT / "data/physemrepair/physical_semantics.json")


def _problem(
    *,
    objects,
    init,
    goal,
) -> ProblemView:
    return ProblemView(
        objects=list(objects),
        init=[Atom(predicate=predicate, arguments=list(arguments)) for predicate, arguments in init],
        goal=[Atom(predicate=predicate, arguments=list(arguments)) for predicate, arguments in goal],
    )


def _review(
    *,
    predicate: str,
    arguments,
    references,
    bases=None,
) -> GoalStateReview:
    literal = Atom(predicate=predicate, arguments=list(arguments))
    if bases is None:
        bases = ["visible_attribute"] * len(arguments)
    groundings = [
        ArgumentGroundingEvidence(
            argument_index=index,
            object_id=object_id,
            referring_expression=reference,
            basis=basis,
            evidence=f"Visible evidence for {reference}.",
        )
        for index, (object_id, reference, basis) in enumerate(
            zip(arguments, references, bases)
        )
    ]
    return GoalStateReview(
        schema_version="unidomain-goal-state-review-v1",
        status="resolved",
        confidence=0.95,
        goal=[literal],
        evidence=[
            GoalLiteralEvidence(
                literal=literal,
                instruction_span="place the objects",
                argument_groundings=groundings,
            )
        ],
    )


def test_goal_delta_expands_physical_scope_to_both_changed_stack_roles():
    problem = _problem(
        objects=["robot", "book_title_a", "book_title_b", "table"],
        init=[
            ("hand_free", ["robot"]),
            ("table", ["table"]),
            ("on_table", ["book_title_a", "table"]),
            ("on_table", ["book_title_b", "table"]),
        ],
        goal=[("on", ["book_title_a", "book_title_b"])],
    )
    review = _review(
        predicate="on",
        arguments=["book_title_b", "book_title_a"],
        references=["the white book", "the pink book"],
    )

    scope = expand_goal_conditioned_physical_scope(
        problem=problem,
        goal_review=review,
        contract=CONTRACT,
        existing_subjects=["book_title_a"],
    )

    assert scope.changed_goal_objects == ["book_title_a", "book_title_b"]
    assert scope.visually_grounded_objects == ["book_title_a", "book_title_b"]
    assert scope.added_subjects == ["book_title_b"]
    assert scope.subjects_to_review == ["book_title_a", "book_title_b"]


def test_visual_identity_expands_scope_even_when_goal_symbols_are_unchanged():
    problem = _problem(
        objects=["robot", "object_alpha", "object_beta", "table"],
        init=[
            ("hand_free", ["robot"]),
            ("table", ["table"]),
            ("on_table", ["object_alpha", "table"]),
            ("on_table", ["object_beta", "table"]),
        ],
        goal=[("on", ["object_alpha", "object_beta"])],
    )
    review = _review(
        predicate="on",
        arguments=["object_alpha", "object_beta"],
        references=["the striped object", "the dotted object"],
    )

    scope = expand_goal_conditioned_physical_scope(
        problem=problem,
        goal_review=review,
        contract=CONTRACT,
        existing_subjects=[],
    )

    assert scope.changed_goal_objects == []
    assert scope.added_subjects == ["object_alpha", "object_beta"]


def test_inside_only_nonvisual_goal_endpoint_remains_locked():
    problem = _problem(
        objects=["robot", "item", "drawer1", "table", "rack1"],
        init=[
            ("hand_free", ["robot"]),
            ("drawer", ["drawer1"]),
            ("table", ["table"]),
            ("rack", ["rack1"]),
            ("in_drawer", ["item", "drawer1"]),
        ],
        goal=[("on_table", ["item", "table"])],
    )
    review = _review(
        predicate="on_rack",
        arguments=["item", "rack1"],
        references=["the item", "the rack"],
        bases=["instruction_identifier", "symbolic_type"],
    )

    scope = expand_goal_conditioned_physical_scope(
        problem=problem,
        goal_review=review,
        contract=CONTRACT,
        existing_subjects=[],
    )

    assert scope.changed_goal_objects == ["item", "rack1", "table"]
    assert scope.suppressed_hidden_objects == ["item"]
    assert scope.added_subjects == []


def test_cross_pass_descriptive_aliases_emit_identity_conflicts():
    final_problem = _problem(
        objects=["robot", "book_title_a", "book_title_b", "table"],
        init=[
            ("hand_free", ["robot"]),
            ("table", ["table"]),
            ("on_table", ["book_title_a", "table"]),
            ("on_table", ["book_title_b", "table"]),
        ],
        goal=[("on", ["book_title_a", "book_title_b"])],
    )
    first_problem = _problem(
        objects=["robot", "white_book", "pink_book", "table"],
        init=[
            ("hand_free", ["robot"]),
            ("table", ["table"]),
        ],
        goal=[("on", ["white_book", "pink_book"])],
    )
    review = _review(
        predicate="on",
        arguments=["book_title_b", "book_title_a"],
        references=["the white book", "the pink book"],
    )

    audit = detect_cross_pass_identity_conflicts(
        final_problem=final_problem,
        first_pass_problem=first_problem,
        goal_review=review,
    )

    assert audit.status == "CONFLICT"
    assert {
        (
            conflict.selected_object_id,
            tuple(conflict.first_pass_candidates),
        )
        for conflict in audit.conflicts
    } == {
        ("book_title_a", ("pink_book",)),
        ("book_title_b", ("white_book",)),
    }


def test_cross_pass_identity_is_clear_when_descriptive_ids_survive():
    problem = _problem(
        objects=["robot", "white_book", "pink_book", "table"],
        init=[
            ("hand_free", ["robot"]),
            ("table", ["table"]),
            ("on_table", ["white_book", "table"]),
            ("on_table", ["pink_book", "table"]),
        ],
        goal=[("on", ["white_book", "pink_book"])],
    )
    review = _review(
        predicate="on",
        arguments=["white_book", "pink_book"],
        references=["the white book", "the pink book"],
    )

    audit = detect_cross_pass_identity_conflicts(
        final_problem=problem,
        first_pass_problem=problem,
        goal_review=review,
    )

    assert audit.status == "CLEAR"
    assert audit.conflicts == []


def test_distinct_visual_references_cannot_share_one_selected_object():
    problem = _problem(
        objects=["robot", "book_title", "table"],
        init=[
            ("hand_free", ["robot"]),
            ("table", ["table"]),
            ("on_table", ["book_title", "table"]),
        ],
        goal=[("on", ["book_title", "book_title"])],
    )
    first_problem = _problem(
        objects=["robot", "white_book", "pink_book", "table"],
        init=[
            ("hand_free", ["robot"]),
            ("table", ["table"]),
        ],
        goal=[("on", ["white_book", "pink_book"])],
    )
    review = _review(
        predicate="on",
        arguments=["book_title", "book_title"],
        references=["the white book", "the pink book"],
    )

    audit = detect_cross_pass_identity_conflicts(
        final_problem=problem,
        first_pass_problem=first_problem,
        goal_review=review,
    )

    assert audit.status == "CONFLICT"
    assert any(
        conflict.code == "multiple_visual_references_share_selected_object"
        for conflict in audit.conflicts
    )


def test_compatible_visual_aliases_may_share_one_selected_object():
    problem = _problem(
        objects=["robot", "blue_cup_mug", "table"],
        init=[
            ("hand_free", ["robot"]),
            ("table", ["table"]),
            ("on_table", ["blue_cup_mug", "table"]),
        ],
        goal=[("on", ["blue_cup_mug", "blue_cup_mug"])],
    )
    first_problem = _problem(
        objects=["robot", "blue_cup", "blue_cup_mug", "table"],
        init=[
            ("hand_free", ["robot"]),
            ("table", ["table"]),
        ],
        goal=[("on", ["blue_cup", "blue_cup_mug"])],
    )
    review = _review(
        predicate="on",
        arguments=["blue_cup_mug", "blue_cup_mug"],
        references=["the blue cup", "the blue mug"],
    )

    audit = detect_cross_pass_identity_conflicts(
        final_problem=problem,
        first_pass_problem=first_problem,
        goal_review=review,
    )

    assert audit.status == "CLEAR"


def test_missing_first_pass_rejects_opaque_visual_identity():
    problem = _problem(
        objects=["robot", "object1", "table"],
        init=[
            ("hand_free", ["robot"]),
            ("table", ["table"]),
            ("on_table", ["object1", "table"]),
        ],
        goal=[("on_table", ["object1", "table"])],
    )
    review = _review(
        predicate="on_table",
        arguments=["object1", "table"],
        references=["the blue object", "the table"],
        bases=["visible_attribute", "symbolic_type"],
    )

    audit = detect_cross_pass_identity_conflicts(
        final_problem=problem,
        first_pass_problem=None,
        goal_review=review,
    )

    assert audit.status == "CONFLICT"
    assert {
        conflict.code for conflict in audit.conflicts
    } == {"first_pass_roster_missing_for_visual_reference"}


def test_missing_first_pass_allows_self_describing_visual_identity():
    problem = _problem(
        objects=["robot", "blue_object", "table"],
        init=[
            ("hand_free", ["robot"]),
            ("table", ["table"]),
            ("on_table", ["blue_object", "table"]),
        ],
        goal=[("on_table", ["blue_object", "table"])],
    )
    review = _review(
        predicate="on_table",
        arguments=["blue_object", "table"],
        references=["the blue object", "the table"],
        bases=["visible_attribute", "symbolic_type"],
    )

    audit = detect_cross_pass_identity_conflicts(
        final_problem=problem,
        first_pass_problem=None,
        goal_review=review,
    )

    assert audit.status == "NOT_PROVIDED"
    assert audit.conflicts == []


def test_opaque_visual_reference_without_roster_anchor_is_conflict():
    problem = _problem(
        objects=["robot", "book1", "book2", "table"],
        init=[
            ("hand_free", ["robot"]),
            ("table", ["table"]),
            ("on_table", ["book1", "table"]),
            ("on_table", ["book2", "table"]),
        ],
        goal=[("on", ["book1", "book2"])],
    )
    review = _review(
        predicate="on",
        arguments=["book1", "book2"],
        references=["the white book", "the pink book"],
    )

    audit = detect_cross_pass_identity_conflicts(
        final_problem=problem,
        first_pass_problem=problem,
        goal_review=review,
    )

    assert audit.status == "CONFLICT"
    assert {
        conflict.code for conflict in audit.conflicts
    } == {"visual_reference_has_no_cross_pass_anchor"}
