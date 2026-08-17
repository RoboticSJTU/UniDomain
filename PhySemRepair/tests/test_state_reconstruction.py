from pathlib import Path

from physemrepair.models import (
    AddedFixture,
    ArgumentGroundingEvidence,
    Atom,
    DirectLocationDecision,
    EntityRosterEntry,
    GoalLiteralEvidence,
    GoalReviewInput,
    GoalStateReview,
    OrderedSupportChain,
    PhysicalReviewInput,
    PhysicalStateReview,
    PredicateDescriptor,
)
from physemrepair.pddl_parsing import parse_problem_text
from physemrepair.physical_contract import load_physical_contract
from physemrepair.state_reconstruction import (
    goal_review_validation_feedback,
    reconstruct_problem,
)
from physemrepair.structured_review import run_structured_stage

ROOT = Path(__file__).resolve().parent / "fixtures"
CONTRACT = load_physical_contract(ROOT / "data/physemrepair/physical_semantics.json")


PREDICATES = [
    PredicateDescriptor(name="table", arity=1, description="table type"),
    PredicateDescriptor(name="rack", arity=1, description="rack type"),
    PredicateDescriptor(name="plate", arity=1, description="plate type"),
    PredicateDescriptor(name="bowl", arity=1, description="bowl type"),
    PredicateDescriptor(name="drawer", arity=1, description="drawer type"),
    PredicateDescriptor(name="hand_free", arity=1, description="free hand"),
    PredicateDescriptor(name="clear", arity=1, description="clear stack top"),
    PredicateDescriptor(name="on", arity=2, description="direct support"),
    PredicateDescriptor(name="on_table", arity=2, description="directly on table"),
    PredicateDescriptor(name="on_rack", arity=2, description="directly on rack"),
    PredicateDescriptor(name="on_plate", arity=2, description="directly on plate"),
    PredicateDescriptor(name="on_floor", arity=1, description="directly on floor"),
    PredicateDescriptor(name="in_drawer", arity=2, description="inside drawer"),
]


def _physical_input(problem, subjects):
    represented = {
        atom.predicate
        for atom in problem.init
        if (not atom.negated and len(atom.arguments) == 1 and atom.predicate in CONTRACT.stable_root_type_predicates)
    }
    return PhysicalReviewInput(
        schema_version="unidomain-physical-review-input-v1",
        entity_roster=[EntityRosterEntry(object_id=object_id) for object_id in problem.objects],
        subjects_to_review=subjects,
        physical_parent_kinds=[
            "direct_support",
            "inside",
            "held",
            "floor_support",
        ],
        allowed_new_fixture_types=sorted(set(CONTRACT.stable_root_type_predicates) - represented),
    )


def _resolved_decision(subject, kind, target):
    return DirectLocationDecision(
        subject=subject,
        status="resolved",
        kind=kind,
        target=target,
        confidence=0.95,
        visible_evidence="The immediate support boundary is visible.",
    )


class _ReviewAgent:
    model = "fake-gpt-4.1"
    kwargs = {"temperature": 0.0}

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []

    def call(self, prompt, image_path_list=None, n=1):
        self.prompts.append(prompt)
        assert image_path_list is not None
        assert n == 1
        return self.responses.pop(0)


def test_complete_goal_is_rebuilt_instead_of_reversing_individual_atom():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 block1 block2 block3)
          (:init (table table1) (hand_free robot))
          (:goal
            (and
              (on block2 block1)
              (on block3 block2)
              (on_table block1 table1)))
        )
        """
    )
    goal = [
        Atom(predicate="on", arguments=["block1", "block2"]),
        Atom(predicate="on", arguments=["block2", "block3"]),
        Atom(predicate="on_table", arguments=["block3", "table1"]),
    ]
    review = GoalStateReview(
        schema_version="unidomain-goal-state-review-v1",
        status="resolved",
        confidence=0.98,
        goal=goal,
        evidence=[
            GoalLiteralEvidence(
                literal=atom,
                instruction_span="from top to bottom: 1, 2, 3",
                argument_groundings=[
                    ArgumentGroundingEvidence(
                        argument_index=index,
                        object_id=argument,
                        referring_expression=argument,
                        basis="instruction_identifier",
                        evidence="The instruction explicitly names this object.",
                    )
                    for index, argument in enumerate(atom.arguments)
                ],
            )
            for atom in goal
        ],
    )
    review_input = GoalReviewInput(
        schema_version="unidomain-goal-review-input-v1",
        instruction="Arrange from top to bottom: 1, 2, 3",
        entity_roster=[EntityRosterEntry(object_id=object_id) for object_id in problem.objects],
        allowed_goal_predicates=PREDICATES,
    )

    result = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        goal_input=review_input,
        goal_review=review,
    )

    assert result.status == "reconstructed"
    assert result.problem is not None
    assert [atom.canonical() for atom in result.problem.goal] == [
        "(on block1 block2)",
        "(on block2 block3)",
        "(on_table block3 table1)",
    ]
    assert result.change_log == ["replaced_complete_goal"]


def test_competing_table_and_rack_edges_are_reconstructed_as_one_parent():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 plate1)
          (:init
            (table table1)
            (rack rack1)
            (plate plate1)
            (hand_free robot)
            (on_table plate1 table1)
            (on_rack plate1 rack1)
            (clear plate1))
          (:goal (and (on_table plate1 table1)))
        )
        """
    )
    review_input = _physical_input(problem, ["plate1"])
    review = PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=[_resolved_decision("plate1", "direct_support", "rack1")],
    )

    result = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        physical_input=review_input,
        physical_review=review,
    )

    assert result.status == "reconstructed"
    assert result.problem is not None
    init = {atom.canonical() for atom in result.problem.init}
    assert "(on_rack plate1 rack1)" in init
    assert "(on_table plate1 table1)" not in init
    assert "(clear plate1)" not in init


def test_physical_review_preserves_unreviewed_fixture_clear_fact():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 book1)
          (:init
            (table table1)
            (rack rack1)
            (hand_free robot)
            (on_table book1 table1)
            (clear book1)
            (clear rack1))
          (:goal (and (on_table book1 table1)))
        )
        """
    )
    review_input = _physical_input(problem, ["book1"])
    review = PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=[_resolved_decision("book1", "direct_support", "table1")],
    )

    result = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        physical_input=review_input,
        physical_review=review,
    )

    assert result.problem is not None
    init = {atom.canonical() for atom in result.problem.init}
    assert "(clear rack1)" in init


def test_missing_visible_rack_can_be_added_without_oracle_inventory():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 book_white)
          (:init
            (table table1)
            (hand_free robot)
            (on_table book_white table1)
            (clear book_white))
          (:goal (and (on_table book_white table1)))
        )
        """
    )
    review_input = _physical_input(problem, ["book_white"])
    review = PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=[_resolved_decision("book_white", "direct_support", "rack1")],
        added_fixtures=[
            AddedFixture(
                object_id="rack1",
                type_predicate="rack",
                confidence=0.96,
                visible_evidence="A metal book rack directly supports the book.",
            )
        ],
    )

    result = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        physical_input=review_input,
        physical_review=review,
    )

    assert result.status == "reconstructed"
    assert result.problem is not None
    assert "rack1" in result.problem.objects
    init = {atom.canonical() for atom in result.problem.init}
    assert "(rack rack1)" in init
    assert "(on_rack book_white rack1)" in init
    assert "(on_table book_white table1)" not in init


def test_low_confidence_review_abstains_without_partial_problem():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 book_white)
          (:init
            (table table1)
            (rack rack1)
            (hand_free robot)
            (on_table book_white table1)
            (clear book_white))
          (:goal (and (on_table book_white table1)))
        )
        """
    )
    review_input = _physical_input(problem, ["book_white"])
    decision = _resolved_decision("book_white", "direct_support", "rack1")
    decision.confidence = 0.55
    review = PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=[decision],
    )

    result = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        physical_input=review_input,
        physical_review=review,
    )

    assert result.status == "abstained"
    assert result.problem is None
    assert any("below" in blocker for blocker in result.blockers)


def test_ordered_support_chain_rejects_reversed_direct_parent_decisions():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 block_red block_orange block_blue)
          (:init
            (table table1)
            (hand_free robot)
            (on_table block_blue table1)
            (on block_orange block_blue)
            (on block_red block_orange)
            (clear block_red))
          (:goal (and (on_table block_blue table1)))
        )
        """
    )
    review_input = _physical_input(
        problem,
        ["block_red", "block_orange", "block_blue"],
    )
    review = PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=[
            _resolved_decision(
                "block_red",
                "direct_support",
                "block_orange",
            ),
            _resolved_decision(
                "block_orange",
                "direct_support",
                "block_red",
            ),
            _resolved_decision(
                "block_blue",
                "direct_support",
                "block_orange",
            ),
        ],
        ordered_support_chains=[
            OrderedSupportChain(
                top_to_bottom=[
                    "block_red",
                    "block_orange",
                    "block_blue",
                ],
                root_kind="direct_support",
                root_target="table1",
                confidence=0.97,
                visible_evidence=("Visually top-to-bottom: red, orange, blue."),
            )
        ],
    )

    result = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        physical_input=review_input,
        physical_review=review,
    )

    assert result.status == "abstained"
    assert any("ordered support chain disagrees" in blocker for blocker in result.blockers)


def test_ordered_support_chain_accepts_canonical_top_to_bottom_edges():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 block_red block_orange block_blue)
          (:init
            (table table1)
            (hand_free robot)
            (on_table block_red table1)
            (on block_orange block_red)
            (on block_blue block_orange)
            (clear block_blue))
          (:goal (and (on_table block_blue table1)))
        )
        """
    )
    review_input = _physical_input(
        problem,
        ["block_red", "block_orange", "block_blue"],
    )
    review = PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=[
            _resolved_decision(
                "block_red",
                "direct_support",
                "block_orange",
            ),
            _resolved_decision(
                "block_orange",
                "direct_support",
                "block_blue",
            ),
            _resolved_decision(
                "block_blue",
                "direct_support",
                "table1",
            ),
        ],
        ordered_support_chains=[
            OrderedSupportChain(
                top_to_bottom=[
                    "block_red",
                    "block_orange",
                    "block_blue",
                ],
                root_kind="direct_support",
                root_target="table1",
                confidence=0.97,
                visible_evidence=("Visually top-to-bottom: red, orange, blue."),
            )
        ],
    )

    result = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        physical_input=review_input,
        physical_review=review,
    )

    assert result.status == "reconstructed"
    assert result.problem is not None
    assert {atom.canonical() for atom in result.problem.init}.issuperset(
        {
            "(on block_red block_orange)",
            "(on block_orange block_blue)",
            "(on_table block_blue table1)",
            "(clear block_red)",
        }
    )


def test_container_contents_are_not_forced_into_ordered_support_chains():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 bowl1 fruit_a fruit_b)
          (:init
            (table table1)
            (bowl bowl1)
            (hand_free robot)
            (on_table bowl1 table1)
            (on_table fruit_a table1)
            (on_table fruit_b table1))
          (:goal (and (on_table bowl1 table1)))
        )
        """
    )
    review_input = _physical_input(
        problem,
        ["fruit_a", "fruit_b", "bowl1"],
    )
    review = PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=[
            _resolved_decision("fruit_a", "inside", "bowl1"),
            _resolved_decision("fruit_b", "inside", "bowl1"),
            _resolved_decision("bowl1", "direct_support", "table1"),
        ],
        # This is a common redundant VLM serialization: its decisions are
        # correct, but it also writes containment as if it were a stack.
        ordered_support_chains=[
            OrderedSupportChain(
                top_to_bottom=["fruit_a", "bowl1"],
                root_kind="direct_support",
                root_target="table1",
                confidence=0.95,
                visible_evidence="fruit_a is visibly contained by bowl1.",
            ),
            OrderedSupportChain(
                top_to_bottom=["fruit_b", "bowl1"],
                root_kind="direct_support",
                root_target="table1",
                confidence=0.95,
                visible_evidence="fruit_b is visibly contained by bowl1.",
            ),
        ],
    )

    result = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=[
            *PREDICATES,
            PredicateDescriptor(
                name="in_bowl",
                arity=2,
                description="inside bowl",
            ),
        ],
        physical_input=review_input,
        physical_review=review,
    )

    assert result.status == "reconstructed"
    assert result.problem is not None
    init = {atom.canonical() for atom in result.problem.init}
    assert "(in_bowl fruit_a bowl1)" in init
    assert "(in_bowl fruit_b bowl1)" in init
    assert "(on_table bowl1 table1)" in init


def test_clear_is_derived_for_unreviewed_goal_mover_in_causal_slice():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 plate1 book1)
          (:init
            (table table1)
            (rack rack1)
            (plate plate1)
            (hand_free robot)
            (on_table plate1 table1)
            (on_table book1 table1))
          (:goal (and (on_rack book1 rack1)))
        )
        """
    )
    review_input = _physical_input(problem, ["plate1"])
    review = PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=[
            _resolved_decision("plate1", "direct_support", "rack1"),
        ],
    )

    result = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        physical_input=review_input,
        physical_review=review,
    )

    assert result.status == "reconstructed"
    assert result.problem is not None
    init = {atom.canonical() for atom in result.problem.init}
    assert "(clear book1)" in init
    assert "(clear rack1)" not in init
    assert "(on_table book1 table1)" in init
    assert "(on_rack plate1 rack1)" in init


def test_same_type_fixture_support_outside_stack_affordance_abstains():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 plate_red plate_orange)
          (:init
            (table table1)
            (rack rack1)
            (plate plate_red)
            (plate plate_orange)
            (hand_free robot)
            (on_rack plate_red rack1)
            (on_rack plate_orange rack1))
          (:goal (and (on_table plate_red table1)))
        )
        """
    )
    review_input = _physical_input(
        problem,
        ["plate_red", "plate_orange"],
    )
    review = PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=[
            _resolved_decision(
                "plate_red",
                "direct_support",
                "plate_orange",
            ),
            _resolved_decision(
                "plate_orange",
                "direct_support",
                "rack1",
            ),
        ],
        ordered_support_chains=[
            OrderedSupportChain(
                top_to_bottom=["plate_red", "plate_orange"],
                root_kind="direct_support",
                root_target="rack1",
                confidence=0.95,
                visible_evidence=("The reviewer claims a vertical plate stack."),
            )
        ],
    )

    result = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        physical_input=review_input,
        physical_review=review,
    )

    assert result.status == "abstained"
    assert any("same-type fixture support is outside" in blocker for blocker in result.blockers)


def test_joint_review_does_not_blame_goal_for_pending_physical_conflict():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 book1)
          (:init
            (table table1)
            (rack rack1)
            (hand_free robot)
            (on_table book1 table1)
            (on_rack book1 rack1))
          (:goal (and (on_table book1 table1)))
        )
        """
    )
    goal_atom = Atom(
        predicate="on_table",
        arguments=["book1", "table1"],
    )
    goal_input = GoalReviewInput(
        schema_version="unidomain-goal-review-input-v1",
        instruction="Put the book on the table.",
        entity_roster=[EntityRosterEntry(object_id=object_id) for object_id in problem.objects],
        allowed_goal_predicates=PREDICATES,
    )
    goal_review = GoalStateReview(
        schema_version="unidomain-goal-state-review-v1",
        status="resolved",
        confidence=0.96,
        goal=[goal_atom],
        evidence=[
            GoalLiteralEvidence(
                literal=goal_atom,
                instruction_span="Put the book on the table.",
                argument_groundings=[
                    ArgumentGroundingEvidence(
                        argument_index=index,
                        object_id=object_id,
                        referring_expression=object_id,
                        basis="instruction_identifier",
                        evidence="The instruction uniquely grounds this argument.",
                    )
                    for index, object_id in enumerate(goal_atom.arguments)
                ],
            )
        ],
    )

    feedback = goal_review_validation_feedback(
        problem=problem,
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        goal_input=goal_input,
        goal_review=goal_review,
    )
    assert feedback == []

    premature_full_reconstruction = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        goal_input=goal_input,
        goal_review=goal_review,
    )
    assert premature_full_reconstruction.status == "abstained"
    assert any("multiple_operational_locations" in blocker for blocker in premature_full_reconstruction.blockers)

    physical_input = _physical_input(problem, ["book1"])
    physical_review = PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=[
            _resolved_decision(
                "book1",
                "direct_support",
                "rack1",
            )
        ],
    )
    joint_reconstruction = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        physical_input=physical_input,
        physical_review=physical_review,
        goal_input=goal_input,
        goal_review=goal_review,
    )
    assert joint_reconstruction.status == "reconstructed"


def test_reviewer_cannot_duplicate_an_existing_fixture_type():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 book_white)
          (:init
            (table table1)
            (rack rack1)
            (hand_free robot)
            (on_rack book_white rack1))
          (:goal (and (on_table book_white table1)))
        )
        """
    )
    review_input = _physical_input(problem, ["book_white"])
    review = PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=[
            _resolved_decision(
                "book_white",
                "direct_support",
                "rack_mint",
            )
        ],
        added_fixtures=[
            AddedFixture(
                object_id="rack_mint",
                type_predicate="rack",
                confidence=0.96,
                visible_evidence="A mint rack is visible.",
            )
        ],
    )

    result = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        physical_input=review_input,
        physical_review=review,
    )

    assert result.status == "abstained"
    assert any("already represented" in blocker for blocker in result.blockers)


def test_goal_evidence_span_accepts_capitalization_only_difference():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 book1)
          (:init (table table1) (hand_free robot))
          (:goal (and (on_table book1 table1)))
        )
        """
    )
    atom = Atom(predicate="on_table", arguments=["book1", "table1"])
    review_input = GoalReviewInput(
        schema_version="unidomain-goal-review-input-v1",
        instruction="Put the book on the table.",
        entity_roster=[EntityRosterEntry(object_id=object_id) for object_id in problem.objects],
        allowed_goal_predicates=PREDICATES,
    )
    review = GoalStateReview(
        schema_version="unidomain-goal-state-review-v1",
        status="resolved",
        confidence=0.95,
        goal=[atom],
        evidence=[
            GoalLiteralEvidence(
                literal=atom,
                instruction_span="put the book on the table.",
                argument_groundings=[
                    ArgumentGroundingEvidence(
                        argument_index=index,
                        object_id=argument,
                        referring_expression=argument,
                        basis="instruction_identifier",
                        evidence="Explicitly grounded by the instruction.",
                    )
                    for index, argument in enumerate(atom.arguments)
                ],
            )
        ],
    )

    result = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        goal_input=review_input,
        goal_review=review,
    )

    assert result.status == "unchanged"


def test_generic_goal_on_typed_plate_is_rejected():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot plate1 snack1)
          (:init (plate plate1) (hand_free robot))
          (:goal (and (on_plate snack1 plate1)))
        )
        """
    )
    atom = Atom(predicate="on", arguments=["snack1", "plate1"])
    review_input = GoalReviewInput(
        schema_version="unidomain-goal-review-input-v1",
        instruction="Put the snack on the plate.",
        entity_roster=[EntityRosterEntry(object_id=object_id) for object_id in problem.objects],
        allowed_goal_predicates=PREDICATES,
    )
    review = GoalStateReview(
        schema_version="unidomain-goal-state-review-v1",
        status="resolved",
        confidence=0.95,
        goal=[atom],
        evidence=[
            GoalLiteralEvidence(
                literal=atom,
                instruction_span="Put the snack on the plate.",
                argument_groundings=[
                    ArgumentGroundingEvidence(
                        argument_index=index,
                        object_id=argument,
                        referring_expression=argument,
                        basis="instruction_identifier",
                        evidence="Explicitly grounded by the instruction.",
                    )
                    for index, argument in enumerate(atom.arguments)
                ],
            )
        ],
    )

    result = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        goal_input=review_input,
        goal_review=review,
    )

    assert result.status == "abstained"
    assert any("generic goal support used for typed target" in blocker for blocker in result.blockers)


def test_stack_support_cannot_have_multiple_direct_children():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 block_a block_b block_c)
          (:init
            (table table1)
            (hand_free robot)
            (on_table block_a table1)
            (on_table block_b table1)
            (on_table block_c table1))
          (:goal (and (on_table block_a table1)))
        )
        """
    )
    review_input = _physical_input(
        problem,
        ["block_a", "block_b", "block_c"],
    )
    review = PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=[
            _resolved_decision("block_a", "direct_support", "block_c"),
            _resolved_decision("block_b", "direct_support", "block_c"),
            _resolved_decision("block_c", "direct_support", "table1"),
        ],
    )

    result = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        physical_input=review_input,
        physical_review=review,
    )

    assert result.status == "abstained"
    assert any("multiple direct children" in blocker for blocker in result.blockers)


def test_semantic_stage_retries_multi_child_physical_graph(tmp_path):
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot table1 block_a block_b block_c)
          (:init
            (table table1)
            (hand_free robot)
            (on_table block_a table1)
            (on_table block_b table1)
            (on_table block_c table1))
          (:goal (and (on_table block_a table1)))
        )
        """
    )
    review_input = _physical_input(
        problem,
        ["block_a", "block_b", "block_c"],
    )
    invalid = PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=[
            _resolved_decision("block_a", "direct_support", "block_c"),
            _resolved_decision("block_b", "direct_support", "block_c"),
            _resolved_decision("block_c", "direct_support", "table1"),
        ],
    )
    corrected = PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=[
            _resolved_decision("block_a", "direct_support", "block_b"),
            _resolved_decision("block_b", "direct_support", "block_c"),
            _resolved_decision("block_c", "direct_support", "table1"),
        ],
        ordered_support_chains=[
            OrderedSupportChain(
                top_to_bottom=["block_a", "block_b", "block_c"],
                root_kind="direct_support",
                root_target="table1",
                confidence=0.95,
                visible_evidence=("Visually top-to-bottom: block_a, block_b, block_c."),
            )
        ],
    )
    agent = _ReviewAgent([invalid.model_dump_json(), corrected.model_dump_json()])
    image = tmp_path / "scene.jpg"
    image.write_bytes(b"fake-image")

    def reconstruction_feedback(review):
        result = reconstruct_problem(
            problem=problem,
            plan=[],
            contract=CONTRACT,
            predicate_descriptors=PREDICATES,
            physical_input=review_input,
            physical_review=review,
        )
        return result.blockers

    stage = run_structured_stage(
        agent=agent,
        prompt="Reconstruct every direct physical parent.",
        inference_view=review_input,
        image_path=image,
        validator=PhysicalStateReview,
        stage_dir=tmp_path / "physical_review",
        max_attempts=3,
        semantic_validator=reconstruction_feedback,
    )

    assert stage.validated == corrected
    assert len(agent.prompts) == 2
    assert ("stack support has multiple direct children: block_c <- ['block_a', 'block_b']") in agent.prompts[1]


def test_clear_is_derived_for_stack_top_even_when_root_is_on_floor():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot block_top block_bottom)
          (:init
            (hand_free robot)
            (on_floor block_top)
            (on_floor block_bottom))
          (:goal (and (on block_top block_bottom)))
        )
        """
    )
    review_input = _physical_input(
        problem,
        ["block_top", "block_bottom"],
    )
    review = PhysicalStateReview(
        schema_version="unidomain-physical-state-review-v1",
        decisions=[
            _resolved_decision(
                "block_top",
                "direct_support",
                "block_bottom",
            ),
            _resolved_decision("block_bottom", "floor_support", None),
        ],
        ordered_support_chains=[
            OrderedSupportChain(
                top_to_bottom=["block_top", "block_bottom"],
                root_kind="floor_support",
                root_target=None,
                confidence=0.95,
                visible_evidence=("The top block visibly rests on the bottom block, which contacts the floor."),
            )
        ],
    )

    result = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        physical_input=review_input,
        physical_review=review,
    )

    assert result.status == "reconstructed"
    assert result.problem is not None
    init = {atom.canonical() for atom in result.problem.init}
    assert "(clear block_top)" in init
    assert "(clear block_bottom)" not in init


def test_explicit_top_to_bottom_list_is_compiled_deterministically():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects
            robot table1 bowl_orange bowl_yellow bowl_white bowl_green)
          (:init
            (table table1)
            (bowl bowl_orange)
            (bowl bowl_yellow)
            (bowl bowl_white)
            (bowl bowl_green)
            (hand_free robot))
          (:goal
            (and
              (on bowl_orange bowl_yellow)
              (on bowl_yellow bowl_white)
              (on bowl_white bowl_green)
              (on_table bowl_green table1)))
        )
        """
    )
    instruction = "Stack all bowls on the table (from top to bottom): orange, yellow, white, green."
    wrong_goal = [
        Atom(predicate="on_table", arguments=["bowl_orange", "table1"]),
        Atom(predicate="on", arguments=["bowl_yellow", "bowl_orange"]),
        Atom(predicate="on", arguments=["bowl_white", "bowl_yellow"]),
        Atom(predicate="on", arguments=["bowl_green", "bowl_white"]),
    ]
    aliases = {
        "bowl_orange": "orange",
        "bowl_yellow": "yellow",
        "bowl_white": "white",
        "bowl_green": "green",
        "table1": "table",
    }
    evidence = [
        GoalLiteralEvidence(
            literal=atom,
            instruction_span=instruction,
            argument_groundings=[
                ArgumentGroundingEvidence(
                    argument_index=index,
                    object_id=argument,
                    referring_expression=aliases[argument],
                    basis=("symbolic_type" if argument == "table1" else "visible_attribute"),
                    evidence="The referenced entity is uniquely grounded.",
                )
                for index, argument in enumerate(atom.arguments)
            ],
        )
        for atom in wrong_goal
    ]
    review = GoalStateReview(
        schema_version="unidomain-goal-state-review-v1",
        status="resolved",
        confidence=0.95,
        goal=wrong_goal,
        evidence=evidence,
    )
    review_input = GoalReviewInput(
        schema_version="unidomain-goal-review-input-v1",
        instruction=instruction,
        entity_roster=[EntityRosterEntry(object_id=object_id) for object_id in problem.objects],
        allowed_goal_predicates=PREDICATES,
    )

    result = reconstruct_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
        predicate_descriptors=PREDICATES,
        goal_input=review_input,
        goal_review=review,
    )

    assert result.status == "unchanged"
    assert result.problem is not None
    assert [atom.canonical() for atom in result.problem.goal] == [
        "(on bowl_orange bowl_yellow)",
        "(on bowl_yellow bowl_white)",
        "(on bowl_white bowl_green)",
        "(on_table bowl_green table1)",
    ]
    assert "compiled_explicit_stack_order" in result.change_log
