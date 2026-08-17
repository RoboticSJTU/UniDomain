from pathlib import Path

from unidomain.online_repair.contract import load_physical_contract
from unidomain.online_repair.diagnosis import diagnose_problem
from unidomain.online_repair.sexpr import parse_plan_text, parse_problem_text

ROOT = Path(__file__).resolve().parents[2]
CONTRACT = load_physical_contract(
    ROOT / "data/online_repair/physical_semantic_contract_v1.json"
)


def _problem(init, goal):
    return parse_problem_text(
        f"""
        (define (problem p)
          (:domain d)
          (:objects robot table1 rack1 plate1 book_a book_b)
          (:init {' '.join(init)})
          (:goal {goal})
        )
        """
    )


def test_clear_on_rack_cannot_silently_enable_stack():
    problem = _problem(
        [
            "(table table1)",
            "(rack rack1)",
            "(on_rack book_a rack1)",
            "(on_rack book_b rack1)",
            "(clear book_b)",
        ],
        "(and (on book_a book_b))",
    )
    plan = parse_plan_text("(stack robot book_a book_b)")

    diagnosis = diagnose_problem(
        problem=problem,
        plan=plan,
        contract=CONTRACT,
    )

    assert "clear_outside_stack_context" in {
        issue.code for issue in diagnosis.issues
    }
    assert diagnosis.blocking_issue_count >= 1


def test_table_and_rack_assignments_trigger_competing_parent_review():
    problem = _problem(
        [
            "(table table1)",
            "(rack rack1)",
            "(plate plate1)",
            "(on_table plate1 table1)",
            "(on_rack plate1 rack1)",
        ],
        "(and (on_plate book_a plate1))",
    )

    diagnosis = diagnose_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
    )

    codes = {issue.code for issue in diagnosis.issues}
    assert "multiple_operational_locations" in codes


def test_same_anchor_modes_are_not_treated_as_competing_parents():
    problem = _problem(
        [
            "(bowl rack1)",
            "(in_bowl book_a rack1)",
            "(on book_a rack1)",
        ],
        "(and (on_table book_a table1))",
    )

    diagnosis = diagnose_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
    )

    codes = {issue.code for issue in diagnosis.issues}
    assert "same_anchor_multiple_modes" in codes
    assert "multiple_operational_locations" not in codes


def test_production_diagnosis_contains_no_benchmark_task_ids():
    source = (
        ROOT / "src/unidomain/online_repair/diagnosis.py"
    ).read_text(encoding="utf-8")

    assert "Desktop-16" not in source
    assert "Combination-16" not in source
    assert "week4_failure15" not in source
    assert "tasks.json" not in source


def test_negative_location_is_not_a_malformed_positive_observation():
    problem = _problem(
        [
            "(table table1)",
            "(not (on_table book_a table1))",
        ],
        "(and (on_table book_a table1))",
    )

    diagnosis = diagnose_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
    )

    assert "malformed_location_atom" not in {
        issue.code for issue in diagnosis.issues
    }


def test_location_arity_mismatch_is_blocking():
    problem = _problem(
        [
            "(table table1)",
            "(on_table book_a table1 rack1)",
        ],
        "(and (on_table book_a table1))",
    )

    diagnosis = diagnose_problem(
        problem=problem,
        plan=[],
        contract=CONTRACT,
    )

    assert "malformed_location_atom" in {
        issue.code for issue in diagnosis.issues
    }
