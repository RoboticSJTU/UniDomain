import pytest

from unidomain.online_repair.sexpr import (
    parse_plan_text,
    parse_problem_json_text,
    parse_problem_text,
)


def test_problem_parser_preserves_negative_init_and_goal_direction():
    problem = parse_problem_text(
        """
        (define (problem p)
          (:domain d)
          (:objects robot drawer item table)
          (:init
            (drawer drawer)
            (not (is_open drawer))
            (in_drawer item drawer))
          (:goal (and (on_table item table)))
        )
        """
    )

    assert [atom.canonical() for atom in problem.init] == [
        "(drawer drawer)",
        "(not (is_open drawer))",
        "(in_drawer item drawer)",
    ]
    assert [atom.canonical() for atom in problem.goal] == [
        "(on_table item table)"
    ]


def test_plan_parser_rejects_unbalanced_action():
    with pytest.raises(ValueError, match="Unclosed"):
        parse_plan_text("(pick robot item")


def test_typed_objects_exclude_type_names_and_parser_is_case_insensitive():
    problem = parse_problem_text(
        """
        (DEFINE (problem p)
          (:domain d)
          (:objects A B - Block TABLE1 - Table)
          (:init (TABLE TABLE1))
          (:goal (and (ON_TABLE A TABLE1)))
        )
        """
    )

    assert problem.objects == ["a", "b", "table1"]
    assert problem.init[0].canonical() == "(table table1)"
    assert problem.goal[0].canonical() == "(on_table a table1)"


def test_duplicate_problem_section_is_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        parse_problem_text(
            """
            (define (problem p)
              (:domain d)
              (:objects a table1)
              (:init (table table1))
              (:init (clear a))
              (:goal (on_table a table1))
            )
            """
        )


def test_parse_retained_unidomain_problem_json():
    problem = parse_problem_json_text(
        """
        {
          "objects": ["robot", "table1", "block1"],
          "init": [
            "(table table1)",
            "(hand_free robot)",
            "(on_table block1 table1)"
          ],
          "goal": "(and (on_table block1 table1))"
        }
        """
    )

    assert problem.objects == ["robot", "table1", "block1"]
    assert [atom.canonical() for atom in problem.init] == [
        "(table table1)",
        "(hand_free robot)",
        "(on_table block1 table1)",
    ]
    assert [atom.canonical() for atom in problem.goal] == [
        "(on_table block1 table1)"
    ]
