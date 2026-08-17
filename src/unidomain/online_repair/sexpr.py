"""Small, strict S-expression reader for released PDDL problems and plans."""

from __future__ import annotations

import json
import re
from typing import List, Sequence, Tuple, Union

from unidomain.online_repair.schemas import Atom, PlanStep, ProblemView

SExpression = Union[str, List["SExpression"]]
_TOKEN_PATTERN = re.compile(r"\(|\)|[^\s()]+")


def _strip_comments(text: str) -> str:
    return "\n".join(line.split(";", 1)[0] for line in text.splitlines())


def _parse_one(tokens: Sequence[str], index: int) -> Tuple[SExpression, int]:
    if index >= len(tokens):
        raise ValueError("Unexpected end of S-expression")
    token = tokens[index]
    if token == ")":
        raise ValueError("Unexpected closing parenthesis")
    if token != "(":
        return token, index + 1

    result: List[SExpression] = []
    index += 1
    while True:
        if index >= len(tokens):
            raise ValueError("Unclosed S-expression")
        if tokens[index] == ")":
            return result, index + 1
        child, index = _parse_one(tokens, index)
        result.append(child)


def parse_all(text: str) -> List[SExpression]:
    tokens = [
        token.lower()
        for token in _TOKEN_PATTERN.findall(_strip_comments(text))
    ]
    expressions: List[SExpression] = []
    index = 0
    while index < len(tokens):
        expression, index = _parse_one(tokens, index)
        expressions.append(expression)
    return expressions


def _atom(expression: SExpression, *, negated: bool = False) -> Atom:
    if not isinstance(expression, list) or not expression:
        raise ValueError(f"Expected atom, received {expression!r}")
    if expression[0] == "not":
        if len(expression) != 2:
            raise ValueError("Malformed negated atom")
        return _atom(expression[1], negated=not negated)
    if not all(isinstance(token, str) for token in expression):
        raise ValueError(f"Nested expression is not an atom: {expression!r}")
    return Atom(
        predicate=expression[0],
        arguments=list(expression[1:]),
        negated=negated,
    )


def _flatten_goal(expression: SExpression) -> List[Atom]:
    if not isinstance(expression, list) or not expression:
        raise ValueError("Goal must be a non-empty S-expression")
    if expression[0] == "and":
        atoms: List[Atom] = []
        for child in expression[1:]:
            atoms.extend(_flatten_goal(child))
        return atoms
    return [_atom(expression)]


def parse_problem_text(text: str) -> ProblemView:
    expressions = parse_all(text)
    if len(expressions) != 1:
        raise ValueError("PDDL problem must contain exactly one top-level expression")
    root = expressions[0]
    if not isinstance(root, list) or not root or root[0] != "define":
        raise ValueError("PDDL problem must start with (define ...)")

    objects: List[str] = []
    init: List[Atom] = []
    goal: List[Atom] = []
    section_counts = {":objects": 0, ":init": 0, ":goal": 0}
    for section in root[1:]:
        if not isinstance(section, list) or not section:
            continue
        if section[0] == ":objects":
            section_counts[":objects"] += 1
            if not all(isinstance(token, str) for token in section[1:]):
                raise ValueError("Typed/nested object declarations are unsupported")
            tokens = list(section[1:])
            parsed_objects: List[str] = []
            index = 0
            while index < len(tokens):
                if tokens[index] == "-":
                    raise ValueError("Object type separator has no preceding object")
                group: List[str] = []
                while index < len(tokens) and tokens[index] != "-":
                    group.append(tokens[index])
                    index += 1
                parsed_objects.extend(group)
                if index < len(tokens):
                    if index + 1 >= len(tokens):
                        raise ValueError("Object type separator has no type name")
                    index += 2
            objects = parsed_objects
        elif section[0] == ":init":
            section_counts[":init"] += 1
            init = [_atom(expression) for expression in section[1:]]
        elif section[0] == ":goal":
            section_counts[":goal"] += 1
            if len(section) != 2:
                raise ValueError("Malformed :goal section")
            goal = _flatten_goal(section[1])
    duplicates = [
        section
        for section, count in section_counts.items()
        if count > 1
    ]
    if duplicates:
        raise ValueError(f"Duplicate PDDL problem section(s): {duplicates}")
    missing = [
        section
        for section, count in section_counts.items()
        if count == 0
    ]
    if missing:
        raise ValueError(f"Missing PDDL problem section(s): {missing}")
    if not objects or not goal:
        raise ValueError("PDDL problem is missing objects or goal")
    if len(objects) != len(set(objects)):
        raise ValueError("PDDL problem objects must be unique")
    return ProblemView(objects=objects, init=init, goal=goal)


def parse_problem_json_text(text: str) -> ProblemView:
    """Parse UniDomain's retained JSON problem representation strictly."""

    payload = json.loads(text)
    if not isinstance(payload, dict) or set(payload) != {
        "objects",
        "init",
        "goal",
    }:
        raise ValueError("Problem JSON must contain only objects, init, and goal")
    objects = payload["objects"]
    init = payload["init"]
    goal = payload["goal"]
    if (
        not isinstance(objects, list)
        or not objects
        or not all(isinstance(item, str) for item in objects)
        or len(objects) != len(set(objects))
    ):
        raise ValueError("Problem JSON objects must be unique strings")
    if not isinstance(init, list) or not all(
        isinstance(item, str) for item in init
    ):
        raise ValueError("Problem JSON init must be a list of atoms")
    if not isinstance(goal, str):
        raise ValueError("Problem JSON goal must be an S-expression string")

    init_atoms = []
    for literal in init:
        expressions = parse_all(literal)
        if len(expressions) != 1:
            raise ValueError(f"Initial literal is not one atom: {literal!r}")
        init_atoms.append(_atom(expressions[0]))
    goal_expressions = parse_all(goal)
    if len(goal_expressions) != 1:
        raise ValueError("Problem JSON goal must contain one expression")
    return ProblemView(
        objects=list(objects),
        init=init_atoms,
        goal=_flatten_goal(goal_expressions[0]),
    )


def parse_plan_text(text: str) -> List[PlanStep]:
    if "no solution" in text.lower():
        return []
    steps: List[PlanStep] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(";"):
            continue
        expressions = parse_all(stripped)
        if len(expressions) != 1:
            raise ValueError(f"Plan line is not one action: {line!r}")
        expression = expressions[0]
        if not isinstance(expression, list) or not expression or not all(
            isinstance(token, str) for token in expression
        ):
            raise ValueError(f"Malformed plan action: {line!r}")
        steps.append(
            PlanStep(action=expression[0], arguments=list(expression[1:]))
        )
    return steps


__all__ = [
    "parse_all",
    "parse_plan_text",
    "parse_problem_json_text",
    "parse_problem_text",
]
