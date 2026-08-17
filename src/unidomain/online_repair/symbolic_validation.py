"""Exact closed-world validation for UniDomain STRIPS plans.

The graph and physical-invariant certificates deliberately project only the
physical relations relevant to online repair.  This module is the complementary
full symbolic certificate: it parses every operator in the supplied meta-domain,
grounds each selected action exactly, checks all positive and negative
preconditions, applies all add/delete effects, and finally checks every goal
literal (including non-physical predicates such as ``wiped``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

from pydantic import Field, model_validator

from unidomain.online_repair.schemas import (
    PlanStep,
    ProblemView,
    StrictModel,
)
from unidomain.online_repair.sexpr import SExpression, parse_all

GroundAtom = Tuple[str, Tuple[str, ...]]


class SymbolicValidationIssue(StrictModel):
    """One fail-closed reason produced by exact symbolic replay."""

    code: str
    step_index: Optional[int] = Field(default=None, ge=0)
    action: Optional[str] = None
    literals: List[str] = Field(default_factory=list)
    explanation: str


class SymbolicPlanValidation(StrictModel):
    """Persistable third certificate for runner plan acceptance."""

    schema_version: Literal[
        "unidomain-symbolic-plan-validation-v1"
    ] = "unidomain-symbolic-plan-validation-v1"
    valid: bool
    plan_step_count: int = Field(ge=0)
    executed_step_count: int = Field(ge=0)
    goal_checked: bool
    final_state_atom_count: int = Field(ge=0)
    issues: List[SymbolicValidationIssue]

    @model_validator(mode="after")
    def validate_consistency(self) -> "SymbolicPlanValidation":
        if self.valid == bool(self.issues):
            raise ValueError("valid must be true exactly when issues is empty")
        if self.executed_step_count > self.plan_step_count:
            raise ValueError("executed steps cannot exceed plan steps")
        if self.valid and (
            not self.goal_checked
            or self.executed_step_count != self.plan_step_count
        ):
            raise ValueError(
                "a valid symbolic certificate must execute the full plan and "
                "check the goal"
            )
        return self


@dataclass(frozen=True)
class _LiteralTemplate:
    predicate: str
    terms: Tuple[str, ...]
    negated: bool = False


@dataclass(frozen=True)
class _ActionSchema:
    name: str
    parameters: Tuple[str, ...]
    preconditions: Tuple[_LiteralTemplate, ...]
    effects: Tuple[_LiteralTemplate, ...]


def _literal_text(
    predicate: str,
    arguments: Sequence[str],
    *,
    negated: bool = False,
) -> str:
    atom = f"({predicate}"
    if arguments:
        atom += " " + " ".join(arguments)
    atom += ")"
    return f"(not {atom})" if negated else atom


def _flatten_literals(
    expression: SExpression,
    *,
    negated: bool = False,
) -> List[_LiteralTemplate]:
    if not isinstance(expression, list) or not expression:
        raise ValueError(f"expected a literal expression, received {expression!r}")
    head = expression[0]
    if head == "and":
        if negated:
            raise ValueError("negated conjunctions are unsupported")
        literals: List[_LiteralTemplate] = []
        for child in expression[1:]:
            literals.extend(_flatten_literals(child))
        return literals
    if head == "not":
        if len(expression) != 2:
            raise ValueError(f"malformed negation: {expression!r}")
        return _flatten_literals(expression[1], negated=not negated)
    if not all(isinstance(token, str) for token in expression):
        raise ValueError(f"nested expression is not a literal: {expression!r}")
    if not isinstance(head, str) or head.startswith(":"):
        raise ValueError(f"invalid predicate name: {head!r}")
    return [
        _LiteralTemplate(
            predicate=head,
            terms=tuple(expression[1:]),
            negated=negated,
        )
    ]


def _parse_predicate_arities(
    meta_domain: Mapping[str, object],
) -> Dict[str, int]:
    predicates = meta_domain.get("predicates")
    if not isinstance(predicates, dict):
        raise ValueError("meta-domain has no predicate dictionary")
    arities: Dict[str, int] = {}
    for declaration in predicates:
        if not isinstance(declaration, str):
            raise ValueError("predicate declarations must be strings")
        expressions = parse_all(declaration)
        if (
            len(expressions) != 1
            or not isinstance(expressions[0], list)
            or not expressions[0]
            or not all(isinstance(token, str) for token in expressions[0])
        ):
            raise ValueError(
                f"malformed predicate declaration: {declaration!r}"
            )
        predicate = expressions[0][0]
        parameters = expressions[0][1:]
        if any(not parameter.startswith("?") for parameter in parameters):
            raise ValueError(
                f"predicate parameters must be variables: {declaration!r}"
            )
        if len(parameters) != len(set(parameters)):
            raise ValueError(
                f"predicate parameters must be unique: {declaration!r}"
            )
        arity = len(parameters)
        previous = arities.get(predicate)
        if previous is not None and previous != arity:
            raise ValueError(
                f"predicate {predicate!r} has conflicting arities"
            )
        if previous is not None:
            raise ValueError(f"duplicate predicate declaration: {predicate}")
        arities[predicate] = arity
    return arities


def _validate_template(
    literal: _LiteralTemplate,
    *,
    predicate_arities: Mapping[str, int],
    parameters: Set[str],
    context: str,
) -> None:
    if literal.predicate == "=":
        if context == "effect":
            raise ValueError("equality cannot be used as an action effect")
        expected_arity = 2
    else:
        expected_arity = predicate_arities.get(literal.predicate)
        if expected_arity is None:
            raise ValueError(
                f"undefined predicate {literal.predicate!r} in {context}"
            )
    if len(literal.terms) != expected_arity:
        raise ValueError(
            f"predicate {literal.predicate!r} has arity "
            f"{len(literal.terms)}, expected {expected_arity}"
        )
    unbound = sorted(
        term
        for term in literal.terms
        if not term.startswith("?") or term not in parameters
    )
    if unbound:
        raise ValueError(
            f"{context} contains unbound or unsupported constants: {unbound}"
        )


def _parse_action_schema(
    *,
    action_name: str,
    action_text: str,
    predicate_arities: Mapping[str, int],
) -> _ActionSchema:
    expressions = parse_all(action_text)
    if len(expressions) != 1:
        raise ValueError(f"action {action_name!r} must have one definition")
    action = expressions[0]
    if (
        not isinstance(action, list)
        or len(action) < 2
        or action[0:2] != [":action", action_name]
    ):
        raise ValueError(
            f"operator key/header mismatch for action {action_name!r}"
        )

    def section(name: str) -> SExpression:
        indexes = [
            index for index, token in enumerate(action) if token == name
        ]
        if len(indexes) != 1 or indexes[0] + 1 >= len(action):
            raise ValueError(
                f"action {action_name!r} must define {name} exactly once"
            )
        return action[indexes[0] + 1]

    parameters_expression = section(":parameters")
    if (
        not isinstance(parameters_expression, list)
        or not all(
            isinstance(parameter, str)
            and parameter.startswith("?")
            and parameter != "?"
            for parameter in parameters_expression
        )
    ):
        raise ValueError(
            f"action {action_name!r} has unsupported parameters"
        )
    parameters = tuple(parameters_expression)
    if len(parameters) != len(set(parameters)):
        raise ValueError(
            f"action {action_name!r} has duplicate parameters"
        )

    preconditions = tuple(
        _flatten_literals(section(":precondition"))
    )
    effects = tuple(_flatten_literals(section(":effect")))
    parameter_set = set(parameters)
    for literal in preconditions:
        _validate_template(
            literal,
            predicate_arities=predicate_arities,
            parameters=parameter_set,
            context="precondition",
        )
    for literal in effects:
        _validate_template(
            literal,
            predicate_arities=predicate_arities,
            parameters=parameter_set,
            context="effect",
        )
    return _ActionSchema(
        name=action_name,
        parameters=parameters,
        preconditions=preconditions,
        effects=effects,
    )


def _compile_domain(
    meta_domain: Mapping[str, object],
) -> Tuple[Dict[str, int], Dict[str, _ActionSchema]]:
    predicate_arities = _parse_predicate_arities(meta_domain)
    operators = meta_domain.get("operators")
    if not isinstance(operators, dict):
        raise ValueError("meta-domain has no operator dictionary")
    actions: Dict[str, _ActionSchema] = {}
    for action_name, action_text in operators.items():
        if not isinstance(action_name, str) or not isinstance(action_text, str):
            raise ValueError("operator names and definitions must be strings")
        if action_name in actions:
            raise ValueError(f"duplicate action definition: {action_name}")
        actions[action_name] = _parse_action_schema(
            action_name=action_name,
            action_text=action_text,
            predicate_arities=predicate_arities,
        )
    return predicate_arities, actions


def _ground(
    literal: _LiteralTemplate,
    binding: Mapping[str, str],
) -> GroundAtom:
    return (
        literal.predicate,
        tuple(binding[term] for term in literal.terms),
    )


def _ground_satisfied(
    *,
    predicate: str,
    arguments: Tuple[str, ...],
    negated: bool,
    state: Set[GroundAtom],
) -> bool:
    if predicate == "=":
        positive = arguments[0] == arguments[1]
    else:
        positive = (predicate, arguments) in state
    return not positive if negated else positive


def _problem_issues(
    *,
    problem: ProblemView,
    predicate_arities: Mapping[str, int],
) -> List[SymbolicValidationIssue]:
    issues: List[SymbolicValidationIssue] = []
    objects = set(problem.objects)
    if len(objects) != len(problem.objects):
        issues.append(
            SymbolicValidationIssue(
                code="duplicate_problem_object",
                explanation="problem objects must be unique",
            )
        )
    positive_init: Set[GroundAtom] = set()
    negative_init: Set[GroundAtom] = set()
    for section_name, atoms in (
        ("initial state", problem.init),
        ("goal", problem.goal),
    ):
        for atom in atoms:
            expected_arity = (
                2
                if atom.predicate == "="
                else predicate_arities.get(atom.predicate)
            )
            if expected_arity is None:
                issues.append(
                    SymbolicValidationIssue(
                        code="undefined_problem_predicate",
                        literals=[atom.canonical()],
                        explanation=(
                            f"{section_name} uses undefined predicate "
                            f"{atom.predicate!r}"
                        ),
                    )
                )
                continue
            if len(atom.arguments) != expected_arity:
                issues.append(
                    SymbolicValidationIssue(
                        code="problem_predicate_arity_mismatch",
                        literals=[atom.canonical()],
                        explanation=(
                            f"{atom.predicate!r} has arity "
                            f"{len(atom.arguments)}, expected {expected_arity}"
                        ),
                    )
                )
                continue
            unknown = sorted(set(atom.arguments).difference(objects))
            if unknown:
                issues.append(
                    SymbolicValidationIssue(
                        code="unknown_problem_object",
                        literals=[atom.canonical()],
                        explanation=(
                            f"{section_name} references unknown objects: "
                            f"{unknown}"
                        ),
                    )
                )
                continue
            if section_name == "initial state" and atom.predicate != "=":
                key = (atom.predicate, tuple(atom.arguments))
                (negative_init if atom.negated else positive_init).add(key)
    contradictions = sorted(positive_init.intersection(negative_init))
    for predicate, arguments in contradictions:
        issues.append(
            SymbolicValidationIssue(
                code="contradictory_initial_literal",
                literals=[
                    _literal_text(predicate, arguments),
                    _literal_text(predicate, arguments, negated=True),
                ],
                explanation=(
                    "the initial state contains both a literal and its "
                    "explicit negation"
                ),
            )
        )
    return issues


def _invalid_result(
    *,
    plan_step_count: int,
    executed_step_count: int,
    goal_checked: bool,
    final_state_atom_count: int,
    issues: Iterable[SymbolicValidationIssue],
) -> SymbolicPlanValidation:
    return SymbolicPlanValidation(
        valid=False,
        plan_step_count=plan_step_count,
        executed_step_count=executed_step_count,
        goal_checked=goal_checked,
        final_state_atom_count=final_state_atom_count,
        issues=list(issues),
    )


def validate_symbolic_plan(
    *,
    meta_domain: Mapping[str, object],
    problem: ProblemView,
    plan: Sequence[PlanStep],
) -> SymbolicPlanValidation:
    """Replay a plan exactly under the supplied grounded STRIPS problem.

    The validator is intentionally fail-closed.  Unsupported or malformed
    domain constructs produce an invalid certificate rather than silently
    weakening the semantics.
    """

    plan_step_count = len(plan)
    try:
        predicate_arities, actions = _compile_domain(meta_domain)
    except (KeyError, TypeError, ValueError) as error:
        return _invalid_result(
            plan_step_count=plan_step_count,
            executed_step_count=0,
            goal_checked=False,
            final_state_atom_count=0,
            issues=[
                SymbolicValidationIssue(
                    code="domain_definition_invalid",
                    explanation=str(error),
                )
            ],
        )

    definition_issues = _problem_issues(
        problem=problem,
        predicate_arities=predicate_arities,
    )
    if definition_issues:
        return _invalid_result(
            plan_step_count=plan_step_count,
            executed_step_count=0,
            goal_checked=False,
            final_state_atom_count=0,
            issues=definition_issues,
        )

    objects = set(problem.objects)
    state: Set[GroundAtom] = {
        (atom.predicate, tuple(atom.arguments))
        for atom in problem.init
        if not atom.negated and atom.predicate != "="
    }
    executed_step_count = 0
    for step_index, step in enumerate(plan):
        schema = actions.get(step.action)
        if schema is None:
            return _invalid_result(
                plan_step_count=plan_step_count,
                executed_step_count=executed_step_count,
                goal_checked=False,
                final_state_atom_count=len(state),
                issues=[
                    SymbolicValidationIssue(
                        code="action_not_defined",
                        step_index=step_index,
                        action=step.canonical(),
                        explanation=(
                            f"action {step.action!r} is absent from the domain"
                        ),
                    )
                ],
            )
        if len(step.arguments) != len(schema.parameters):
            return _invalid_result(
                plan_step_count=plan_step_count,
                executed_step_count=executed_step_count,
                goal_checked=False,
                final_state_atom_count=len(state),
                issues=[
                    SymbolicValidationIssue(
                        code="action_arity_mismatch",
                        step_index=step_index,
                        action=step.canonical(),
                        explanation=(
                            f"{step.action!r} received {len(step.arguments)} "
                            f"arguments, expected {len(schema.parameters)}"
                        ),
                    )
                ],
            )
        unknown = sorted(set(step.arguments).difference(objects))
        if unknown:
            return _invalid_result(
                plan_step_count=plan_step_count,
                executed_step_count=executed_step_count,
                goal_checked=False,
                final_state_atom_count=len(state),
                issues=[
                    SymbolicValidationIssue(
                        code="unknown_action_object",
                        step_index=step_index,
                        action=step.canonical(),
                        explanation=(
                            f"action arguments reference unknown objects: {unknown}"
                        ),
                    )
                ],
            )

        binding = dict(zip(schema.parameters, step.arguments))
        failed_literals: List[str] = []
        failed_positive = False
        failed_negative = False
        for literal in schema.preconditions:
            predicate, arguments = _ground(literal, binding)
            if not _ground_satisfied(
                predicate=predicate,
                arguments=arguments,
                negated=literal.negated,
                state=state,
            ):
                failed_literals.append(
                    _literal_text(
                        predicate,
                        arguments,
                        negated=literal.negated,
                    )
                )
                failed_negative = failed_negative or literal.negated
                failed_positive = failed_positive or not literal.negated
        if failed_literals:
            if failed_positive and failed_negative:
                code = "unsatisfied_mixed_preconditions"
            elif failed_negative:
                code = "unsatisfied_negative_precondition"
            else:
                code = "unsatisfied_positive_precondition"
            return _invalid_result(
                plan_step_count=plan_step_count,
                executed_step_count=executed_step_count,
                goal_checked=False,
                final_state_atom_count=len(state),
                issues=[
                    SymbolicValidationIssue(
                        code=code,
                        step_index=step_index,
                        action=step.canonical(),
                        literals=failed_literals,
                        explanation=(
                            "one or more grounded action preconditions are "
                            "false in the exact current state"
                        ),
                    )
                ],
            )

        grounded_effects = [
            (literal, *_ground(literal, binding))
            for literal in schema.effects
        ]
        for literal, predicate, arguments in grounded_effects:
            if literal.negated:
                state.discard((predicate, arguments))
        for literal, predicate, arguments in grounded_effects:
            if not literal.negated:
                state.add((predicate, arguments))
        executed_step_count += 1

    unsatisfied_goals = [
        atom.canonical()
        for atom in problem.goal
        if not _ground_satisfied(
            predicate=atom.predicate,
            arguments=tuple(atom.arguments),
            negated=atom.negated,
            state=state,
        )
    ]
    if unsatisfied_goals:
        return _invalid_result(
            plan_step_count=plan_step_count,
            executed_step_count=executed_step_count,
            goal_checked=True,
            final_state_atom_count=len(state),
            issues=[
                SymbolicValidationIssue(
                    code="unsatisfied_goal",
                    literals=unsatisfied_goals,
                    explanation=(
                        "the exact final state does not satisfy every goal "
                        "literal"
                    ),
                )
            ],
        )
    return SymbolicPlanValidation(
        valid=True,
        plan_step_count=plan_step_count,
        executed_step_count=executed_step_count,
        goal_checked=True,
        final_state_atom_count=len(state),
        issues=[],
    )


__all__ = [
    "SymbolicPlanValidation",
    "SymbolicValidationIssue",
    "validate_symbolic_plan",
]
