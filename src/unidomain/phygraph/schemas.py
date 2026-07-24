"""Validated data contracts for the Oracle physical-scene graph.

The graph deliberately contains physical relations rather than PDDL location
predicates.  Domain-specific predicates are produced later by the observation
compiler.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Dict, List, Literal, Optional, Set

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

IDENTIFIER_PATTERN = re.compile(r"^[a-z][a-z0-9_-]*$")


class StrictModel(BaseModel):
    """Base model that rejects misspelled or unsupported fields."""

    model_config = ConfigDict(extra="forbid")


class EntityRole(str, Enum):
    """Domain-independent roles used by physical consistency rules."""

    MOVABLE = "movable"
    SURFACE = "surface"
    CONTAINER = "container"
    FIXTURE = "fixture"
    ROBOT = "robot"
    INTRINSIC_STACK_TARGET = "intrinsic_stack_target"
    STABLE_SUPPORT_ROOT = "stable_support_root"


class RelationKind(str, Enum):
    """Physical location relations supported by the Week-1 Oracle."""

    DIRECT_SUPPORT = "direct_support"
    INSIDE = "inside"
    HELD = "held"


class TruthValue(str, Enum):
    """Three-valued observation attached to a relation or property."""

    TRUE = "true"
    FALSE = "false"
    UNKNOWN = "unknown"


class Entity(StrictModel):
    """An object with a stable scene-local identifier."""

    id: str
    categories: List[str] = Field(default_factory=list)
    roles: List[EntityRole] = Field(default_factory=list)
    observed: bool = True
    inventory_provenance: str = "oracle_inventory"
    roles_complete: bool
    incoming_support_complete: bool

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid PDDL-compatible entity id: {value!r}")
        return value

    @field_validator("categories")
    @classmethod
    def validate_categories(cls, values: List[str]) -> List[str]:
        if len(values) != len(set(values)):
            raise ValueError("Entity categories must be unique")
        for value in values:
            if not IDENTIFIER_PATTERN.fullmatch(value):
                raise ValueError(f"Invalid category identifier: {value!r}")
        return values

    @field_validator("roles")
    @classmethod
    def validate_roles(cls, values: List[EntityRole]) -> List[EntityRole]:
        if len(values) != len(set(values)):
            raise ValueError("Entity roles must be unique")
        return values

    @field_validator("inventory_provenance")
    @classmethod
    def validate_inventory_provenance(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("inventory_provenance must be non-empty")
        return value

    @model_validator(mode="after")
    def validate_unobserved_provenance(self) -> "Entity":
        if not self.observed and self.inventory_provenance == "oracle_inventory":
            raise ValueError(
                "An unobserved entity needs explicit inventory_provenance"
            )
        return self


class RelationObservation(StrictModel):
    """A physical relation candidate and its observed truth value."""

    kind: RelationKind
    subject: str
    target: str
    truth: TruthValue
    provenance: str = "oracle_visual"
    planning_relevant: bool = True

    @field_validator("subject", "target")
    @classmethod
    def validate_entity_reference(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid entity reference: {value!r}")
        return value

    @field_validator("provenance")
    @classmethod
    def validate_provenance(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("provenance must be non-empty")
        return value


class PropertyObservation(StrictModel):
    """A non-spatial, domain-level property such as ``is_open``."""

    predicate: str
    arguments: List[str]
    truth: TruthValue
    provenance: str

    @field_validator("predicate")
    @classmethod
    def validate_predicate(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid predicate identifier: {value!r}")
        return value

    @field_validator("arguments")
    @classmethod
    def validate_arguments(cls, values: List[str]) -> List[str]:
        if not values:
            raise ValueError("A property observation must have at least one argument")
        for value in values:
            if not IDENTIFIER_PATTERN.fullmatch(value):
                raise ValueError(f"Invalid property argument: {value!r}")
        return values

    @field_validator("provenance")
    @classmethod
    def validate_provenance(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("provenance must be non-empty")
        return value


class OracleScene(StrictModel):
    """A complete Oracle input for one planning task."""

    schema_version: Literal["0.1"] = "0.1"
    scene_id: str
    source_task: Optional[str] = None
    image: Optional[str] = None
    instruction: Optional[str] = None
    observation_scope: Literal["oracle_fused", "image_only", "synthetic"] = "oracle_fused"
    held_candidates_complete: bool
    hand_state_provenance: str
    entities: List[Entity]
    relations: List[RelationObservation]
    properties: List[PropertyObservation] = Field(default_factory=list)
    goal: str

    @field_validator("scene_id")
    @classmethod
    def validate_scene_id(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("scene_id must be non-empty")
        return value

    @field_validator("goal")
    @classmethod
    def validate_goal_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("goal must be non-empty")
        return value

    @field_validator("hand_state_provenance")
    @classmethod
    def validate_hand_state_provenance(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("hand_state_provenance must be non-empty")
        return value

    @model_validator(mode="after")
    def validate_graph(self) -> "OracleScene":
        entity_by_id = {entity.id: entity for entity in self.entities}
        if len(entity_by_id) != len(self.entities):
            raise ValueError("Entity ids must be unique within a scene")

        relation_keys = set()
        truth_by_relation = {}
        true_location_by_subject: Dict[str, RelationObservation] = {}
        uncertain_location_subjects: Set[str] = set()
        held_by_robot: Dict[str, str] = {}

        for relation in self.relations:
            key = (relation.kind, relation.subject, relation.target, relation.truth)
            if key in relation_keys:
                raise ValueError(f"Duplicate relation observation: {key}")
            relation_keys.add(key)

            physical_key = (relation.kind, relation.subject, relation.target)
            previous_truth = truth_by_relation.get(physical_key)
            if previous_truth is not None and previous_truth != relation.truth:
                raise ValueError(
                    "The same relation candidate cannot have multiple truth values: "
                    f"{physical_key}"
                )
            truth_by_relation[physical_key] = relation.truth

            if relation.subject not in entity_by_id:
                raise ValueError(f"Unknown relation subject: {relation.subject}")
            if relation.target not in entity_by_id:
                raise ValueError(f"Unknown relation target: {relation.target}")
            if relation.subject == relation.target:
                raise ValueError("A physical relation cannot be self-referential")

            subject = entity_by_id[relation.subject]
            target = entity_by_id[relation.target]
            if (
                not relation.planning_relevant
                and relation.truth in {TruthValue.TRUE, TruthValue.UNKNOWN}
                and EntityRole.MOVABLE in subject.roles
            ):
                raise ValueError(
                    f"Movable subject {subject.id!r} cannot hide a true/unknown "
                    "location with planning_relevant=false"
                )
            if relation.kind == RelationKind.DIRECT_SUPPORT and EntityRole.SURFACE not in target.roles:
                raise ValueError(f"direct_support target {target.id!r} is not a surface")
            if relation.kind == RelationKind.INSIDE and EntityRole.CONTAINER not in target.roles:
                raise ValueError(f"inside target {target.id!r} is not a container")
            if relation.kind == RelationKind.HELD:
                if EntityRole.ROBOT not in target.roles:
                    raise ValueError(f"held target {target.id!r} is not a robot")
                if EntityRole.MOVABLE not in subject.roles:
                    raise ValueError(f"held subject {subject.id!r} is not movable")

            if relation.truth == TruthValue.TRUE:
                previous = true_location_by_subject.get(relation.subject)
                if previous is not None:
                    raise ValueError(
                        f"{relation.subject!r} has multiple true physical locations: "
                        f"{previous.kind.value}({previous.target}) and "
                        f"{relation.kind.value}({relation.target})"
                    )
                true_location_by_subject[relation.subject] = relation

                if relation.kind == RelationKind.HELD:
                    previous_subject = held_by_robot.get(relation.target)
                    if previous_subject is not None:
                        raise ValueError(
                            f"Robot {relation.target!r} holds both {previous_subject!r} "
                            f"and {relation.subject!r}"
                        )
                    held_by_robot[relation.target] = relation.subject
            elif relation.truth == TruthValue.UNKNOWN:
                uncertain_location_subjects.add(relation.subject)

        for subject in uncertain_location_subjects:
            if subject in true_location_by_subject:
                raise ValueError(
                    f"{subject!r} has a true location and an unknown location candidate"
                )

        for entity in self.entities:
            if EntityRole.MOVABLE not in entity.roles:
                continue
            if entity.id not in true_location_by_subject and entity.id not in uncertain_location_subjects:
                raise ValueError(
                    f"Movable entity {entity.id!r} needs one true location or at least "
                    "one unknown location candidate"
                )

        for prop in self.properties:
            unknown_arguments = set(prop.arguments) - set(entity_by_id)
            if unknown_arguments:
                raise ValueError(
                    f"Property {prop.predicate!r} references unknown entities: "
                    f"{sorted(unknown_arguments)}"
                )

        self._validate_acyclic_parent_graph(true_location_by_subject)
        return self

    @staticmethod
    def _validate_acyclic_parent_graph(
        true_location_by_subject: Dict[str, RelationObservation],
    ) -> None:
        parents = {
            subject: relation.target
            for subject, relation in true_location_by_subject.items()
            if relation.kind in {RelationKind.DIRECT_SUPPORT, RelationKind.INSIDE}
        }
        for start in parents:
            path = []
            current = start
            while current in parents:
                if current in path:
                    cycle_start = path.index(current)
                    cycle = path[cycle_start:] + [current]
                    raise ValueError(f"Cyclic physical parent graph: {' -> '.join(cycle)}")
                path.append(current)
                current = parents[current]


class RelationRule(StrictModel):
    """Map a physical relation to a grounded PDDL predicate."""

    target_category: str
    predicate: str
    arguments: List[Literal["subject", "target"]]
    subject_categories: List[str] = Field(default_factory=list)
    required_subject_roles: List[EntityRole] = Field(default_factory=list)
    forbidden_subject_roles: List[EntityRole] = Field(default_factory=list)

    @field_validator("arguments")
    @classmethod
    def validate_arguments(
        cls,
        values: List[Literal["subject", "target"]],
    ) -> List[Literal["subject", "target"]]:
        if len(values) != len(set(values)) or values.count("subject") != 1:
            raise ValueError(
                "A relation rule must contain subject exactly once and no duplicates"
            )
        return values


class GenericSupportRule(StrictModel):
    """Fallback for direct support on a movable object."""

    target_role: EntityRole = EntityRole.INTRINSIC_STACK_TARGET
    predicate: str = "on"
    arguments: List[Literal["subject", "target"]] = Field(
        default_factory=lambda: ["subject", "target"]
    )

    @field_validator("arguments")
    @classmethod
    def validate_arguments(
        cls,
        values: List[Literal["subject", "target"]],
    ) -> List[Literal["subject", "target"]]:
        if values != ["subject", "target"]:
            raise ValueError(
                "Generic stack support must map arguments as subject, target"
            )
        return values


class ClearRule(StrictModel):
    """Domain-level skill affordance used to derive ``clear``."""

    enabled: bool = True
    predicate: str = "clear"
    subject_role: EntityRole = EntityRole.MOVABLE
    maintain_action_invariant: bool = True
    exclusive_support_predicates: List[str] = Field(
        default_factory=lambda: ["on", "on_plate"]
    )

    @field_validator("exclusive_support_predicates")
    @classmethod
    def validate_exclusive_support_predicates(cls, values: List[str]) -> List[str]:
        if len(values) != len(set(values)):
            raise ValueError("Exclusive support predicates must be unique")
        for value in values:
            if not IDENTIFIER_PATTERN.fullmatch(value):
                raise ValueError(f"Invalid support predicate identifier: {value!r}")
        return values


class ActionGuard(StrictModel):
    """Add one static affordance precondition to an action parameter."""

    action: str
    parameter: str

    @field_validator("action")
    @classmethod
    def validate_action(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid action identifier: {value!r}")
        return value

    @field_validator("parameter")
    @classmethod
    def validate_parameter(cls, value: str) -> str:
        if not value.startswith("?") or not IDENTIFIER_PATTERN.fullmatch(value[1:]):
            raise ValueError(f"Invalid action parameter: {value!r}")
        return value


class StaticAffordanceRule(StrictModel):
    """Compile a physical capability role into a guarded static predicate."""

    predicate: str
    entity_role: EntityRole
    action_guards: List[ActionGuard] = Field(default_factory=list)

    @field_validator("predicate")
    @classmethod
    def validate_predicate(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid affordance predicate: {value!r}")
        return value


class StackContextGuard(StrictModel):
    """Require a stack target to have a modeled, dynamically valid support."""

    action: str = "stack"
    target_parameter: str = "?o2"
    root_role: EntityRole = EntityRole.STABLE_SUPPORT_ROOT
    root_predicate: str = "stable_support_root"
    bridge_role: EntityRole = EntityRole.INTRINSIC_STACK_TARGET
    bridge_predicate: str = "intrinsic_stack_target"
    context_predicate: str = "valid_stack_context"
    unary_base_location_predicates: List[str] = Field(default_factory=list)

    @field_validator(
        "action",
        "root_predicate",
        "bridge_predicate",
        "context_predicate",
    )
    @classmethod
    def validate_identifier(cls, value: str) -> str:
        if not IDENTIFIER_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid PDDL identifier: {value!r}")
        return value

    @field_validator("unary_base_location_predicates")
    @classmethod
    def validate_base_predicates(cls, values: List[str]) -> List[str]:
        if len(values) != len(set(values)):
            raise ValueError("Base location predicates must be unique")
        for value in values:
            if not IDENTIFIER_PATTERN.fullmatch(value):
                raise ValueError(f"Invalid base location predicate: {value!r}")
        return values

    @field_validator("target_parameter")
    @classmethod
    def validate_variable(cls, value: str) -> str:
        if not value.startswith("?") or not IDENTIFIER_PATTERN.fullmatch(value[1:]):
            raise ValueError(f"Invalid PDDL variable: {value!r}")
        return value


class ObservationSpec(StrictModel):
    """Executable, auditable mapping from physical state to domain predicates."""

    schema_version: Literal["0.1"] = "0.1"
    category_predicates: List[str]
    support_rules: List[RelationRule]
    containment_rules: List[RelationRule]
    generic_support_rule: GenericSupportRule = Field(default_factory=GenericSupportRule)
    holding_predicate: str = "holding"
    hand_free_predicate: str = "hand_free"
    clear_rule: ClearRule = Field(default_factory=ClearRule)
    static_affordances: List[StaticAffordanceRule] = Field(default_factory=list)
    stack_context_guards: List[StackContextGuard] = Field(default_factory=list)
    emit_explicit_negative_properties: bool = True

    @field_validator("category_predicates")
    @classmethod
    def validate_category_predicates(cls, values: List[str]) -> List[str]:
        if len(values) != len(set(values)):
            raise ValueError("Category predicates must be unique")
        for value in values:
            if not IDENTIFIER_PATTERN.fullmatch(value):
                raise ValueError(f"Invalid category predicate: {value!r}")
        return values


class ObservationTraceEntry(StrictModel):
    """One auditable compiler decision."""

    source: str
    truth: TruthValue
    atom: Optional[str]
    rule: str
    provenance: str
    emitted_to_init: bool


class DerivedGraph(StrictModel):
    """Relations derived from the true physical graph."""

    support_parent: Dict[str, str]
    support_ancestors: Dict[str, List[str]]
    top_free: List[str]
    top_free_truth: Dict[str, TruthValue]
    stack_accessible: List[str]
    stack_accessible_truth: Dict[str, TruthValue]


class CompiledOracleProblem(StrictModel):
    """Classical PDDL projection plus sidecar three-valued information."""

    scene_id: str
    objects: List[str]
    init: List[str]
    goal: str
    known_false: List[str]
    unknown: List[str]
    unmapped_true_relations: List[str]
    unmapped_unknown_relations: List[str]
    unmapped_planning_relevant: List[str]
    derived: DerivedGraph
    trace: List[ObservationTraceEntry]

    def as_problem(self):
        """Return the tuple expected by ``task_planner.planning``."""

        return self.objects, self.init, self.goal
