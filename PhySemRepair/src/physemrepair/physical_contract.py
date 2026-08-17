"""Domain-level physical semantics used by online diagnosis."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Literal, Optional, Union

from pydantic import Field, field_validator, model_validator

from physemrepair.models import StrictModel


class LocationRule(StrictModel):
    subject_argument: int
    target_argument: Optional[int]
    mode: Literal["direct_support", "inside", "held"]
    allowed_target_types: List[str] = Field(default_factory=list)

    @field_validator("subject_argument")
    @classmethod
    def validate_subject_argument(cls, value: int) -> int:
        if value < 0:
            raise ValueError("subject_argument must be non-negative")
        return value

    @field_validator("target_argument")
    @classmethod
    def validate_target_argument(cls, value: Optional[int]) -> Optional[int]:
        if value is not None and value < 0:
            raise ValueError("target_argument must be non-negative")
        return value

    @property
    def arity(self) -> int:
        """Exact grounded arity implied by the subject/target layout."""

        maximum = self.subject_argument
        if self.target_argument is not None:
            maximum = max(maximum, self.target_argument)
        return maximum + 1


class PhysicalSemanticContract(StrictModel):
    schema_version: Literal["unidomain-physical-semantic-contract-v1"]
    contract_id: str
    claim_scope: Literal["domain_level_diagnostic_rules_not_task_answers"]
    location_predicates: Dict[str, LocationRule]
    clear_predicate: str
    stackable_context_predicates: List[str]
    stack_bridge_predicate: str
    stack_root_predicate: str
    stackable_predicate: str
    stable_root_type_predicates: List[str]
    fixture_type_predicates: List[str]
    generic_stack_excluded_target_types: List[str]
    stack_action_names: List[str]
    unstack_action_names: List[str]

    @model_validator(mode="after")
    def validate_stack_contract(self) -> "PhysicalSemanticContract":
        bridge = self.location_predicates.get(self.stack_bridge_predicate)
        root = self.location_predicates.get(self.stack_root_predicate)
        if bridge is None or bridge.mode != "direct_support" or bridge.target_argument is None:
            raise ValueError("stack_bridge_predicate must be binary direct support")
        if root is None or root.mode != "direct_support" or root.target_argument is None:
            raise ValueError("stack_root_predicate must be binary direct support")
        if set(self.stackable_context_predicates) != {
            self.stack_bridge_predicate,
            self.stack_root_predicate,
        }:
            raise ValueError("stackable context must contain exactly bridge and root")
        if not set(self.stable_root_type_predicates).issubset(self.fixture_type_predicates):
            raise ValueError("Stable roots must also be fixture types")
        if not set(self.generic_stack_excluded_target_types).issubset(self.fixture_type_predicates):
            raise ValueError("Excluded stack targets must be fixture types")
        if not self.stack_action_names or not self.unstack_action_names:
            raise ValueError("Stack and unstack action names are required")
        if self.stackable_predicate in self.location_predicates:
            raise ValueError("stackable_predicate cannot be a location predicate")
        return self

    @property
    def known_type_predicates(self) -> set[str]:
        types = set(self.stable_root_type_predicates)
        types.update(self.fixture_type_predicates)
        for rule in self.location_predicates.values():
            types.update(rule.allowed_target_types)
        return types

    @property
    def generic_support_fallback_types(self) -> set[str]:
        """Stable roots lacking a fixture-specific direct-support predicate.

        A visible object may rest *on* an openable fixture even when the
        released domain only models containment for that fixture. In that
        case the generic support edge is the domain's only lossless encoding.
        This set is derived from predicate capabilities, never task IDs.
        """

        typed_direct_support = {
            target_type
            for rule in self.location_predicates.values()
            if (rule.mode == "direct_support" and rule.target_argument is not None)
            for target_type in rule.allowed_target_types
        }
        return set(self.stable_root_type_predicates).difference(typed_direct_support)


def load_physical_contract(
    path: Union[str, Path],
) -> PhysicalSemanticContract:
    resolved = Path(path).expanduser().resolve()
    return PhysicalSemanticContract.model_validate_json(resolved.read_text(encoding="utf-8"))


__all__ = [
    "LocationRule",
    "PhysicalSemanticContract",
    "load_physical_contract",
]
