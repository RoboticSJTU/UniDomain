"""Strict data contracts for the Week-4 online-repair pipeline."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class StrictModel(BaseModel):
    """Forbid silent schema drift in persisted repair artifacts."""

    model_config = ConfigDict(extra="forbid")


class ArtifactReceipt(StrictModel):
    path: str
    sha256: str

    @field_validator("path")
    @classmethod
    def validate_path(cls, value: str) -> str:
        from pathlib import Path

        path = Path(value)
        if not value or path.is_absolute() or ".." in path.parts:
            raise ValueError("Artifact paths must be safe repository-relative paths")
        return path.as_posix()

    @field_validator("sha256")
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValueError("sha256 must be lowercase hexadecimal")
        return value


class FailureCohortManifest(StrictModel):
    schema_version: Literal["unidomain-online-repair-cohort-v1"]
    cohort_id: str
    claim_scope: Literal[
        "author_followup_identified_failures_not_task_ids_published_in_paper"
    ]
    paper_reported_total_tasks: int
    paper_reported_successes: int
    expected_failure_count: int
    expected_regression_count: int
    tasks_manifest: ArtifactReceipt
    meta_domain: ArtifactReceipt
    group_predicates: ArtifactReceipt
    selection_source: ArtifactReceipt
    released_result_root: str
    task_ids: List[str] = Field(min_length=1)

    @field_validator("released_result_root")
    @classmethod
    def validate_result_root(cls, value: str) -> str:
        from pathlib import Path

        path = Path(value)
        if not value or path.is_absolute() or ".." in path.parts:
            raise ValueError("released_result_root must be safe and repository-relative")
        return path.as_posix()

    @field_validator("task_ids")
    @classmethod
    def validate_task_ids(cls, value: List[str]) -> List[str]:
        if len(value) != len(set(value)):
            raise ValueError("task_ids must be unique")
        return value


class Atom(StrictModel):
    predicate: str
    arguments: List[str] = Field(default_factory=list)
    negated: bool = False

    @property
    def subject(self) -> Optional[str]:
        return self.arguments[0] if self.arguments else None

    def canonical(self) -> str:
        expression = f"({self.predicate}"
        if self.arguments:
            expression += " " + " ".join(self.arguments)
        expression += ")"
        return f"(not {expression})" if self.negated else expression


class ProblemView(StrictModel):
    objects: List[str]
    init: List[Atom]
    goal: List[Atom]


class PlanStep(StrictModel):
    action: str
    arguments: List[str] = Field(default_factory=list)

    def canonical(self) -> str:
        expression = f"({self.action}"
        if self.arguments:
            expression += " " + " ".join(self.arguments)
        return expression + ")"


class DiagnosticIssue(StrictModel):
    code: str
    severity: Literal["review", "blocking"]
    subjects: List[str] = Field(default_factory=list)
    evidence: List[str] = Field(default_factory=list)
    explanation: str


class RepairQuery(StrictModel):
    kind: Literal[
        "goal_instruction_review",
        "direct_physical_relation_review",
    ]
    subjects: List[str] = Field(default_factory=list)
    question: str
    required_evidence: List[str] = Field(default_factory=list)


class ProblemDiagnosis(StrictModel):
    schema_version: Literal["unidomain-problem-diagnosis-v1"]
    physical_issue_count: int
    blocking_issue_count: int
    issues: List[DiagnosticIssue]
    queries: List[RepairQuery]


class TaskArtifactAudit(StrictModel):
    task_id: str
    instruction: str
    artifacts: Dict[str, ArtifactReceipt]
    released_plan_steps: int
    diagnosis: ProblemDiagnosis


class CohortAuditSummary(StrictModel):
    task_count: int
    regression_task_count: int
    released_nonempty_plan_count: int
    tasks_with_symbolic_issues: int
    tasks_with_blocking_issues: int
    goal_review_query_count: int
    issue_counts: Dict[str, int]


class ReleasedCohortAudit(StrictModel):
    schema_version: Literal["unidomain-released-failure-audit-v1"]
    cohort_id: str
    cohort_manifest: ArtifactReceipt
    physical_contract: ArtifactReceipt
    code_receipts: List[ArtifactReceipt]
    summary: CohortAuditSummary
    tasks: List[TaskArtifactAudit]


class EntityRosterEntry(StrictModel):
    """One symbolic object exposed to a reviewer without spatial assertions."""

    object_id: str
    type_predicates: List[str] = Field(default_factory=list)


class PredicateDescriptor(StrictModel):
    """A grounded-output predicate and its argument contract."""

    name: str
    arity: int = Field(ge=0)
    description: str


class GoalReviewInput(StrictModel):
    """Task-ID-free input for independent instruction-to-goal grounding."""

    schema_version: Literal["unidomain-goal-review-input-v1"]
    instruction: str
    entity_roster: List[EntityRosterEntry]
    allowed_goal_predicates: List[PredicateDescriptor]


class PhysicalReviewInput(StrictModel):
    """Image-only input for reconstructing current direct physical parents."""

    schema_version: Literal["unidomain-physical-review-input-v1"]
    entity_roster: List[EntityRosterEntry]
    subjects_to_review: List[str] = Field(min_length=1)
    physical_parent_kinds: List[
        Literal["direct_support", "inside", "held", "floor_support"]
    ]
    allowed_new_fixture_types: List[str]

    @model_validator(mode="after")
    def validate_subjects(self) -> "PhysicalReviewInput":
        roster_ids = {entry.object_id for entry in self.entity_roster}
        if len(roster_ids) != len(self.entity_roster):
            raise ValueError("entity_roster object IDs must be unique")
        if len(self.subjects_to_review) != len(set(self.subjects_to_review)):
            raise ValueError("subjects_to_review must be unique")
        unknown = set(self.subjects_to_review).difference(roster_ids)
        if unknown:
            raise ValueError(f"Unknown review subjects: {sorted(unknown)}")
        return self


class ArgumentGroundingEvidence(StrictModel):
    argument_index: int = Field(ge=0)
    object_id: str
    referring_expression: str
    basis: Literal[
        "instruction_identifier",
        "visible_attribute",
        "symbolic_type",
        "scene_reference",
    ]
    evidence: str


class GoalLiteralEvidence(StrictModel):
    """Observable language/image evidence for one complete goal literal."""

    literal: Atom
    instruction_span: str
    argument_groundings: List[ArgumentGroundingEvidence]

    @model_validator(mode="after")
    def validate_argument_groundings(self) -> "GoalLiteralEvidence":
        indexes = [
            grounding.argument_index for grounding in self.argument_groundings
        ]
        expected = list(range(len(self.literal.arguments)))
        if sorted(indexes) != expected or len(indexes) != len(set(indexes)):
            raise ValueError(
                "argument_groundings must cover every literal argument exactly once"
            )
        for grounding in self.argument_groundings:
            if (
                grounding.object_id
                != self.literal.arguments[grounding.argument_index]
            ):
                raise ValueError(
                    "argument grounding object disagrees with the literal"
                )
        return self


class GoalStateReview(StrictModel):
    """Independent full-goal reconstruction; never an atom-level patch."""

    schema_version: Literal["unidomain-goal-state-review-v1"]
    status: Literal["resolved", "ambiguous"]
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    goal: List[Atom] = Field(default_factory=list)
    evidence: List[GoalLiteralEvidence] = Field(default_factory=list)
    ambiguity_reasons: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_status(self) -> "GoalStateReview":
        if self.status == "resolved":
            if not self.goal:
                raise ValueError("A resolved goal review must contain the full goal")
            if self.ambiguity_reasons:
                raise ValueError("A resolved goal review cannot contain ambiguity reasons")
            if len(self.evidence) != len(self.goal):
                raise ValueError("Every resolved goal literal needs one evidence row")
            if [
                item.literal.canonical() for item in self.evidence
            ] != [atom.canonical() for atom in self.goal]:
                raise ValueError("Goal evidence must align with goal literal order")
        else:
            if not self.ambiguity_reasons:
                raise ValueError("An ambiguous goal review needs a reason")
            if len(self.evidence) != len(self.goal):
                raise ValueError(
                    "Every retained partial goal literal needs one evidence row"
                )
            if [
                item.literal.canonical() for item in self.evidence
            ] != [atom.canonical() for atom in self.goal]:
                raise ValueError(
                    "Partial goal evidence must align with literal order"
                )
        return self


class LocationAlternative(StrictModel):
    kind: Literal["direct_support", "inside", "held", "floor_support"]
    target: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    visible_evidence: str

    @model_validator(mode="after")
    def validate_target(self) -> "LocationAlternative":
        target_required = self.kind != "floor_support"
        if target_required != (self.target is not None):
            raise ValueError("Only floor_support alternatives omit a parent")
        if self.target in {
            "direct_support",
            "inside",
            "held",
            "floor_support",
        }:
            raise ValueError(
                "A physical-parent kind label cannot be used as a target ID"
            )
        return self


class DirectLocationDecision(StrictModel):
    """One complete direct-parent decision for a requested source entity."""

    subject: str
    status: Literal["resolved", "ambiguous", "not_visible"]
    kind: Optional[
        Literal["direct_support", "inside", "held", "floor_support"]
    ] = None
    target: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    visible_evidence: str
    alternatives: List[LocationAlternative] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_status(self) -> "DirectLocationDecision":
        if self.status == "resolved" and self.kind is None:
            raise ValueError("A resolved location needs a physical parent kind")
        if self.status != "resolved" and (
            self.kind is not None or self.target is not None
        ):
            raise ValueError("An unresolved location cannot select a parent")
        if self.status == "ambiguous" and not self.alternatives:
            raise ValueError("An ambiguous location needs alternatives")
        if self.status == "resolved":
            target_required = self.kind != "floor_support"
            if target_required != (self.target is not None):
                raise ValueError(
                    "Only floor_support omits a direct physical parent"
                )
            if self.target in {
                "direct_support",
                "inside",
                "held",
                "floor_support",
            }:
                raise ValueError(
                    "A physical-parent kind label cannot be used as a target ID"
                )
        return self


class AddedFixture(StrictModel):
    """A high-confidence fixed support visibly present but absent from the roster."""

    object_id: str
    type_predicate: str
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    visible_evidence: str


class OrderedSupportChain(StrictModel):
    """A visually read support path, listed in canonical top-to-bottom order."""

    top_to_bottom: List[str] = Field(min_length=2)
    root_kind: Literal["direct_support", "floor_support"]
    root_target: Optional[str] = None
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    visible_evidence: str

    @model_validator(mode="after")
    def validate_chain(self) -> "OrderedSupportChain":
        if len(self.top_to_bottom) != len(set(self.top_to_bottom)):
            raise ValueError("A support chain cannot repeat an object")
        target_required = self.root_kind == "direct_support"
        if target_required != (self.root_target is not None):
            raise ValueError(
                "Only a direct_support chain root names its lower support"
            )
        return self


class PhysicalStateReview(StrictModel):
    """Full direct-location reconstruction for every requested subject."""

    schema_version: Literal["unidomain-physical-state-review-v1"]
    decisions: List[DirectLocationDecision]
    added_fixtures: List[AddedFixture] = Field(default_factory=list)
    ordered_support_chains: List[OrderedSupportChain] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def validate_unique_ids(self) -> "PhysicalStateReview":
        subjects = [decision.subject for decision in self.decisions]
        if len(subjects) != len(set(subjects)):
            raise ValueError("Physical review subjects must be unique")
        fixture_ids = [fixture.object_id for fixture in self.added_fixtures]
        if len(fixture_ids) != len(set(fixture_ids)):
            raise ValueError("Added fixture IDs must be unique")
        return self


class ReconstructionResult(StrictModel):
    """Validated state reconstruction or an explicit abstention."""

    schema_version: Literal["unidomain-reconstruction-result-v1"]
    status: Literal["reconstructed", "unchanged", "abstained"]
    problem: Optional[ProblemView] = None
    change_log: List[str] = Field(default_factory=list)
    blockers: List[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_status(self) -> "ReconstructionResult":
        if self.status == "abstained":
            if self.problem is not None or not self.blockers:
                raise ValueError("An abstention needs blockers and no projected problem")
        elif self.problem is None:
            raise ValueError("A non-abstained result needs a projected problem")
        return self


class PlanInvariantIssue(StrictModel):
    code: Literal[
        "move_support_with_direct_child",
        "stack_onto_occupied_support",
    ]
    step_index: int = Field(ge=0)
    action: str
    subjects: List[str]
    explanation: str


class PlanInvariantValidation(StrictModel):
    schema_version: Literal["unidomain-plan-invariant-validation-v1"]
    valid: bool
    checked_step_count: int = Field(ge=0)
    issues: List[PlanInvariantIssue]

    @model_validator(mode="after")
    def validate_consistency(self) -> "PlanInvariantValidation":
        if self.valid == bool(self.issues):
            raise ValueError("valid must be true exactly when issues is empty")
        return self


class EvaluationPhase(StrictModel):
    phase_id: Literal["failure15", "regression85"]
    order: int = Field(ge=1)
    task_ids: List[str]
    gate: str


class EvaluationBinding(StrictModel):
    """Receipt-bound inputs used to recompute a frozen selective gate."""

    schema_version: Literal["unidomain-evaluation-binding-v1"]
    task_id: str
    instruction: Optional[str] = None
    instruction_receipt: Optional[ArtifactReceipt] = None
    image: ArtifactReceipt
    released_problem: ArtifactReceipt
    released_plan: ArtifactReceipt
    first_pass_problem: Optional[ArtifactReceipt] = None
    physical_contract: ArtifactReceipt
    meta_domain: ArtifactReceipt

    @model_validator(mode="after")
    def validate_instruction_binding(self) -> "EvaluationBinding":
        bindings = (
            self.instruction is not None,
            self.instruction_receipt is not None,
        )
        if sum(bindings) != 1:
            raise ValueError(
                "Exactly one of instruction or instruction_receipt is required"
            )
        if self.instruction is not None and not self.instruction.strip():
            raise ValueError("Bound instruction cannot be empty")
        return self


class PreparedReviewTask(StrictModel):
    evaluation_task_id: str
    bundle_directory: str
    artifacts: Dict[str, ArtifactReceipt]


class PreparedFailureCohort(StrictModel):
    """External evaluation binding; never passed into either reviewer."""

    schema_version: Literal["unidomain-prepared-failure-cohort-v1"]
    cohort_id: str
    cohort_manifest: ArtifactReceipt
    physical_contract: ArtifactReceipt
    code_receipts: List[ArtifactReceipt]
    evaluation_phases: List[EvaluationPhase]
    prepared_tasks: List[PreparedReviewTask]

    @model_validator(mode="after")
    def validate_failure15_task_binding(self) -> "PreparedFailureCohort":
        failure_phases = [
            phase
            for phase in self.evaluation_phases
            if phase.phase_id == "failure15"
        ]
        if len(failure_phases) != 1:
            raise ValueError("Exactly one failure15 evaluation phase is required")
        failure_ids = failure_phases[0].task_ids
        if len(failure_ids) != len(set(failure_ids)):
            raise ValueError("failure15 task IDs must be unique")
        prepared_ids = [
            task.evaluation_task_id for task in self.prepared_tasks
        ]
        if prepared_ids != failure_ids:
            raise ValueError(
                "prepared_tasks must match failure15 task IDs one-to-one "
                "and in phase order"
            )
        bundle_directories = [
            task.bundle_directory for task in self.prepared_tasks
        ]
        if len(bundle_directories) != len(set(bundle_directories)):
            raise ValueError("Prepared bundle directories must be unique")
        return self
