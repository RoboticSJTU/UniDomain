"""Multi-source evidence routing without mutating visual schemas.

The visual request and certificate are semantic-hash-bound strict
models.  This module deliberately leaves those models unchanged and adds a
sidecar certificate over the complete claim set.  Declarative task language
may support an exact initial containment fact, while pixels and an independent
relation graph continue to support the claims that are genuinely visual.

Instruction evidence never edits a :class:`ProblemView`, never reads a task
identifier, never treats an imperative goal as an initial fact, and never
overrides a visual ``FAIL``.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Dict, List, Literal, Optional, Sequence, Set, Tuple

from pydantic import Field, field_validator, model_validator

from physemrepair.models import Atom, ProblemView, StrictModel
from physemrepair.physical_contract import PhysicalSemanticContract
from physemrepair.relation_fusion import (
    RelationReviewQualityContext,
    is_reviewable_weak_geometry_failure,
)
from physemrepair.visual_grounding_verifier import (
    VisualCertificateStatus,
    VisualClaimResult,
    VisualGroundingCertificate,
    VisualGroundingIssue,
    VisualGroundingPolicy,
    VisualGroundingRequest,
    not_applicable_visual_request,
)

EvidenceSource = Literal[
    "instruction_asserted",
    "visual_observed",
    "graph_derived",
    "vlm_reviewed",
    "unverified",
]
EvidenceVerdict = Literal["SUPPORTED", "CONTRADICTED", "UNVERIFIED"]
EvidenceScope = Literal[
    "direct_physical_relation",
    "pixel_entity_binding",
    "symbolic_entity_binding",
    "derived_fact",
]

_WORD = re.compile(r"[a-z]+|[0-9]+", flags=re.IGNORECASE)
_SENTENCE = re.compile(r"[^.;!?]+[.;!?]?")
_THERE_CONTAINMENT = re.compile(
    r"^\s*there\s+(?:is|are)\s+"
    r"(?P<subjects>.+?)\s+"
    r"(?P<preposition>in|inside)\s+"
    r"(?P<target>.+?)\s*$",
    flags=re.IGNORECASE,
)
_SIMPLE_CONTAINMENT = re.compile(
    r"^\s*(?P<subjects>.+?)\s+"
    r"(?:is|are)\s+"
    r"(?P<preposition>in|inside)\s+"
    r"(?P<target>.+?)\s*$",
    flags=re.IGNORECASE,
)
_IMPERATIVE_PREFIX = re.compile(
    r"^\s*(?:put|place|arrange|stack|fold|scrunch|push|wipe|"
    r"close|open|take|pick|move|slide|stir)\b",
    flags=re.IGNORECASE,
)
_STOPWORDS = {"a", "an", "the"}


def semantic_sha256(value: StrictModel) -> str:
    """Hash one strict model's canonical semantic JSON."""

    payload = json.dumps(
        value.model_dump(mode="json"),
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


class InstructionArgumentGrounding(StrictModel):
    """Exact symbolic grounding for one argument in a declarative fact."""

    argument_index: int = Field(ge=0, le=1)
    phrase: str = Field(min_length=1)
    object_id: str = Field(min_length=1)
    basis: Literal["symbolic_identifier_or_type_exact"]


class InstructionInitialFact(StrictModel):
    """One deterministically grounded, positive initial containment fact."""

    atom: Atom
    source_span: str = Field(min_length=1)
    argument_groundings: List[InstructionArgumentGrounding]

    @model_validator(mode="after")
    def validate_fact(self) -> "InstructionInitialFact":
        if self.atom.negated or len(self.atom.arguments) != 2:
            raise ValueError("instruction initial facts must be positive binary atoms")
        indexes = [grounding.argument_index for grounding in self.argument_groundings]
        if indexes != [0, 1]:
            raise ValueError("instruction fact needs ordered subject and target grounding")
        if any(grounding.object_id != self.atom.arguments[index] for index, grounding in enumerate(self.argument_groundings)):
            raise ValueError("argument grounding disagrees with fact atom")
        return self


class UnresolvedInstructionInitialSpan(StrictModel):
    """A declarative-looking span that the strict compiler abstained on."""

    source_span: str = Field(min_length=1)
    reason: str = Field(min_length=1)


class InstructionInitialCompilation(StrictModel):
    """Task-ID-free deterministic compilation of declarative initial facts."""

    schema_version: Literal["unidomain-instruction-initial-compilation-v1"]
    instruction: str
    instruction_sha256: str
    facts: List[InstructionInitialFact] = Field(default_factory=list)
    unresolved_spans: List[UnresolvedInstructionInitialSpan] = Field(default_factory=list)

    @field_validator("instruction_sha256")
    @classmethod
    def validate_instruction_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("instruction SHA256 must be lowercase hexadecimal")
        return value

    @model_validator(mode="after")
    def validate_instruction_binding(self) -> "InstructionInitialCompilation":
        if self.instruction_sha256 != text_sha256(self.instruction):
            raise ValueError("instruction compilation hash mismatch")
        atoms = [fact.atom.canonical() for fact in self.facts]
        if len(atoms) != len(set(atoms)):
            raise ValueError("instruction compilation facts must be unique")
        return self


class ClaimEvidenceRecord(StrictModel):
    """One auditable source record for a complete candidate claim."""

    source: EvidenceSource
    verdict: EvidenceVerdict
    evidence_scope: EvidenceScope
    source_span: Optional[str] = None
    artifact_semantic_sha256: Optional[str] = None
    derived_from_claim_ids: List[str] = Field(default_factory=list)
    explanation: str = Field(min_length=1)

    @field_validator("artifact_semantic_sha256")
    @classmethod
    def validate_optional_sha256(
        cls,
        value: Optional[str],
    ) -> Optional[str]:
        if value is not None and (len(value) != 64 or any(character not in "0123456789abcdef" for character in value)):
            raise ValueError("artifact SHA256 must be lowercase hexadecimal")
        return value

    @field_validator("derived_from_claim_ids")
    @classmethod
    def validate_unique_dependencies(cls, value: List[str]) -> List[str]:
        if len(value) != len(set(value)):
            raise ValueError("derived claim dependencies must be unique")
        return value

    @model_validator(mode="after")
    def validate_source_shape(self) -> "ClaimEvidenceRecord":
        if self.source == "graph_derived":
            if not self.derived_from_claim_ids:
                raise ValueError("graph-derived evidence requires explicit dependencies")
        elif self.derived_from_claim_ids:
            raise ValueError("only graph-derived evidence may list claim dependencies")
        if self.source == "instruction_asserted" and not self.source_span:
            raise ValueError("instruction evidence requires an exact span")
        return self


class InstructionEvidenceBinding(StrictModel):
    """Exact links from compiled facts to claims in one full visual request."""

    schema_version: Literal["unidomain-instruction-evidence-binding-v1"]
    full_request_semantic_sha256: str
    compilation_semantic_sha256: str
    supported_relation_claim_ids: List[str] = Field(default_factory=list)
    deferred_identity_claim_ids: List[str] = Field(default_factory=list)
    records: Dict[str, ClaimEvidenceRecord] = Field(default_factory=dict)

    @field_validator(
        "full_request_semantic_sha256",
        "compilation_semantic_sha256",
    )
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("semantic SHA256 must be lowercase hexadecimal")
        return value

    @model_validator(mode="after")
    def validate_claim_sets(self) -> "InstructionEvidenceBinding":
        supported = self.supported_relation_claim_ids
        deferred = self.deferred_identity_claim_ids
        if len(supported) != len(set(supported)):
            raise ValueError("supported relation claim IDs must be unique")
        if len(deferred) != len(set(deferred)):
            raise ValueError("deferred identity claim IDs must be unique")
        expected = set(supported).union(deferred)
        if set(self.records) != expected:
            raise ValueError("instruction records must exactly cover routed claim IDs")
        return self


class EvidenceProjection(StrictModel):
    """Audit of which full claims were discharged before relation review."""

    schema_version: Literal["unidomain-evidence-projection-v1"]
    full_request_semantic_sha256: str
    full_geometry_certificate_semantic_sha256: str
    visual_request_semantic_sha256: str
    visual_certificate_semantic_sha256: str
    discharged_claim_ids: List[str] = Field(default_factory=list)
    retained_claim_ids: List[str] = Field(default_factory=list)

    @field_validator(
        "full_request_semantic_sha256",
        "full_geometry_certificate_semantic_sha256",
        "visual_request_semantic_sha256",
        "visual_certificate_semantic_sha256",
    )
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("semantic SHA256 must be lowercase hexadecimal")
        return value

    @model_validator(mode="after")
    def validate_partition(self) -> "EvidenceProjection":
        if len(self.discharged_claim_ids) != len(set(self.discharged_claim_ids)):
            raise ValueError("discharged claim IDs must be unique")
        if len(self.retained_claim_ids) != len(set(self.retained_claim_ids)):
            raise ValueError("retained claim IDs must be unique")
        if set(self.discharged_claim_ids).intersection(self.retained_claim_ids):
            raise ValueError("discharged and retained claims must be disjoint")
        return self


class ClaimEvidenceDecision(StrictModel):
    """Final multi-source disposition for one full-request claim."""

    claim_id: str
    status: Literal["PASS", "FAIL", "UNKNOWN"]
    accepted_source: Optional[EvidenceSource] = None
    evidence_scope: EvidenceScope
    records: List[ClaimEvidenceRecord] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_decision(self) -> "ClaimEvidenceDecision":
        supported_sources = {record.source for record in self.records if record.verdict == "SUPPORTED"}
        contradicted = any(record.verdict == "CONTRADICTED" for record in self.records)
        if self.status == "PASS":
            if self.accepted_source is None or self.accepted_source not in supported_sources or contradicted:
                raise ValueError("PASS decision requires non-conflicting accepted evidence")
        elif self.accepted_source is not None:
            raise ValueError("non-PASS decision cannot accept an evidence source")
        if self.status == "FAIL" and not contradicted:
            raise ValueError("FAIL decision requires contradictory evidence")
        return self


class EvidenceGroundingCertificate(StrictModel):
    """Final sidecar certificate over instruction and visual modalities."""

    schema_version: Literal["unidomain-evidence-grounding-certificate-v1"]
    status: Literal["PASS", "FAIL", "UNKNOWN"]
    full_request_semantic_sha256: str
    full_geometry_certificate_semantic_sha256: str
    instruction_compilation_semantic_sha256: str
    instruction_binding_semantic_sha256: str
    visual_request_semantic_sha256: str
    visual_certificate_semantic_sha256: str
    relation_review_quality_semantic_sha256: Optional[str] = None
    claim_ids: List[str]
    decisions: List[ClaimEvidenceDecision]
    issues: List[VisualGroundingIssue] = Field(default_factory=list)

    @field_validator(
        "full_request_semantic_sha256",
        "full_geometry_certificate_semantic_sha256",
        "instruction_compilation_semantic_sha256",
        "instruction_binding_semantic_sha256",
        "visual_request_semantic_sha256",
        "visual_certificate_semantic_sha256",
    )
    @classmethod
    def validate_sha256(cls, value: str) -> str:
        if len(value) != 64 or any(character not in "0123456789abcdef" for character in value):
            raise ValueError("semantic SHA256 must be lowercase hexadecimal")
        return value

    @field_validator("relation_review_quality_semantic_sha256")
    @classmethod
    def validate_optional_sha256(
        cls,
        value: Optional[str],
    ) -> Optional[str]:
        if value is not None and (len(value) != 64 or any(character not in "0123456789abcdef" for character in value)):
            raise ValueError("semantic SHA256 must be lowercase hexadecimal")
        return value

    @model_validator(mode="after")
    def validate_certificate(self) -> "EvidenceGroundingCertificate":
        if len(self.claim_ids) != len(set(self.claim_ids)):
            raise ValueError("evidence certificate claim IDs must be unique")
        decision_ids = [decision.claim_id for decision in self.decisions]
        if decision_ids != self.claim_ids:
            raise ValueError("evidence decisions must follow the full request claim order")
        statuses = [decision.status for decision in self.decisions]
        verdicts = [issue.verdict for issue in self.issues]
        expected: Literal["PASS", "FAIL", "UNKNOWN"] = "PASS"
        if "FAIL" in statuses or "FAIL" in verdicts:
            expected = "FAIL"
        elif "UNKNOWN" in statuses or "UNKNOWN" in verdicts:
            expected = "UNKNOWN"
        if self.status != expected:
            raise ValueError(f"evidence certificate status must be {expected}")
        return self


def _tokens(value: str) -> List[str]:
    tokens = [token.casefold() for token in _WORD.findall(value)]
    return [token for token in tokens if token not in _STOPWORDS]


def _object_types(
    *,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> Dict[str, Set[str]]:
    result = {object_id: set() for object_id in problem.objects}
    for atom in problem.init:
        if (
            not atom.negated
            and len(atom.arguments) == 1
            and atom.arguments[0] in result
            and atom.predicate in contract.known_type_predicates
        ):
            result[atom.arguments[0]].add(atom.predicate)
    return result


def _ground_exact_phrase(
    *,
    phrase: str,
    problem: ProblemView,
    object_types: Dict[str, Set[str]],
) -> List[str]:
    phrase_tokens = set(_tokens(phrase))
    if not phrase_tokens:
        return []
    matches = []
    for object_id in problem.objects:
        features = set(_tokens(object_id))
        features.update(object_types.get(object_id, set()))
        if phrase_tokens.issubset(features):
            matches.append(object_id)
    return sorted(matches)


def _inside_predicate(
    *,
    target: str,
    object_types: Dict[str, Set[str]],
    contract: PhysicalSemanticContract,
) -> Optional[str]:
    target_types = object_types.get(target, set())
    candidates = [
        predicate
        for predicate, rule in contract.location_predicates.items()
        if (
            rule.mode == "inside"
            and rule.target_argument is not None
            and rule.allowed_target_types
            and target_types.intersection(rule.allowed_target_types)
        )
    ]
    return candidates[0] if len(candidates) == 1 else None


def _subject_phrases(value: str) -> List[str]:
    normalized = re.sub(r"\s*,\s*(?:and\s+)?", " and ", value.strip())
    return [part.strip() for part in re.split(r"\s+and\s+", normalized, flags=re.IGNORECASE) if part.strip()]


def compile_instruction_initial_facts(
    *,
    instruction: str,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> InstructionInitialCompilation:
    """Compile only explicit declarative containment sentences.

    No category-only fallback is allowed: every content token in a referring
    phrase must occur in the symbolic identifier or one of its trusted unary
    type predicates, and the match must be unique.
    """

    object_types = _object_types(problem=problem, contract=contract)
    facts: List[InstructionInitialFact] = []
    unresolved: List[UnresolvedInstructionInitialSpan] = []
    for sentence_match in _SENTENCE.finditer(instruction):
        source_span = sentence_match.group(0).strip().rstrip(".;!?").strip()
        if not source_span or _IMPERATIVE_PREFIX.match(source_span):
            continue
        match = _THERE_CONTAINMENT.match(source_span)
        if match is None:
            match = _SIMPLE_CONTAINMENT.match(source_span)
        if match is None:
            continue

        targets = _ground_exact_phrase(
            phrase=match.group("target"),
            problem=problem,
            object_types=object_types,
        )
        if len(targets) != 1:
            unresolved.append(
                UnresolvedInstructionInitialSpan(
                    source_span=source_span,
                    reason=(f"containment target is not uniquely grounded by exact symbolic features: {targets}"),
                )
            )
            continue
        target = targets[0]
        predicate = _inside_predicate(
            target=target,
            object_types=object_types,
            contract=contract,
        )
        if predicate is None:
            unresolved.append(
                UnresolvedInstructionInitialSpan(
                    source_span=source_span,
                    reason=(f"no unique inside predicate matches the grounded target {target!r}"),
                )
            )
            continue

        for subject_phrase in _subject_phrases(match.group("subjects")):
            subjects = _ground_exact_phrase(
                phrase=subject_phrase,
                problem=problem,
                object_types=object_types,
            )
            if len(subjects) != 1:
                unresolved.append(
                    UnresolvedInstructionInitialSpan(
                        source_span=source_span,
                        reason=(
                            f"containment subject {subject_phrase!r} is not "
                            "uniquely grounded by exact symbolic features: "
                            f"{subjects}"
                        ),
                    )
                )
                continue
            subject = subjects[0]
            facts.append(
                InstructionInitialFact(
                    atom=Atom(
                        predicate=predicate,
                        arguments=[subject, target],
                    ),
                    source_span=source_span,
                    argument_groundings=[
                        InstructionArgumentGrounding(
                            argument_index=0,
                            phrase=subject_phrase,
                            object_id=subject,
                            basis="symbolic_identifier_or_type_exact",
                        ),
                        InstructionArgumentGrounding(
                            argument_index=1,
                            phrase=match.group("target").strip(),
                            object_id=target,
                            basis="symbolic_identifier_or_type_exact",
                        ),
                    ],
                )
            )

    unique_facts: List[InstructionInitialFact] = []
    seen: Set[str] = set()
    for fact in facts:
        key = fact.atom.canonical()
        if key not in seen:
            unique_facts.append(fact)
            seen.add(key)
    return InstructionInitialCompilation(
        schema_version="unidomain-instruction-initial-compilation-v1",
        instruction=instruction,
        instruction_sha256=text_sha256(instruction),
        facts=unique_facts,
        unresolved_spans=unresolved,
    )


def _atom_key(atom: Atom) -> Tuple[str, Tuple[str, ...], bool]:
    return atom.predicate, tuple(atom.arguments), atom.negated


def bind_instruction_evidence(
    *,
    request: VisualGroundingRequest,
    compilation: InstructionInitialCompilation,
    problem: ProblemView,
    contract: PhysicalSemanticContract,
) -> InstructionEvidenceBinding:
    """Bind exact compiled initial facts to request claims without editing init."""

    init_keys = {_atom_key(atom) for atom in problem.init}
    location_by_subject: Dict[str, List[Atom]] = {}
    for atom in problem.init:
        if not atom.negated and atom.predicate in contract.location_predicates and atom.arguments:
            location_by_subject.setdefault(atom.arguments[0], []).append(atom)

    claim_by_relation = {
        (
            claim.predicate,
            claim.subject,
            claim.target,
        ): claim
        for claim in request.claims
        if claim.kind != "object_identity"
    }
    identity_claims = {claim.subject: claim for claim in request.claims if claim.kind == "object_identity"}
    supported: List[str] = []
    deferred: List[str] = []
    records: Dict[str, ClaimEvidenceRecord] = {}
    compilation_sha = semantic_sha256(compilation)
    for fact in compilation.facts:
        if _atom_key(fact.atom) not in init_keys:
            continue
        subject, target = fact.atom.arguments
        subject_locations = location_by_subject.get(subject, [])
        if len(subject_locations) != 1:
            # An inconsistent multi-parent candidate cannot borrow language
            # evidence to hide the contradiction.
            continue
        claim = claim_by_relation.get((fact.atom.predicate, subject, target))
        if claim is None or claim.kind != "inside":
            continue
        relation_record = ClaimEvidenceRecord(
            source="instruction_asserted",
            verdict="SUPPORTED",
            evidence_scope="direct_physical_relation",
            source_span=fact.source_span,
            artifact_semantic_sha256=compilation_sha,
            explanation=(
                "The declarative instruction uniquely grounds this exact "
                "positive initial containment atom, which is also present "
                "unchanged in the candidate init."
            ),
        )
        supported.append(claim.claim_id)
        records[claim.claim_id] = relation_record

        identity_claim = identity_claims.get(subject)
        if identity_claim is not None:
            deferred.append(identity_claim.claim_id)
            records[identity_claim.claim_id] = ClaimEvidenceRecord(
                source="instruction_asserted",
                verdict="SUPPORTED",
                evidence_scope="symbolic_entity_binding",
                source_span=fact.source_span,
                artifact_semantic_sha256=compilation_sha,
                explanation=(
                    "The language uniquely binds the hidden symbolic subject. "
                    "Its initial pixel identity is deferred until the stated "
                    "container is opened; this is not a claim of visible "
                    "pixel localization."
                ),
            )

    supported = list(dict.fromkeys(supported))
    deferred = list(dict.fromkeys(deferred))
    return InstructionEvidenceBinding(
        schema_version="unidomain-instruction-evidence-binding-v1",
        full_request_semantic_sha256=semantic_sha256(request),
        compilation_semantic_sha256=compilation_sha,
        supported_relation_claim_ids=supported,
        deferred_identity_claim_ids=deferred,
        records=records,
    )


def _certificate_status(
    results: Sequence[VisualClaimResult],
    base: VisualGroundingCertificate,
) -> VisualCertificateStatus:
    statuses = [result.status for result in results]
    verdicts = [issue.verdict for issue in base.issues]
    if "FAIL" in statuses or "FAIL" in verdicts:
        return "FAIL"
    if "UNKNOWN" in statuses or "UNKNOWN" in verdicts:
        return "UNKNOWN"
    return "PASS"


def project_visual_evidence(
    *,
    full_request: VisualGroundingRequest,
    full_geometry_certificate: VisualGroundingCertificate,
    binding: InstructionEvidenceBinding,
    policy: VisualGroundingPolicy,
) -> Tuple[
    VisualGroundingRequest,
    VisualGroundingCertificate,
    EvidenceProjection,
]:
    """Remove only instruction-supported non-FAIL blockers for later review."""

    if not full_geometry_certificate.is_bound_to(
        request=full_request,
        policy=policy,
    ):
        raise ValueError("full geometry certificate lost request binding")
    if binding.full_request_semantic_sha256 != semantic_sha256(full_request):
        raise ValueError("instruction binding targets a different request")

    result_by_id = {result.claim_id: result for result in full_geometry_certificate.claim_results}
    supported_relations = set(binding.supported_relation_claim_ids)
    deferred_identities = set(binding.deferred_identity_claim_ids)
    discharged = [
        claim.claim_id
        for claim in full_request.claims
        if (
            (claim.claim_id in supported_relations and result_by_id[claim.claim_id].status != "FAIL")
            or (claim.claim_id in deferred_identities and result_by_id[claim.claim_id].status == "UNKNOWN")
        )
    ]
    retained_claims = [claim for claim in full_request.claims if claim.claim_id not in set(discharged)]
    if not discharged:
        visual_request = VisualGroundingRequest.model_validate(full_request.model_dump(mode="json"))
        visual_certificate = VisualGroundingCertificate.model_validate(full_geometry_certificate.model_dump(mode="json"))
    elif not retained_claims:
        visual_request = not_applicable_visual_request()
        visual_certificate = VisualGroundingCertificate(
            schema_version="unidomain-visual-grounding-certificate-v1",
            status="NOT_APPLICABLE",
            applicability="NOT_APPLICABLE",
            policy_id=policy.policy_id,
            request_sha256=semantic_sha256(visual_request),
            image_receipt=None,
            policy_sha256=semantic_sha256(policy),
            claim_ids=[],
            checked_claim_count=0,
        )
    else:
        visual_request = VisualGroundingRequest(
            schema_version="unidomain-visual-grounding-request-v1",
            applicability="REQUIRED",
            image=full_request.image,
            gravity_axis=full_request.gravity_axis,
            entities=list(full_request.entities),
            claims=retained_claims,
            reason=(
                "Evidence projection: claims with exact declarative "
                "initial-state support are audited by the sidecar certificate; "
                "remaining claims require visual evidence."
            ),
        )
        retained_results = [result_by_id[claim.claim_id] for claim in retained_claims]
        visual_certificate = VisualGroundingCertificate(
            schema_version="unidomain-visual-grounding-certificate-v1",
            status=_certificate_status(
                retained_results,
                full_geometry_certificate,
            ),
            applicability="REQUIRED",
            policy_id=full_geometry_certificate.policy_id,
            request_sha256=semantic_sha256(visual_request),
            image_receipt=full_geometry_certificate.image_receipt,
            policy_sha256=full_geometry_certificate.policy_sha256,
            claim_ids=[claim.claim_id for claim in retained_claims],
            checked_claim_count=len(retained_results),
            claim_results=retained_results,
            issues=list(full_geometry_certificate.issues),
        )
    projection = EvidenceProjection(
        schema_version="unidomain-evidence-projection-v1",
        full_request_semantic_sha256=semantic_sha256(full_request),
        full_geometry_certificate_semantic_sha256=semantic_sha256(full_geometry_certificate),
        visual_request_semantic_sha256=semantic_sha256(visual_request),
        visual_certificate_semantic_sha256=semantic_sha256(visual_certificate),
        discharged_claim_ids=discharged,
        retained_claim_ids=[claim.claim_id for claim in retained_claims],
    )
    return visual_request, visual_certificate, projection


def project_final_visual_certificate(
    *,
    full_request: VisualGroundingRequest,
    full_certificate: VisualGroundingCertificate,
    visual_request: VisualGroundingRequest,
    projection: EvidenceProjection,
    policy: VisualGroundingPolicy,
) -> VisualGroundingCertificate:
    """Project a post-fusion full certificate onto the retained visual claims.

    Instruction projection decides which claims are retained before any
    relation review.  If relation fusion later upgrades one of those retained
    claims, the projected audit certificate must reflect that upgrade while
    remaining bound to the smaller visual request.  This helper never changes
    the strict full certificate used for release.
    """

    if not full_certificate.is_bound_to(
        request=full_request,
        policy=policy,
    ):
        raise ValueError("full certificate lost request binding")
    if (
        projection.full_request_semantic_sha256
        != semantic_sha256(full_request)
        or projection.visual_request_semantic_sha256
        != semantic_sha256(visual_request)
    ):
        raise ValueError("projection targets different requests")

    if visual_request.applicability == "NOT_APPLICABLE":
        if projection.retained_claim_ids:
            raise ValueError(
                "a not-applicable visual request cannot retain claims"
            )
        return VisualGroundingCertificate(
            schema_version="unidomain-visual-grounding-certificate-v1",
            status="NOT_APPLICABLE",
            applicability="NOT_APPLICABLE",
            policy_id=policy.policy_id,
            request_sha256=semantic_sha256(visual_request),
            image_receipt=None,
            policy_sha256=semantic_sha256(policy),
            claim_ids=[],
            checked_claim_count=0,
        )

    retained_ids = [
        claim.claim_id for claim in visual_request.claims
    ]
    if set(retained_ids) != set(projection.retained_claim_ids):
        raise ValueError(
            "visual request disagrees with retained projection claims"
        )
    result_by_id = {
        result.claim_id: result
        for result in full_certificate.claim_results
    }
    missing = sorted(set(retained_ids).difference(result_by_id))
    if missing:
        raise ValueError(
            f"full certificate is missing retained claims: {missing}"
        )
    retained_results = [
        result_by_id[claim_id] for claim_id in retained_ids
    ]
    retained_set = set(retained_ids)
    retained_issues = [
        issue
        for issue in full_certificate.issues
        if issue.claim_id is None or issue.claim_id in retained_set
    ]
    upgraded_ids = [
        claim_id
        for claim_id in full_certificate.relation_upgraded_claim_ids
        if claim_id in retained_set
    ]
    relation_observation_sha = None
    relation_request_sha = None
    schema_version = (
        "unidomain-visual-grounding-certificate-v1"
    )
    if upgraded_ids:
        relation_observation_sha = (
            full_certificate
            .relation_observation_semantic_sha256
        )
        relation_request_sha = (
            full_certificate.relation_request_semantic_sha256
        )
        if relation_observation_sha is None:
            raise ValueError(
                "retained relation upgrades lack observation binding"
            )
        schema_version = (
            "unidomain-visual-grounding-certificate-v3"
            if relation_request_sha is not None
            else "unidomain-visual-grounding-certificate-v2"
        )

    statuses = [result.status for result in retained_results]
    verdicts = [issue.verdict for issue in retained_issues]
    status: VisualCertificateStatus = "PASS"
    if "FAIL" in statuses or "FAIL" in verdicts:
        status = "FAIL"
    elif "UNKNOWN" in statuses or "UNKNOWN" in verdicts:
        status = "UNKNOWN"
    return VisualGroundingCertificate(
        schema_version=schema_version,
        status=status,
        applicability="REQUIRED",
        policy_id=full_certificate.policy_id,
        request_sha256=semantic_sha256(visual_request),
        image_receipt=full_certificate.image_receipt,
        policy_sha256=full_certificate.policy_sha256,
        claim_ids=retained_ids,
        checked_claim_count=len(retained_results),
        claim_results=retained_results,
        issues=retained_issues,
        relation_observation_semantic_sha256=(
            relation_observation_sha
        ),
        relation_request_semantic_sha256=relation_request_sha,
        relation_upgraded_claim_ids=upgraded_ids,
    )


def fuse_claim_evidence(
    *,
    full_request: VisualGroundingRequest,
    full_geometry_certificate: VisualGroundingCertificate,
    compilation: InstructionInitialCompilation,
    binding: InstructionEvidenceBinding,
    visual_request: VisualGroundingRequest,
    final_visual_certificate: VisualGroundingCertificate,
    projection: EvidenceProjection,
    relation_review_quality: Optional[RelationReviewQualityContext] = None,
) -> EvidenceGroundingCertificate:
    """Fuse routed sources over the untouched full request claim set."""

    if projection.full_request_semantic_sha256 != semantic_sha256(full_request):
        raise ValueError("projection targets a different full request")
    if projection.visual_request_semantic_sha256 != semantic_sha256(visual_request):
        raise ValueError("projection targets a different visual request")
    if final_visual_certificate.request_sha256 != semantic_sha256(visual_request):
        raise ValueError("final visual certificate targets another request")
    if binding.compilation_semantic_sha256 != semantic_sha256(compilation):
        raise ValueError("instruction binding targets another compilation")

    full_result_by_id = {result.claim_id: result for result in full_geometry_certificate.claim_results}
    final_result_by_id = {result.claim_id: result for result in final_visual_certificate.claim_results}
    discharged = set(projection.discharged_claim_ids)
    relation_upgraded = set(final_visual_certificate.relation_upgraded_claim_ids)
    decisions: List[ClaimEvidenceDecision] = []
    for claim in full_request.claims:
        if claim.claim_id in discharged:
            instruction_record = binding.records[claim.claim_id]
            original = full_result_by_id[claim.claim_id]
            records = [instruction_record]
            if original.status == "UNKNOWN":
                records.append(
                    ClaimEvidenceRecord(
                        source="unverified",
                        verdict="UNVERIFIED",
                        evidence_scope=(
                            "pixel_entity_binding" if claim.kind == "object_identity" else "direct_physical_relation"
                        ),
                        artifact_semantic_sha256=semantic_sha256(full_geometry_certificate),
                        explanation=(
                            "The initial image did not independently certify "
                            "this hidden claim; the accepted evidence is the "
                            "strict declarative task assertion."
                        ),
                    )
                )
            decisions.append(
                ClaimEvidenceDecision(
                    claim_id=claim.claim_id,
                    status="PASS",
                    accepted_source="instruction_asserted",
                    evidence_scope=instruction_record.evidence_scope,
                    records=records,
                )
            )
            continue

        result = final_result_by_id.get(claim.claim_id)
        if result is None:
            raise ValueError(f"retained claim missing final visual result: {claim.claim_id}")
        scope: EvidenceScope = "pixel_entity_binding" if claim.kind == "object_identity" else "direct_physical_relation"
        if result.status == "PASS":
            source: EvidenceSource = "vlm_reviewed" if claim.claim_id in relation_upgraded else "visual_observed"
            verdict: EvidenceVerdict = "SUPPORTED"
            accepted_source: Optional[EvidenceSource] = source
        elif result.status == "FAIL":
            if is_reviewable_weak_geometry_failure(
                claim_id=claim.claim_id,
                request=visual_request,
                result_by_id=final_result_by_id,
                quality_context=relation_review_quality,
            ):
                source = "unverified"
                verdict = "UNVERIFIED"
                accepted_source = None
                decision_status: Literal["PASS", "FAIL", "UNKNOWN"] = "UNKNOWN"
            else:
                source = "visual_observed"
                verdict = "CONTRADICTED"
                accepted_source = None
                decision_status = "FAIL"
        else:
            source = "unverified"
            verdict = "UNVERIFIED"
            accepted_source = None
            decision_status = "UNKNOWN"
        if result.status == "PASS":
            decision_status = "PASS"
        decisions.append(
            ClaimEvidenceDecision(
                claim_id=claim.claim_id,
                status=decision_status,
                accepted_source=accepted_source,
                evidence_scope=scope,
                records=[
                    ClaimEvidenceRecord(
                        source=source,
                        verdict=verdict,
                        evidence_scope=scope,
                        artifact_semantic_sha256=semantic_sha256(final_visual_certificate),
                        explanation=(
                            (
                                "The bbox/surface contradiction is calibrated "
                                "to UNKNOWN because its frozen provenance is "
                                "weak; an exact independent relation review is "
                                "required before acceptance."
                            )
                            if (result.status == "FAIL" and decision_status == "UNKNOWN")
                            else (
                                "The retained claim follows the final bound "
                                "visual certificate after deterministic "
                                "geometry and any eligible independent "
                                "relation review."
                            )
                        ),
                    )
                ],
            )
        )

    global_issues = list(final_visual_certificate.issues) if final_visual_certificate.applicability == "REQUIRED" else []
    statuses = [decision.status for decision in decisions]
    verdicts = [issue.verdict for issue in global_issues]
    status: Literal["PASS", "FAIL", "UNKNOWN"] = "PASS"
    if "FAIL" in statuses or "FAIL" in verdicts:
        status = "FAIL"
    elif "UNKNOWN" in statuses or "UNKNOWN" in verdicts:
        status = "UNKNOWN"
    return EvidenceGroundingCertificate(
        schema_version="unidomain-evidence-grounding-certificate-v1",
        status=status,
        full_request_semantic_sha256=semantic_sha256(full_request),
        full_geometry_certificate_semantic_sha256=semantic_sha256(full_geometry_certificate),
        instruction_compilation_semantic_sha256=semantic_sha256(compilation),
        instruction_binding_semantic_sha256=semantic_sha256(binding),
        visual_request_semantic_sha256=semantic_sha256(visual_request),
        visual_certificate_semantic_sha256=semantic_sha256(final_visual_certificate),
        relation_review_quality_semantic_sha256=(
            None if relation_review_quality is None else semantic_sha256(relation_review_quality)
        ),
        claim_ids=[claim.claim_id for claim in full_request.claims],
        decisions=decisions,
        issues=global_issues,
    )


__all__ = [
    "ClaimEvidenceDecision",
    "ClaimEvidenceRecord",
    "EvidenceGroundingCertificate",
    "EvidenceProjection",
    "EvidenceScope",
    "EvidenceSource",
    "EvidenceVerdict",
    "InstructionArgumentGrounding",
    "InstructionEvidenceBinding",
    "InstructionInitialCompilation",
    "InstructionInitialFact",
    "UnresolvedInstructionInitialSpan",
    "bind_instruction_evidence",
    "compile_instruction_initial_facts",
    "fuse_claim_evidence",
    "project_final_visual_certificate",
    "project_visual_evidence",
    "semantic_sha256",
    "text_sha256",
]
