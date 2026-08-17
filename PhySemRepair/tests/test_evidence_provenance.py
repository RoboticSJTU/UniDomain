"""PhySemRepair tests for strict instruction/visual evidence routing."""

from pathlib import Path

from physemrepair.evidence_provenance import (
    bind_instruction_evidence,
    compile_instruction_initial_facts,
    fuse_claim_evidence,
    project_final_visual_certificate,
    project_visual_evidence,
)
from physemrepair.models import Atom, ProblemView
from physemrepair.pddl_parsing import parse_problem_text
from physemrepair.physical_contract import load_physical_contract
from physemrepair.visual_grounding_verifier import (
    NormalizedBox,
    VisualEntityObservation,
    VisualEntitySpec,
    VisualGroundingCertificate,
    VisualGroundingClaim,
    VisualGroundingObservation,
    VisualGroundingRequest,
    VisualImageReceipt,
    certify_visual_grounding,
    load_visual_grounding_policy,
)

ROOT = Path(__file__).resolve().parent / "fixtures"
CONTRACT = load_physical_contract(ROOT / "data/physemrepair/physical_semantics.json")
POLICY = load_visual_grounding_policy()
IMAGE = VisualImageReceipt(sha256="f" * 64, width=1000, height=800)


def _desktop20_problem():
    return parse_problem_text(
        """
        (define (problem desktop20)
          (:domain d)
          (:objects
            tissue1 drawer_yellow table1 book_paris book_patisserie)
          (:init
            (drawer drawer_yellow)
            (table table1)
            (book book_paris)
            (book book_patisserie)
            (tissue tissue1)
            (in_drawer tissue1 drawer_yellow))
          (:goal (and (on book_paris book_patisserie)))
        )
        """
    )


def test_imperative_book_goal_never_leaks_into_initial_facts():
    compilation = compile_instruction_initial_facts(
        instruction=("There is a tissue in the yellow drawer. Put it on the table and put the white book on the pink book."),
        problem=_desktop20_problem(),
        contract=CONTRACT,
    )

    assert [fact.atom.canonical() for fact in compilation.facts] == ["(in_drawer tissue1 drawer_yellow)"]
    assert all("book" not in fact.atom.canonical() for fact in compilation.facts)


def _hidden_problem():
    return ProblemView(
        objects=["tissue1", "drawer_yellow"],
        init=[
            Atom(predicate="tissue", arguments=["tissue1"]),
            Atom(predicate="drawer", arguments=["drawer_yellow"]),
            Atom(
                predicate="in_drawer",
                arguments=["tissue1", "drawer_yellow"],
            ),
        ],
        goal=[],
    )


def _request():
    return VisualGroundingRequest(
        schema_version="unidomain-visual-grounding-request-v1",
        applicability="REQUIRED",
        image=IMAGE,
        gravity_axis="positive_y",
        entities=[
            VisualEntitySpec(object_id="tissue1"),
            VisualEntitySpec(
                object_id="drawer_yellow",
                type_predicates=["drawer"],
                is_fixture=True,
            ),
        ],
        claims=[
            VisualGroundingClaim(
                claim_id="identity:tissue1",
                kind="object_identity",
                subject="tissue1",
            ),
            VisualGroundingClaim(
                claim_id="identity:drawer_yellow",
                kind="object_identity",
                subject="drawer_yellow",
            ),
            VisualGroundingClaim(
                claim_id=("relation:in_drawer:tissue1:drawer_yellow"),
                kind="inside",
                subject="tissue1",
                target="drawer_yellow",
                predicate="in_drawer",
            ),
        ],
        reason="test full request",
    )


def _observation(*, tissue_visible=False):
    tissue = VisualEntityObservation(
        object_id="tissue1",
        status="VISIBLE" if tissue_visible else "NOT_VISIBLE",
        region_source="vlm_bbox" if tissue_visible else None,
        bbox=(
            NormalizedBox(
                x_min=700,
                y_min=100,
                x_max=800,
                y_max=200,
            )
            if tissue_visible
            else None
        ),
        confidence=0.95,
    )
    drawer = VisualEntityObservation(
        object_id="drawer_yellow",
        status="VISIBLE",
        region_source="vlm_bbox",
        bbox=NormalizedBox(
            x_min=100,
            y_min=100,
            x_max=500,
            y_max=500,
        ),
        confidence=0.95,
    )
    return VisualGroundingObservation(
        schema_version="unidomain-visual-grounding-observation-v1",
        image=IMAGE,
        gravity_axis="positive_y",
        producer="test-region-model",
        entities=[tissue, drawer],
    )


def _route(*, tissue_visible=False):
    problem = _hidden_problem()
    request = _request()
    geometry = certify_visual_grounding(
        request=request,
        observation=_observation(tissue_visible=tissue_visible),
        policy=POLICY,
    )
    compilation = compile_instruction_initial_facts(
        instruction="There is a tissue in the yellow drawer.",
        problem=problem,
        contract=CONTRACT,
    )
    binding = bind_instruction_evidence(
        request=request,
        compilation=compilation,
        problem=problem,
        contract=CONTRACT,
    )
    projected_request, projected_certificate, projection = project_visual_evidence(
        full_request=request,
        full_geometry_certificate=geometry,
        binding=binding,
        policy=POLICY,
    )
    evidence = fuse_claim_evidence(
        full_request=request,
        full_geometry_certificate=geometry,
        compilation=compilation,
        binding=binding,
        visual_request=projected_request,
        final_visual_certificate=projected_certificate,
        projection=projection,
    )
    return geometry, binding, projection, evidence


def test_hidden_identity_is_deferred_as_symbolic_not_pixel_evidence():
    geometry, binding, projection, evidence = _route()

    assert geometry.status == "UNKNOWN"
    assert binding.supported_relation_claim_ids == ["relation:in_drawer:tissue1:drawer_yellow"]
    assert binding.deferred_identity_claim_ids == ["identity:tissue1"]
    assert projection.discharged_claim_ids == [
        "identity:tissue1",
        "relation:in_drawer:tissue1:drawer_yellow",
    ]
    identity = evidence.decisions[0]
    assert identity.status == "PASS"
    assert identity.accepted_source == "instruction_asserted"
    assert identity.evidence_scope == "symbolic_entity_binding"
    assert evidence.status == "PASS"


def test_instruction_never_overrides_visible_geometric_contradiction():
    geometry, _, projection, evidence = _route(tissue_visible=True)

    relation_id = "relation:in_drawer:tissue1:drawer_yellow"
    relation = next(result for result in geometry.claim_results if result.claim_id == relation_id)
    assert relation.status == "FAIL"
    assert relation_id not in projection.discharged_claim_ids
    final = next(decision for decision in evidence.decisions if decision.claim_id == relation_id)
    assert final.status == "FAIL"
    assert final.accepted_source is None
    assert evidence.status == "FAIL"


def test_wrong_container_fact_is_not_bound_and_problem_is_unchanged():
    problem = _hidden_problem()
    original = problem.model_dump(mode="json")
    compilation = compile_instruction_initial_facts(
        instruction="There is a tissue in the green drawer.",
        problem=problem,
        contract=CONTRACT,
    )

    assert compilation.facts == []
    assert compilation.unresolved_spans
    assert problem.model_dump(mode="json") == original


def test_empty_instruction_preserves_request_and_certificate_bytes():
    problem = _hidden_problem()
    request = _request()
    geometry = certify_visual_grounding(
        request=request,
        observation=_observation(),
        policy=POLICY,
    )
    compilation = compile_instruction_initial_facts(
        instruction="",
        problem=problem,
        contract=CONTRACT,
    )
    binding = bind_instruction_evidence(
        request=request,
        compilation=compilation,
        problem=problem,
        contract=CONTRACT,
    )

    visual_request, visual_certificate, projection = project_visual_evidence(
        full_request=request,
        full_geometry_certificate=geometry,
        binding=binding,
        policy=POLICY,
    )

    assert visual_request.model_dump(mode="json") == request.model_dump(mode="json")
    assert visual_certificate.model_dump(mode="json") == geometry.model_dump(mode="json")
    assert projection.discharged_claim_ids == []


def test_projected_certificate_tracks_retained_relation_upgrade():
    relation_id = "relation:on_table:block1:table1"
    problem = ProblemView(
        objects=[
            "tissue1",
            "drawer_yellow",
            "block1",
            "table1",
        ],
        init=[
            *_hidden_problem().init,
            Atom(predicate="block", arguments=["block1"]),
            Atom(predicate="table", arguments=["table1"]),
            Atom(
                predicate="on_table",
                arguments=["block1", "table1"],
            ),
        ],
        goal=[],
    )
    request = VisualGroundingRequest(
        schema_version="unidomain-visual-grounding-request-v1",
        applicability="REQUIRED",
        image=IMAGE,
        gravity_axis="positive_y",
        entities=[
            *_request().entities,
            VisualEntitySpec(object_id="block1"),
            VisualEntitySpec(
                object_id="table1",
                type_predicates=["table"],
                is_fixture=True,
                is_stable_root=True,
            ),
        ],
        claims=[
            *_request().claims,
            VisualGroundingClaim(
                claim_id="identity:block1",
                kind="object_identity",
                subject="block1",
            ),
            VisualGroundingClaim(
                claim_id="identity:table1",
                kind="object_identity",
                subject="table1",
            ),
            VisualGroundingClaim(
                claim_id=relation_id,
                kind="direct_support",
                subject="block1",
                target="table1",
                predicate="on_table",
            ),
        ],
        reason="projection after relation fusion",
    )
    observation = _observation().model_copy(
        update={
            "entities": [
                *_observation().entities,
                VisualEntityObservation(
                    object_id="block1",
                    status="VISIBLE",
                    region_source="vlm_bbox",
                    bbox=NormalizedBox(
                        x_min=600,
                        y_min=100,
                        x_max=700,
                        y_max=200,
                    ),
                    confidence=0.95,
                ),
                VisualEntityObservation(
                    object_id="table1",
                    status="VISIBLE",
                    region_source="vlm_bbox",
                    bbox=NormalizedBox(
                        x_min=0,
                        y_min=200,
                        x_max=1000,
                        y_max=700,
                    ),
                    confidence=0.95,
                ),
            ]
        }
    )
    geometry = certify_visual_grounding(
        request=request,
        observation=observation,
        policy=POLICY,
    )
    compilation = compile_instruction_initial_facts(
        instruction="There is a tissue in the yellow drawer.",
        problem=problem,
        contract=CONTRACT,
    )
    binding = bind_instruction_evidence(
        request=request,
        compilation=compilation,
        problem=problem,
        contract=CONTRACT,
    )
    visual_request, projected_geometry, projection = (
        project_visual_evidence(
            full_request=request,
            full_geometry_certificate=geometry,
            binding=binding,
            policy=POLICY,
        )
    )
    claim_results = []
    for result in geometry.claim_results:
        payload = result.model_dump(mode="json")
        if result.claim_id == relation_id:
            payload.update({"status": "PASS", "issues": []})
        claim_results.append(payload)
    fused_payload = geometry.model_dump(mode="json")
    fused_payload.update(
        {
            "schema_version": (
                "unidomain-visual-grounding-certificate-v3"
            ),
            "status": "UNKNOWN",
            "claim_results": claim_results,
            "relation_observation_semantic_sha256": "a" * 64,
            "relation_request_semantic_sha256": "b" * 64,
            "relation_upgraded_claim_ids": [relation_id],
        }
    )
    fused_full = VisualGroundingCertificate.model_validate(
        fused_payload
    )

    projected_final = project_final_visual_certificate(
        full_request=request,
        full_certificate=fused_full,
        visual_request=visual_request,
        projection=projection,
        policy=POLICY,
    )
    evidence = fuse_claim_evidence(
        full_request=request,
        full_geometry_certificate=geometry,
        compilation=compilation,
        binding=binding,
        visual_request=visual_request,
        final_visual_certificate=projected_final,
        projection=projection,
    )

    assert projected_geometry.status == "UNKNOWN"
    assert fused_full.status == "UNKNOWN"
    assert projected_final.status == "PASS"
    assert projected_final.relation_upgraded_claim_ids == [relation_id]
    assert projected_final.relation_observation_semantic_sha256 == "a" * 64
    assert projected_final.relation_request_semantic_sha256 == "b" * 64
    assert evidence.status == "PASS"
