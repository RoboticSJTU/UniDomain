from copy import deepcopy
from pathlib import Path

import pytest

from unidomain.phygraph.belief_schemas import (
    ProjectionStatus,
    ResolutionStatus,
)
from unidomain.phygraph.consistency import (
    load_category_role_catalog,
    load_week3_resolver_config,
    load_week3_task_context,
    make_input_binding,
    resolve_physical_belief,
)
from unidomain.phygraph.release import load_week2_release
from unidomain.phygraph.schemas import RelationKind
from unidomain.phygraph.vlm_schemas import RawVLMCandidateScene

pytestmark = pytest.mark.frozen

ROOT = Path(__file__).resolve().parents[2]
WEEK2_ROOT = ROOT / "outputs" / "phygraph_week2" / "gpt-4.1" / "closed_inventory"
RELEASE_PATH = (
    ROOT
    / "data"
    / "phygraph"
    / "week2_gpt41_closed_v1_inference_release.json"
)
ROLE_CATALOG_PATH = ROOT / "data" / "phygraph" / "week3" / "category_roles_v1.json"
CONFIG_PATH = ROOT / "data" / "phygraph" / "week3" / "resolver_config_v1.json"
STUDY_PATH = (
    ROOT / "data" / "phygraph" / "week3" / "inference_study_v1.json"
)
CONTEXT_ROOT = ROOT / "data" / "phygraph" / "week3" / "context"


def _candidate_path(scene_id, sample_index):
    return WEEK2_ROOT / scene_id / f"sample_{sample_index}" / "raw_candidate_scene.json"


def _inputs(scene_id, sample_index):
    candidate_path = _candidate_path(scene_id, sample_index)
    context_path = CONTEXT_ROOT / f"{scene_id}.json"
    raw = RawVLMCandidateScene.model_validate_json(
        candidate_path.read_text(encoding="utf-8")
    )
    catalog = load_category_role_catalog(ROLE_CATALOG_PATH)
    context = load_week3_task_context(context_path)
    config = load_week3_resolver_config(CONFIG_PATH)
    binding = make_input_binding(
        repository_root=ROOT,
        study_manifest_path=STUDY_PATH,
        candidate_path=candidate_path,
        week2_release_path=RELEASE_PATH,
        week2_input_manifest_path=None,
        role_catalog_path=ROLE_CATALOG_PATH,
        task_context_path=context_path,
        resolver_config_path=CONFIG_PATH,
    )
    return raw, catalog, context, config, binding


def _resolutions_by_subject(belief):
    return {resolution.subject: resolution for resolution in belief.resolutions}


def test_kitchen_global_resolution_preserves_modes_and_changes_operation():
    raw, catalog, context, config, binding = _inputs("kitchen_12", 2)

    local_belief, local_projection = resolve_physical_belief(
        raw,
        catalog,
        context,
        binding,
        strategy="local_top1",
        config=config,
    )
    global_belief, global_projection = resolve_physical_belief(
        raw,
        catalog,
        context,
        binding,
        strategy="global_consistency",
        config=config,
    )
    typed_belief, typed_projection = resolve_physical_belief(
        raw,
        catalog,
        context,
        binding,
        strategy="typed_local_anchor",
        config=config,
    )

    local = _resolutions_by_subject(local_belief)
    typed = _resolutions_by_subject(typed_belief)
    global_ = _resolutions_by_subject(global_belief)
    for subject in ("jujube1", "walnut1"):
        assert local[subject].selected_target == "bowl1"
        assert local[subject].selected_modes == [RelationKind.DIRECT_SUPPORT]
        assert local[subject].operational_mode == RelationKind.DIRECT_SUPPORT

        assert global_[subject].selected_target == "bowl1"
        assert set(global_[subject].selected_modes) == {
            RelationKind.DIRECT_SUPPORT,
            RelationKind.INSIDE,
        }
        assert global_[subject].operational_mode == RelationKind.INSIDE
        assert typed[subject].selected_modes == global_[subject].selected_modes
        assert typed[subject].operational_mode == RelationKind.INSIDE

    assert local_projection.status == ProjectionStatus.READY
    assert typed_projection.status == ProjectionStatus.READY
    assert global_projection.status == ProjectionStatus.READY
    assert global_belief.missing_candidate_semantics == "not_proposed"


def test_desktop_hidden_language_referent_forces_safe_abstention():
    raw, catalog, context, config, binding = _inputs("desktop_16", 0)

    belief, projection = resolve_physical_belief(
        raw,
        catalog,
        context,
        binding,
        strategy="global_consistency",
        config=config,
    )

    tissue = _resolutions_by_subject(belief)["tissue1"]
    assert tissue.status == ResolutionStatus.UNOBSERVED
    assert tissue.selected_target is None
    assert projection.status == ProjectionStatus.ABSTAINED
    assert projection.scene is None
    assert projection.blockers == [
        "locatable tissue1 has unresolved anchor: unobserved"
    ]


def test_sparse_fixture_omission_cannot_certify_incoming_support_complete():
    raw, catalog, context, config, binding = _inputs("combination_16", 0)

    belief, projection = resolve_physical_belief(
        raw,
        catalog,
        context,
        binding,
        strategy="global_consistency",
        config=config,
    )

    resolutions = _resolutions_by_subject(belief)
    assert resolutions["rack_left"].status == ResolutionStatus.UNOBSERVED
    assert resolutions["rack_right"].status == ResolutionStatus.UNOBSERVED
    assert projection.status == ProjectionStatus.ABSTAINED
    assert projection.completeness_certificate is None
    assert projection.blockers == [
        "locatable rack_left has unresolved anchor: unobserved",
        "locatable rack_right has unresolved anchor: unobserved",
    ]


def test_resolution_is_invariant_to_goal_permutation():
    raw, catalog, context, config, binding = _inputs("kitchen_12", 0)
    alternate_context = context.model_copy(
        update={"goal": "(and (on_table jujube1 table1))"}
    )
    alternate_binding = binding.model_copy(
        update={"task_context_sha256": "f" * 64}
    )

    belief, projection = resolve_physical_belief(
        raw,
        catalog,
        context,
        binding,
        strategy="global_consistency",
        config=config,
    )
    alternate_belief, alternate_projection = resolve_physical_belief(
        raw,
        catalog,
        alternate_context,
        alternate_binding,
        strategy="global_consistency",
        config=config,
    )

    for field in (
        "entities",
        "anchor_candidates",
        "resolutions",
        "constraint_trace",
        "diagnostics",
    ):
        assert getattr(belief, field) == getattr(alternate_belief, field)
    assert belief.goal_conditioned is False
    assert alternate_belief.goal_conditioned is False
    assert projection.scene.goal == context.goal
    assert alternate_projection.scene.goal == alternate_context.goal


def test_input_binding_matches_frozen_candidate_and_run_hashes():
    _, _, _, _, binding = _inputs("kitchen_12", 2)
    release = load_week2_release(RELEASE_PATH)
    hashes = {artifact.path: artifact.sha256 for artifact in release.artifacts}
    relative_candidate = _candidate_path("kitchen_12", 2).relative_to(ROOT).as_posix()
    relative_manifest = (
        _candidate_path("kitchen_12", 2).parent / "run_manifest.json"
    ).relative_to(ROOT).as_posix()

    assert binding.candidate_sha256 == hashes[relative_candidate]
    assert binding.run_manifest_sha256 == hashes[relative_manifest]
    assert binding.week2_input_manifest_sha256 is None


def test_synthetic_cycle_and_type_incompatibility_are_fail_closed():
    raw, catalog, context, config, binding = _inputs("kitchen_12", 2)
    raw_data = raw.model_dump(mode="json")
    template = raw_data["relation_candidates"][0]

    def relation(candidate_id, subject, target, rank=1):
        candidate = deepcopy(template)
        candidate.update(
            {
                "candidate_id": candidate_id,
                "kind": "direct_support",
                "subject": subject,
                "target": target,
                "query_group": f"location:{subject}",
                "rank": rank,
                "judgment": "true",
                "confidence": 0.95,
                "probabilities": {
                    "true": 0.95,
                    "false": 0.03,
                    "unknown": 0.02,
                },
                "uncertainty_reason": None,
            }
        )
        return candidate

    raw_data["relation_candidates"] = [
        relation("synthetic_cycle_a", "rack1", "bowl1"),
        relation("synthetic_cycle_b", "bowl1", "rack1"),
        relation("synthetic_bad_type", "jujube1", "walnut1"),
    ]
    synthetic = RawVLMCandidateScene.model_validate(raw_data)

    belief, projection = resolve_physical_belief(
        synthetic,
        catalog,
        context,
        binding,
        strategy="global_consistency",
        config=config,
    )

    resolutions = _resolutions_by_subject(belief)
    assert resolutions["jujube1"].status == ResolutionStatus.INCOMPATIBLE
    bad_anchor = next(
        anchor
        for anchor in belief.anchor_candidates
        if anchor.subject == "jujube1" and anchor.target == "walnut1"
    )
    assert bad_anchor.type_compatible is False
    assert bad_anchor.selectable is False
    assert "target_lacks_surface_capability" in bad_anchor.rejection_reasons

    diagnostic = next(
        trace for trace in belief.constraint_trace if trace.rule == "global_assignment_search"
    )
    assert "cycle_rejections=1" in diagnostic.detail
    assert not (
        resolutions["rack1"].status == ResolutionStatus.RESOLVED
        and resolutions["table1"].status == ResolutionStatus.RESOLVED
    )
    assert projection.status == ProjectionStatus.ABSTAINED


def test_hierarchical_macro_anchor_conflict_abstains_instead_of_guessing():
    raw, catalog, context, config, binding = _inputs("desktop_16", 0)
    raw_data = raw.model_dump(mode="json")
    template = raw_data["relation_candidates"][0]

    def relation(candidate_id, subject, target, rank, probability):
        candidate = deepcopy(template)
        candidate.update(
            {
                "candidate_id": candidate_id,
                "kind": "direct_support",
                "subject": subject,
                "target": target,
                "query_group": f"location:{subject}",
                "rank": rank,
                "judgment": "true",
                "confidence": probability,
                "probabilities": {
                    "true": probability,
                    "false": round((1.0 - probability) / 2, 3),
                    "unknown": round((1.0 - probability) / 2, 3),
                },
                "uncertainty_reason": None,
            }
        )
        return candidate

    raw_data["relation_candidates"] = [
        relation("macro_table", "book_white", "table1", 1, 0.98),
        relation("direct_rack", "book_white", "rack1", 2, 0.90),
        relation("rack_root", "rack1", "table1", 1, 0.99),
    ]
    synthetic = RawVLMCandidateScene.model_validate(raw_data)

    local, _ = resolve_physical_belief(
        synthetic,
        catalog,
        context,
        binding,
        strategy="local_top1",
        config=config,
    )
    global_, _ = resolve_physical_belief(
        synthetic,
        catalog,
        context,
        binding,
        strategy="global_consistency",
        config=config,
    )
    typed, _ = resolve_physical_belief(
        synthetic,
        catalog,
        context,
        binding,
        strategy="typed_local_anchor",
        config=config,
    )

    assert _resolutions_by_subject(local)["book_white"].selected_target == "table1"
    assert _resolutions_by_subject(typed)["book_white"].selected_target == "table1"
    global_resolution = _resolutions_by_subject(global_)["book_white"]
    assert global_resolution.status == ResolutionStatus.AMBIGUOUS
    assert global_resolution.selected_target is None
    hierarchy_trace = next(
        trace
        for trace in global_.constraint_trace
        if trace.rule == "hierarchical_anchor_semantics"
        and trace.subject == "book_white"
    )
    assert hierarchy_trace.outcome == "abstained"


def test_unknown_category_cannot_bypass_projection_completeness():
    raw, catalog, context, config, binding = _inputs("kitchen_12", 2)
    raw_data = raw.model_dump(mode="json")
    entity = next(item for item in raw_data["entities"] if item["id"] == "jujube1")
    entity["category_judgments"][0]["label"] = "mystery"
    raw_data["relation_candidates"] = [
        item
        for item in raw_data["relation_candidates"]
        if item["subject"] != "jujube1"
    ]

    belief, projection = resolve_physical_belief(
        RawVLMCandidateScene.model_validate(raw_data),
        catalog,
        context,
        binding,
        strategy="global_consistency",
        config=config,
    )

    unknown = next(entity for entity in belief.entities if entity.id == "jujube1")
    assert unknown.roles == []
    assert unknown.roles_complete is False
    assert projection.status == ProjectionStatus.ABSTAINED
    assert "entity jujube1 has incomplete physical roles" in projection.blockers


def test_low_confidence_mode_cannot_borrow_anchor_confidence():
    raw, catalog, context, config, binding = _inputs("kitchen_12", 2)
    raw_data = raw.model_dump(mode="json")
    inside = next(
        item
        for item in raw_data["relation_candidates"]
        if item["subject"] == "jujube1" and item["kind"] == "inside"
    )
    inside["confidence"] = 0.4
    inside["probabilities"] = {"true": 0.4, "false": 0.3, "unknown": 0.3}

    belief, _ = resolve_physical_belief(
        RawVLMCandidateScene.model_validate(raw_data),
        catalog,
        context,
        binding,
        strategy="global_consistency",
        config=config,
    )

    resolution = _resolutions_by_subject(belief)["jujube1"]
    assert resolution.selected_modes == [RelationKind.DIRECT_SUPPORT]
    assert resolution.operational_mode == RelationKind.DIRECT_SUPPORT
    assert resolution.anchor_confidence == 0.98
    assert resolution.operational_confidence == 0.98


def test_stable_support_root_cannot_be_assigned_a_parent():
    raw, catalog, context, config, binding = _inputs("kitchen_12", 2)
    raw_data = raw.model_dump(mode="json")
    template = deepcopy(raw_data["relation_candidates"][0])
    template.update(
        {
            "candidate_id": "synthetic_root_parent",
            "kind": "direct_support",
            "subject": "table1",
            "target": "rack1",
            "query_group": "location:table1",
            "rank": 1,
        }
    )
    raw_data["relation_candidates"].append(template)

    belief, _ = resolve_physical_belief(
        RawVLMCandidateScene.model_validate(raw_data),
        catalog,
        context,
        binding,
        strategy="global_consistency",
        config=config,
    )

    root = _resolutions_by_subject(belief)["table1"]
    assert root.status == ResolutionStatus.INCOMPATIBLE
    anchor = next(
        item
        for item in belief.anchor_candidates
        if item.subject == "table1" and item.target == "rack1"
    )
    assert anchor.type_compatible is False
    assert "stable_support_root_cannot_have_parent" in anchor.rejection_reasons


def test_duplicate_mode_invalidates_typed_anchor_instead_of_being_laundered():
    raw, catalog, context, config, binding = _inputs("kitchen_12", 2)
    raw_data = raw.model_dump(mode="json")
    duplicate = deepcopy(
        next(
            item
            for item in raw_data["relation_candidates"]
            if item["subject"] == "jujube1"
            and item["kind"] == "direct_support"
        )
    )
    duplicate["candidate_id"] = "duplicate_support"
    duplicate["rank"] = 3
    raw_data["relation_candidates"].append(duplicate)

    belief, projection = resolve_physical_belief(
        RawVLMCandidateScene.model_validate(raw_data),
        catalog,
        context,
        binding,
        strategy="global_consistency",
        config=config,
    )

    assert _resolutions_by_subject(belief)["jujube1"].status == ResolutionStatus.AMBIGUOUS
    assert projection.status == ProjectionStatus.ABSTAINED


def test_explicit_false_only_candidate_has_unsupported_status():
    raw, catalog, context, config, binding = _inputs("kitchen_12", 0)
    raw_data = raw.model_dump(mode="json")
    candidate = next(
        item
        for item in raw_data["relation_candidates"]
        if item["subject"] == "jujube1"
    )
    candidate.update(
        {
            "judgment": "false",
            "confidence": 0.9,
            "probabilities": {"true": 0.05, "false": 0.9, "unknown": 0.05},
        }
    )

    belief, _ = resolve_physical_belief(
        RawVLMCandidateScene.model_validate(raw_data),
        catalog,
        context,
        binding,
        strategy="global_consistency",
        config=config,
    )

    assert _resolutions_by_subject(belief)["jujube1"].status == ResolutionStatus.UNSUPPORTED
