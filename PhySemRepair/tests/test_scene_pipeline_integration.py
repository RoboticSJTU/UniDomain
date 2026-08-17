"""End-to-end regression for targeted scene-surface repair.

The model and Fast Downward are replaced at their external boundaries.  Every
PhySemRepair stage between those boundaries remains real: routing, structured
review validation, region grounding, adaptive color geometry, scene
reconciliation, targeted edge-blind relation review, reconstruction, guarded
verification, zero-call recertification, and release policy.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from physemrepair import pipeline as pipeline_module

PROJECT = Path(__file__).resolve().parents[1]
BENCHMARK_ROOT = PROJECT / "benchmarks" / "failure15"
META_DOMAIN_PATH = BENCHMARK_ROOT / "meta_domain.json"
MANIFEST = json.loads(
    (BENCHMARK_ROOT / "manifest.json").read_text(encoding="utf-8")
)
ARCHIVED_C38 = (
    PROJECT
    / "results/failure15_selected_development/raw_evidence"
    / "Combination-38/attempt_003/gate"
)

ROOT_SUBJECTS = {"block_blue", "block_green"}
VERIFIED_INTERNAL_MEMBERS = {
    "block_yellow",
    "block_purple",
    "block_red",
    "block_orange",
}
TARGETED_RELATION_ROSTER = {
    *ROOT_SUBJECTS,
    "bowl_green",
    "bowl_orange",
    "bowl_white",
    "bowl_yellow",
    "drawer_green",
    "rack1",
    "table",
}


def _entity_roster(*object_ids: str):
    return [
        SimpleNamespace(object_id=object_id)
        for object_id in object_ids
    ]


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _benchmark_task(task_id: str):
    return next(
        task for task in MANIFEST["tasks"] if task["task_id"] == task_id
    )


def _benchmark_path(value: str) -> Path:
    return (BENCHMARK_ROOT / value).resolve()


def _prompt_request(prompt: str, marker: str):
    return json.loads(
        prompt.split(marker, 1)[1].split(
            "\n\nOUTPUT JSON SCHEMA:",
            1,
        )[0]
    )


class _Combination38SceneAgent:
    """Return frozen perception drafts and one request-bound relation graph."""

    model = "combination-38-scene-integration-agent"
    _kwargs = {"temperature": 0.0}

    def __init__(self):
        self.physical_review = _read_json(
            ARCHIVED_C38 / "reviews/physical/validated.json"
        )
        self.region_observation = _read_json(
            ARCHIVED_C38
            / "visual_grounding/region_stage/validated.json"
        )
        self.calls = 0
        self.stage_calls = {
            "physical_review": 0,
            "region_review": 0,
            "relation_review": 0,
        }
        self.relation_requests = []

    def call(self, prompt, image_path_list=None, n=1):
        assert image_path_list and len(image_path_list) == 1
        assert n == 1
        self.calls += 1

        relation_marker = "FROZEN EDGE-FREE ENTITY REQUEST:\n"
        if relation_marker in prompt:
            self.stage_calls["relation_review"] += 1
            request = _prompt_request(prompt, relation_marker)
            self.relation_requests.append(request)
            assignments = []
            for entity in request["entities"]:
                object_id = entity["object_id"]
                if object_id in ROOT_SUBJECTS:
                    assignment = {
                        "child_id": object_id,
                        "status": "RESOLVED",
                        "parent_id": "table",
                        "relation_kind": "direct_support",
                        "evidence_kind": "visible_contact",
                        "confidence": 0.98,
                        "evidence_cues": [
                            "the tower bottom visibly contacts the common "
                            "table plane"
                        ],
                        "competing_parent_ids": [],
                    }
                elif object_id.startswith("bowl_"):
                    assignment = {
                        "child_id": object_id,
                        "status": "RESOLVED",
                        "parent_id": "rack1",
                        "relation_kind": "rack_membership",
                        "evidence_kind": "rack_slot",
                        "confidence": 0.98,
                        "evidence_cues": [
                            "the bowl is visibly retained in a rack slot"
                        ],
                        "competing_parent_ids": [],
                    }
                else:
                    assignment = {
                        "child_id": object_id,
                        "status": "UNOBSERVED",
                        "parent_id": None,
                        "relation_kind": None,
                        "evidence_kind": None,
                        "confidence": 0.95,
                        "evidence_cues": [],
                        "competing_parent_ids": [],
                    }
                assignments.append(assignment)
            return json.dumps(
                {
                    "schema_version": (
                        "unidomain-relation-graph-observation-draft-v1"
                    ),
                    "image": request["image"],
                    "gravity_axis": request["gravity_axis"],
                    "assignments": assignments,
                }
            )

        region_marker = "FROZEN ENTITY-ONLY REQUEST:\n"
        if region_marker in prompt:
            self.stage_calls["region_review"] += 1
            request = _prompt_request(prompt, region_marker)
            draft = json.loads(json.dumps(self.region_observation))
            assert {
                entity["object_id"] for entity in draft["entities"]
            } == {
                entity["object_id"] for entity in request["entities"]
            }
            draft["image"] = request["image"]
            draft["gravity_axis"] = request["gravity_axis"]
            return json.dumps(draft)

        self.stage_calls["physical_review"] += 1
        assert "unidomain-physical-state-review-v1" in prompt
        return json.dumps(self.physical_review)


def _combination38_plan(*, roots_on_table: bool) -> str:
    green_pick = (
        "(pick_from_table robot block_green table)"
        if roots_on_table
        else "(unstack robot block_green drawer_green)"
    )
    blue_pick = (
        "(pick_from_table robot block_blue table)"
        if roots_on_table
        else "(unstack robot block_blue drawer_green)"
    )
    return (
        "\n".join(
            [
                "(open_drawer robot drawer_green)",
                "(pick_from_rack robot bowl_green rack1)",
                "(place_on_table robot bowl_green table)",
                "(pick_from_rack robot bowl_white rack1)",
                "(stack robot bowl_white bowl_green)",
                "(pick_from_rack robot bowl_yellow rack1)",
                "(stack robot bowl_yellow bowl_white)",
                "(pick_from_rack robot bowl_orange rack1)",
                "(stack robot bowl_orange bowl_yellow)",
                "(unstack robot block_yellow block_purple)",
                "(place_in_drawer robot block_yellow drawer_green)",
                "(unstack robot block_red block_orange)",
                "(place_in_drawer robot block_red drawer_green)",
                "(unstack robot block_purple block_green)",
                "(place_in_drawer robot block_purple drawer_green)",
                green_pick,
                "(place_in_drawer robot block_green drawer_green)",
                "(unstack robot block_orange block_blue)",
                "(place_in_drawer robot block_orange drawer_green)",
                blue_pick,
                "(place_in_drawer robot block_blue drawer_green)",
                "; cost = 21 (unit cost)",
            ]
        )
        + "\n"
    )


def test_scene_reconciliation_targets_relation_review_replans_recertifies_and_releases(
    tmp_path,
    monkeypatch,
):
    task = _benchmark_task("Combination-38")
    agent = _Combination38SceneAgent()
    planner_stages = []

    def fake_planning(meta_domain_path, problems, save_dir):
        assert Path(meta_domain_path).is_file()
        assert len(problems) == 1
        _, init, _ = problems[0]
        init = set(init)
        stage = Path(save_dir).parent.name
        planner_stages.append(stage)
        if stage == "guarded_replan":
            assert "(on block_green drawer_green)" in init
            assert "(on block_blue drawer_green)" in init
            assert "(on_table block_green table)" not in init
            plan_text = _combination38_plan(roots_on_table=False)
        elif stage == "scene_surface_replan":
            assert "(on_table block_green table)" in init
            assert "(on_table block_blue table)" in init
            assert "(on block_green drawer_green)" not in init
            plan_text = _combination38_plan(roots_on_table=True)
        else:
            raise AssertionError(f"unexpected planner stage: {stage}")

        plan_path = Path(save_dir) / "results-0" / "outputs.txt"
        plan_path.parent.mkdir(parents=True)
        plan_path.write_text(plan_text, encoding="utf-8")
        return plan_path

    monkeypatch.setattr(pipeline_module, "planning", fake_planning)
    output = tmp_path / "physemrepair"
    outcome = pipeline_module.run_physem_repair(
        instruction=task["instruction"],
        image_path=_benchmark_path(task["image"]),
        meta_domain_path=META_DOMAIN_PATH,
        problem_path=_benchmark_path(task["baseline_problem"]),
        source_plan_path=_benchmark_path(task["baseline_plan"]),
        first_pass_problem_path=_benchmark_path(
            task["first_pass_problem"]
        ),
        llm_agent=agent,
        output_directory=output,
        review_max_attempts=1,
        visual_grounding_max_attempts=1,
    )

    assert agent.calls == 3
    assert agent.stage_calls == {
        "physical_review": 1,
        "region_review": 1,
        "relation_review": 1,
    }
    assert planner_stages == [
        "guarded_replan",
        "scene_surface_replan",
    ]

    visual_accounting = _read_json(
        output / "visual_grounding/call_accounting.json"
    )
    assert visual_accounting["actual_vlm_calls"] == 1
    assert visual_accounting["region_vlm_calls"] == 1
    assert visual_accounting["relation_graph_vlm_calls"] == 0
    assert visual_accounting["relation_review_deferred"] is True
    assert not (output / "visual_grounding/relation_graph_stage").exists()

    pre_relation = _read_json(
        output / "scene_surface_reconciliation_pre_relation.json"
    )
    assert pre_relation["status"] == "ABSTAINED"
    assert pre_relation["relation_review_recommended"] is True
    assert set(pre_relation["relation_review_subject_ids"]) == ROOT_SUBJECTS
    assert len(pre_relation["chain_results"]) == 2
    assert all(
        chain["contacts"]
        and all(
            contact["status"] == "SUPPORTED"
            for contact in chain["contacts"]
        )
        for chain in pre_relation["chain_results"]
    )

    targeting = _read_json(output / "scene_relation_targeting.json")
    assert set(
        targeting["excluded_verified_internal_chain_members"]
    ) == VERIFIED_INTERNAL_MEMBERS
    assert set(targeting["selected_entity_ids"]) == (
        TARGETED_RELATION_ROSTER
    )
    assert set(targeting["requested_scene_root_ids"]) == ROOT_SUBJECTS

    relation_root = output / "scene_relation_graph_stage"
    relation_request = _read_json(relation_root / "request.json")
    relation_inference = _read_json(
        relation_root / "review_stage/inference_view.json"
    )
    relation_observation = _read_json(relation_root / "observation.json")
    assert relation_request == relation_inference
    assert set(relation_request) == {
        "schema_version",
        "image",
        "gravity_axis",
        "entities",
    }
    assert all(
        set(entity) == {"object_id", "type_predicates"}
        for entity in relation_request["entities"]
    )
    relation_roster = {
        entity["object_id"] for entity in relation_request["entities"]
    }
    assert relation_roster == TARGETED_RELATION_ROSTER
    assert relation_roster.isdisjoint(VERIFIED_INTERNAL_MEMBERS)
    assert relation_observation["image"] == relation_request["image"]
    assert (
        relation_observation["gravity_axis"]
        == relation_request["gravity_axis"]
    )
    assert {
        assignment["child_id"]
        for assignment in relation_observation["assignments"]
    } == relation_roster
    assert all(
        assignment["parent_id"] is None
        or assignment["parent_id"] in relation_roster
        for assignment in relation_observation["assignments"]
    )
    assert len(agent.relation_requests) == 1
    assert agent.relation_requests[0] == relation_request

    relation_accounting = _read_json(
        relation_root / "call_accounting.json"
    )
    assert relation_accounting["status"] == "COMPLETE"
    assert relation_accounting["actual_vlm_calls"] == 1
    request_receipt = relation_accounting["artifacts"]["request"]
    assert request_receipt["path"] == "request.json"
    assert request_receipt["sha256"] == hashlib.sha256(
        (relation_root / request_receipt["path"]).read_bytes()
    ).hexdigest()

    reconciliation = _read_json(
        output / "scene_surface_reconciliation.json"
    )
    assert reconciliation["status"] == "RECONCILED"
    assert reconciliation["blockers"] == []
    assert (
        len(reconciliation["relation_observation_semantic_sha256"])
        == 64
    )
    assert (
        len(reconciliation["relation_request_semantic_sha256"])
        == 64
    )
    roots = {
        result["subject"]: result
        for result in reconciliation["root_results"]
    }
    assert set(roots) == ROOT_SUBJECTS
    assert all(
        root["disposition"] == "REPLACED"
        and root["selected_kind"] == "direct_support"
        and root["selected_target"] == "table"
        for root in roots.values()
    )

    scene_reconstruction = _read_json(
        output / "scene_surface_reconstruction.json"
    )
    assert scene_reconstruction["status"] == "reconstructed"
    reconstructed_init = scene_reconstruction["problem"]["init"]
    assert {
        "predicate": "on_table",
        "arguments": ["block_green", "table"],
        "negated": False,
    } in reconstructed_init
    assert {
        "predicate": "on_table",
        "arguments": ["block_blue", "table"],
        "negated": False,
    } in reconstructed_init
    assert {
        "predicate": "on",
        "arguments": ["block_green", "drawer_green"],
        "negated": False,
    } not in reconstructed_init

    candidate_validation = _read_json(
        output / "scene_surface_replan/candidate_validation.json"
    )
    assert candidate_validation["graph_certificate"]["status"] == "PASS"
    assert (
        candidate_validation["physical_invariant_validation"]["valid"]
        is True
    )
    assert (
        candidate_validation["symbolic_plan_validation"]["valid"] is True
    )

    recert_root = output / "scene_surface_replan/visual_recertification"
    recert_certificate = _read_json(
        recert_root / "certificate.json"
    )
    assert recert_certificate["status"] == "PASS"
    assert recert_certificate["schema_version"] == (
        "unidomain-visual-grounding-certificate-v3"
    )
    assert (
        recert_certificate["relation_request_semantic_sha256"]
        == reconciliation["relation_request_semantic_sha256"]
    )
    assert (
        recert_certificate[
            "relation_observation_semantic_sha256"
        ]
        == reconciliation[
            "relation_observation_semantic_sha256"
        ]
    )
    assert (
        _read_json(recert_root / "evidence_certificate.json")["status"]
        == "PASS"
    )
    recert_accounting = _read_json(
        recert_root / "call_accounting.json"
    )
    assert recert_accounting["actual_vlm_calls"] == 0
    assert recert_accounting["region_vlm_calls"] == 0
    assert recert_accounting["relation_graph_vlm_calls"] == 0
    assert recert_accounting["observation_reused"] is True
    assert (
        len(
            recert_accounting[
                "source_observation_semantic_sha256"
            ]
        )
        == 64
    )
    assert (
        len(
            recert_accounting[
                "full_request_semantic_sha256"
            ]
        )
        == 64
    )
    assert (
        recert_accounting["relation_graph_upgrade_reused"] is True
    )
    assert not (recert_root / "relation_graph_stage").exists()

    expected_plan = (
        output
        / "scene_surface_replan/planner/results-0/outputs.txt"
    )
    assert outcome.accepted is True
    assert outcome.disposition == "verified_guarded_replan"
    assert outcome.accepted_plan_path == expected_plan
    assert "(pick_from_table robot block_green table)" in (
        expected_plan.read_text(encoding="utf-8")
    )
    assert "(unstack robot block_green drawer_green)" not in (
        expected_plan.read_text(encoding="utf-8")
    )
    assert outcome.accepted_problem is not None
    accepted_init = {
        atom.canonical() for atom in outcome.accepted_problem.init
    }
    assert "(on_table block_green table)" in accepted_init
    assert "(on_table block_blue table)" in accepted_init
    assert "(on block_green drawer_green)" not in accepted_init

    report = _read_json(output / "result.json")
    assert report["accepted"] is True
    assert report["disposition"] == "verified_guarded_replan"
    assert report["visual_grounding_status"] == "PASS"
    assert report["evidence_grounding_status"] == "PASS"
    assert report["scene_surface_reconciliation_status"] == "RECONCILED"
    assert report["scene_surface_replan_applied"] is True
    assert report["scene_surface_progress"] == {
        "reconciliation_changed_state": True,
        "reconstruction_succeeded": True,
        "replan_attempted": True,
        "replan_solved": True,
        "recertified": True,
        "released": True,
    }
    assert report["scene_surface_region_refresh"] == {
        "attempted": False,
        "succeeded": False,
        "missing_entity_ids": [],
    }
    assert report["blockers"] == []
    assert report["call_accounting"] == {
        "semantic_review_vlm_calls": 1,
        "visual_grounding_vlm_calls": 2,
        "total_extra_vlm_calls": 3,
    }


def test_visual_recertification_refreshes_once_for_new_causal_entity(
    tmp_path,
    monkeypatch,
):
    old_observation = SimpleNamespace(
        entities=_entity_roster("block_blue", "table")
    )
    refreshed_observation = SimpleNamespace(
        entities=_entity_roster(
            "block_blue",
            "block_green",
            "table",
        )
    )
    old_quality = object()
    refreshed_quality = object()
    initial_result = SimpleNamespace(
        full_request=SimpleNamespace(
            entities=_entity_roster(
                "block_blue",
                "block_green",
                "table",
            )
        )
    )
    refreshed_result = SimpleNamespace(
        full_request=initial_result.full_request
    )
    refreshed_image = tmp_path / "normalized-refreshed.png"
    recertification_observations = []
    refresh_calls = []

    def fake_recertify(**kwargs):
        recertification_observations.append(kwargs["observation"])
        if kwargs["observation"] is old_observation:
            return initial_result
        assert kwargs["observation"] is refreshed_observation
        assert kwargs["quality_context"] is refreshed_quality
        return refreshed_result

    def fake_visual_grounding(**kwargs):
        refresh_calls.append(kwargs)
        return SimpleNamespace(
            observation=refreshed_observation,
            relation_review_quality=refreshed_quality,
            normalized_image_path=refreshed_image,
            actual_vlm_calls=1,
        )

    monkeypatch.setattr(
        pipeline_module,
        "recertify_visual_grounding_observation",
        fake_recertify,
    )
    monkeypatch.setattr(
        pipeline_module,
        "run_visual_grounding_stage",
        fake_visual_grounding,
    )

    prepared = pipeline_module._prepare_visual_recertification(
        problem=object(),
        plan=[],
        contract=object(),
        policy=object(),
        observation=old_observation,
        quality_context=old_quality,
        instruction="Put both blocks in the drawer.",
        source_image_path=tmp_path / "scene.png",
        normalized_image_path=tmp_path / "normalized-old.png",
        agent=object(),
        output_directory=tmp_path / "refresh",
        max_attempts=2,
    )

    assert recertification_observations == [
        old_observation,
        refreshed_observation,
    ]
    assert len(refresh_calls) == 1
    assert refresh_calls[0]["run_relation_review"] is False
    assert refresh_calls[0]["max_attempts"] == 2
    assert prepared.result is refreshed_result
    assert prepared.observation is refreshed_observation
    assert prepared.quality_context is refreshed_quality
    assert prepared.normalized_image_path == refreshed_image
    assert prepared.missing_entity_ids == ["block_green"]
    assert prepared.region_refresh_attempted is True
    assert prepared.region_refresh_succeeded is True
    assert prepared.region_refresh_vlm_calls == 1


def test_visual_recertification_reuses_observation_for_complete_roster(
    tmp_path,
    monkeypatch,
):
    observation = SimpleNamespace(
        entities=_entity_roster("block_blue", "table")
    )
    quality = object()
    normalized_image = tmp_path / "normalized.png"
    recertification_result = SimpleNamespace(
        full_request=SimpleNamespace(
            entities=_entity_roster("block_blue", "table")
        )
    )
    recertification_calls = []

    def fake_recertify(**kwargs):
        recertification_calls.append(kwargs)
        return recertification_result

    def unexpected_visual_grounding(**kwargs):
        del kwargs
        raise AssertionError(
            "a complete observation roster must not refresh regions"
        )

    monkeypatch.setattr(
        pipeline_module,
        "recertify_visual_grounding_observation",
        fake_recertify,
    )
    monkeypatch.setattr(
        pipeline_module,
        "run_visual_grounding_stage",
        unexpected_visual_grounding,
    )

    prepared = pipeline_module._prepare_visual_recertification(
        problem=object(),
        plan=[],
        contract=object(),
        policy=object(),
        observation=observation,
        quality_context=quality,
        instruction="Put the blue block in the drawer.",
        source_image_path=tmp_path / "scene.png",
        normalized_image_path=normalized_image,
        agent=object(),
        output_directory=tmp_path / "refresh",
        max_attempts=2,
    )

    assert len(recertification_calls) == 1
    assert prepared.result is recertification_result
    assert prepared.observation is observation
    assert prepared.quality_context is quality
    assert prepared.normalized_image_path == normalized_image
    assert prepared.missing_entity_ids == []
    assert prepared.region_refresh_attempted is False
    assert prepared.region_refresh_succeeded is False
    assert prepared.region_refresh_vlm_calls == 0


def test_visual_recertification_rejects_incomplete_region_refresh(
    tmp_path,
    monkeypatch,
):
    old_observation = SimpleNamespace(
        entities=_entity_roster("block_blue", "table")
    )
    incomplete_refresh = SimpleNamespace(
        entities=_entity_roster("block_blue", "table")
    )
    quality = object()
    result = SimpleNamespace(
        full_request=SimpleNamespace(
            entities=_entity_roster(
                "block_blue",
                "block_green",
                "table",
            )
        )
    )
    recertification_calls = []

    def fake_recertify(**kwargs):
        recertification_calls.append(kwargs)
        return result

    def fake_visual_grounding(**kwargs):
        assert kwargs["run_relation_review"] is False
        return SimpleNamespace(
            observation=incomplete_refresh,
            relation_review_quality=object(),
            normalized_image_path=tmp_path / "incomplete.png",
            actual_vlm_calls=1,
        )

    monkeypatch.setattr(
        pipeline_module,
        "recertify_visual_grounding_observation",
        fake_recertify,
    )
    monkeypatch.setattr(
        pipeline_module,
        "run_visual_grounding_stage",
        fake_visual_grounding,
    )

    prepared = pipeline_module._prepare_visual_recertification(
        problem=object(),
        plan=[],
        contract=object(),
        policy=object(),
        observation=old_observation,
        quality_context=quality,
        instruction="Put both blocks in the drawer.",
        source_image_path=tmp_path / "scene.png",
        normalized_image_path=tmp_path / "old.png",
        agent=object(),
        output_directory=tmp_path / "refresh",
        max_attempts=2,
    )

    assert len(recertification_calls) == 1
    assert prepared.result is result
    assert prepared.observation is old_observation
    assert prepared.quality_context is quality
    assert prepared.missing_entity_ids == ["block_green"]
    assert prepared.region_refresh_attempted is True
    assert prepared.region_refresh_succeeded is False
    assert prepared.region_refresh_vlm_calls == 1
