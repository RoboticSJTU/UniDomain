"""Identity-chain regression tests for the Week-6 visual audit builder."""

import copy
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.build_week6_visual_audit import (  # noqa: E402
    CASES,
    DEFAULT_OUTPUT_RELATIVE,
    LIVE_ROOT_RELATIVE,
    AuditCase,
    _resolved_output_directory,
    _source_receipt,
    _validate_run_evaluation_binding,
    _verify_accepted_planner_artifacts,
    _verify_case_sources,
    _verify_region_source,
    _verify_relation_source,
)

from unidomain.online_repair.contract import (  # noqa: E402
    load_physical_contract,
)
from unidomain.online_repair.schemas import EvaluationBinding  # noqa: E402

pytestmark = pytest.mark.frozen

LIVE_ROOT = ROOT / LIVE_ROOT_RELATIVE
CONTRACT = load_physical_contract(
    ROOT / "data/online_repair/physical_semantic_contract_v1.json"
)


@pytest.mark.parametrize("case", CASES, ids=lambda case: case.task_id)
def test_real_audit_case_is_bound_to_week5_task_and_original_jpg(case):
    sources = _verify_case_sources(
        root=ROOT,
        live_root=LIVE_ROOT,
        case=case,
    )

    binding = EvaluationBinding.model_validate_json(
        sources.evaluation_binding_path.read_text(encoding="utf-8")
    )
    assert sources.source_task_image_path.suffix.lower() == ".jpg"
    assert sources.source_task_image_receipt == binding.image
    assert (
        sources.accepted_problem_receipt
        == _source_receipt(ROOT, sources.accepted_problem_path)
    )
    assert (
        sources.accepted_plan_receipt
        == _source_receipt(ROOT, sources.accepted_plan_path)
    )
    region = _verify_region_source(
        root=ROOT,
        case=case,
        sources=sources,
        contract=CONTRACT,
    )
    assert region.observation.producer == "gpt-4.1"
    assert region.actual_vlm_calls == (2 if case.task_index == 8 else 1)


@pytest.mark.parametrize(
    "binding",
    [
        {
            "phase": "regression85",
            "phase_index": 14,
            "task_id": "Combination-39",
        },
        {
            "phase": "failure15",
            "phase_index": 13,
            "task_id": "Combination-39",
        },
        {
            "phase": "failure15",
            "phase_index": 14,
            "task_id": "Combination-40",
        },
        {
            "phase": "failure15",
            "phase_index": True,
            "task_id": "Combination-39",
        },
    ],
)
def test_run_manifest_evaluation_binding_rejects_identity_mismatch(binding):
    case = next(case for case in CASES if case.task_id == "Combination-39")

    with pytest.raises(ValueError, match="evaluation_binding"):
        _validate_run_evaluation_binding(binding, case=case)


def test_accepted_plan_receipt_hash_is_verified():
    case = next(case for case in CASES if case.task_id == "Combination-39")
    live = LIVE_ROOT / f"task_{case.task_index:02d}"
    manifest = json.loads(
        (live / "run_manifest.json").read_text(encoding="utf-8")
    )
    tampered = copy.deepcopy(manifest)
    tampered["planner"]["artifacts"]["accepted_plan"]["sha256"] = "0" * 64

    with pytest.raises(ValueError, match="accepted_plan hash mismatch"):
        _verify_accepted_planner_artifacts(
            root=ROOT,
            live_directory=live,
            manifest=tampered,
            case=case,
        )


def test_unaccepted_week5_plan_is_rejected():
    case = next(case for case in CASES if case.task_id == "Combination-39")
    live = LIVE_ROOT / f"task_{case.task_index:02d}"
    manifest = json.loads(
        (live / "run_manifest.json").read_text(encoding="utf-8")
    )
    manifest["planner"]["plan_accepted"] = False

    with pytest.raises(ValueError, match="was not accepted"):
        _verify_accepted_planner_artifacts(
            root=ROOT,
            live_directory=live,
            manifest=manifest,
            case=case,
        )


def test_legacy_c8_unclosed_region_bundle_is_rejected():
    current = next(case for case in CASES if case.task_id == "Combination-8")
    legacy = AuditCase(
        task_index=current.task_index,
        task_id=current.task_id,
        frozen_visual_directory=(
            "outputs/online_repair/week6_v1/visual_four_v1/task_08"
        ),
        frozen_observation_name="observation.json",
    )
    sources = _verify_case_sources(
        root=ROOT,
        live_root=LIVE_ROOT,
        case=legacy,
    )

    with pytest.raises((FileNotFoundError, ValueError)):
        _verify_region_source(
            root=ROOT,
            case=legacy,
            sources=sources,
            contract=CONTRACT,
        )


def test_default_output_is_create_only_v5_location():
    assert DEFAULT_OUTPUT_RELATIVE == Path(
        "outputs/online_repair/week6_v1/final_four_v5"
    )
    assert _resolved_output_directory(
        repository_root=ROOT,
        output_directory=None,
    ) == ROOT / DEFAULT_OUTPUT_RELATIVE


@pytest.mark.parametrize(
    "case",
    [
        case
        for case in CASES
        if case.frozen_relation_observation is not None
    ],
    ids=lambda case: case.task_id,
)
def test_final_relation_sources_are_role_free_and_single_call(case):
    assert case.frozen_relation_observation is not None
    sources = _verify_case_sources(
        root=ROOT,
        live_root=LIVE_ROOT,
        case=case,
    )
    verified_relation = _verify_relation_source(
        root=ROOT,
        case=case,
        sources=sources,
        contract=CONTRACT,
    )
    assert verified_relation is not None
    assert verified_relation.actual_vlm_calls == 1
    relation_directory = (
        ROOT / case.frozen_relation_observation
    ).resolve().parent
    request = json.loads(
        (relation_directory / "request.json").read_text(encoding="utf-8")
    )
    assert request["schema_version"] == (
        "unidomain-relation-graph-request-v1"
    )
    assert all(
        set(entity) == {"object_id", "type_predicates"}
        for entity in request["entities"]
    )
    prompt = (
        relation_directory / "review_stage/prompt.txt"
    ).read_text(encoding="utf-8")
    assert "evidence_role" not in prompt
    assert "request_support_surfaces" not in prompt
    assert "competitor_context" not in prompt
    accounting = json.loads(
        (relation_directory / "call_accounting.json").read_text(
            encoding="utf-8"
        )
    )
    assert accounting["status"] == "COMPLETE"
    assert accounting["actual_vlm_calls"] == 1
