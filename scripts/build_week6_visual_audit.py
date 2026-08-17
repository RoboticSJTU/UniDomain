"""Build the immutable Week-6 audit from frozen GPT-4.1 observations.

This is evaluation tooling, not part of the task-ID-free runtime policy.  It
replays four explicitly selected Week-5 candidates through the current local
pixel producers, geometry certificate, selective relation-review gate, and
relation fusion.  No model call is made by this script.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Optional

from unidomain.online_repair.adaptive_color_regions import (
    merge_adaptive_color_observation,
    propose_adaptive_color_regions,
)
from unidomain.online_repair.adaptive_fixture_surfaces import (
    merge_adaptive_fixture_surfaces,
    propose_adaptive_fixture_surfaces,
)
from unidomain.online_repair.contract import (
    PhysicalSemanticContract,
    load_physical_contract,
)
from unidomain.online_repair.relation_graph_stage import (
    RelationGraphCallAccounting,
    RelationGraphObservation,
    RelationGraphObservationDraft,
    RelationGraphRequest,
    build_relation_graph_request,
    render_relation_graph_prompt,
    validate_relation_graph_context,
)
from unidomain.online_repair.schemas import (
    ArtifactReceipt,
    EvaluationBinding,
    FailureCohortManifest,
    PreparedFailureCohort,
    StrictModel,
)
from unidomain.online_repair.sexpr import (
    parse_plan_text,
    parse_problem_text,
)
from unidomain.online_repair.visual_grounding import (
    VisualGroundingObservation,
    build_visual_grounding_request,
    certify_visual_grounding,
    image_receipt,
    load_visual_grounding_policy,
)
from unidomain.online_repair.visual_relation_fusion import (
    assess_visual_relation_fusion_eligibility,
    fuse_visual_relation_evidence,
)
from unidomain.online_repair.visual_stage import (
    VisualGroundingObservationDraft,
    VisualRegionRequest,
    build_visual_region_request,
    normalize_visual_image,
    render_visual_region_prompt,
)


@dataclass(frozen=True)
class AuditCase:
    task_index: int
    task_id: str
    frozen_visual_directory: str
    frozen_observation_name: str
    frozen_relation_observation: Optional[str] = None


CASES = (
    AuditCase(
        task_index=8,
        task_id="Combination-8",
        frozen_visual_directory=(
            "outputs/online_repair/week6_v1/"
            "visual_task08_gpt41_provenance_v1"
        ),
        frozen_observation_name="vlm_observation.json",
    ),
    AuditCase(
        task_index=13,
        task_id="Combination-38",
        frozen_visual_directory=(
            "outputs/online_repair/week6_v1/grid_ab_task13_v1"
        ),
        frozen_observation_name="vlm_observation.json",
    ),
    AuditCase(
        task_index=14,
        task_id="Combination-39",
        frozen_visual_directory=(
            "outputs/online_repair/week6_v1/grid_ab_task14_v1"
        ),
        frozen_observation_name="vlm_observation.json",
        frozen_relation_observation=(
            "outputs/online_repair/week6_v1/"
            "relation_graph_sanitized_task14_v1/observation.json"
        ),
    ),
    AuditCase(
        task_index=15,
        task_id="Combination-40",
        frozen_visual_directory=(
            "outputs/online_repair/week6_v1/grid_ab_task15_v1"
        ),
        frozen_observation_name="vlm_observation.json",
        frozen_relation_observation=(
            "outputs/online_repair/week6_v1/"
            "relation_graph_sanitized_task15_v1/observation.json"
        ),
    ),
)

LIVE_ROOT_RELATIVE = Path(
    "outputs/online_repair/week5_v1/live_failure15_v8"
)
TASKS_MANIFEST_RELATIVE = Path("data/tasks/tasks.json")
DEFAULT_OUTPUT_RELATIVE = Path(
    "outputs/online_repair/week6_v1/final_four_v5"
)


@dataclass(frozen=True)
class VerifiedAuditSources:
    """Receipt-verified source paths for one selected evaluation case."""

    run_manifest_path: Path
    run_manifest_receipt: ArtifactReceipt
    prepared_manifest_path: Path
    prepared_manifest_receipt: ArtifactReceipt
    cohort_manifest_path: Path
    cohort_manifest_receipt: ArtifactReceipt
    tasks_manifest_path: Path
    tasks_manifest_receipt: ArtifactReceipt
    evaluation_binding_path: Path
    evaluation_binding_receipt: ArtifactReceipt
    source_task_image_path: Path
    source_task_image_receipt: ArtifactReceipt
    accepted_problem_path: Path
    accepted_problem_receipt: ArtifactReceipt
    accepted_plan_path: Path
    accepted_plan_receipt: ArtifactReceipt
    frozen_visual_directory: Path
    frozen_normalized_image_path: Path
    frozen_observation_path: Path


@dataclass(frozen=True)
class VerifiedRelationSources:
    """Preflight-verified relation-stage evidence and provenance paths."""

    source_directory: Path
    request_path: Path
    observation_path: Path
    call_accounting_path: Path
    prompt_path: Path
    inference_view_path: Path
    stage_manifest_path: Path
    validated_path: Path
    observation: RelationGraphObservation
    actual_vlm_calls: int


@dataclass(frozen=True)
class VerifiedRegionSources:
    """Preflight-verified region-stage evidence and provenance paths."""

    source_directory: Path
    normalized_image_path: Path
    coordinate_grid_path: Path
    region_request_path: Path
    observation_path: Path
    call_accounting_path: Path
    prompt_path: Path
    inference_view_path: Path
    stage_manifest_path: Path
    validated_path: Path
    observation: VisualGroundingObservation
    actual_vlm_calls: int


def _canonical_json(value: object) -> str:
    return (
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


def _write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8") as stream:
        stream.write(_canonical_json(value))


def _write_model(path: Path, value: StrictModel) -> None:
    _write_json(path, value.model_dump(mode="json"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_receipt(root: Path, path: Path) -> ArtifactReceipt:
    resolved_root = root.resolve()
    resolved_path = path.resolve()
    if not resolved_path.is_relative_to(resolved_root):
        raise ValueError(f"artifact is outside repository: {path}")
    if not resolved_path.is_file():
        raise FileNotFoundError(resolved_path)
    return ArtifactReceipt(
        path=resolved_path.relative_to(resolved_root).as_posix(),
        sha256=_sha256(resolved_path),
    )


def _read_json_object(path: Path, *, label: str) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"{label} is not readable JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be a JSON object: {path}")
    return value


def _parse_artifact_receipt(
    value: object,
    *,
    label: str,
) -> ArtifactReceipt:
    try:
        return ArtifactReceipt.model_validate(value)
    except ValueError as error:
        raise ValueError(f"{label} is not a valid artifact receipt") from error


def _resolve_verified_receipt(
    *,
    root: Path,
    receipt: ArtifactReceipt,
    label: str,
    expected_path: Optional[Path] = None,
) -> Path:
    resolved_root = root.resolve()
    path = (resolved_root / receipt.path).resolve()
    if not path.is_relative_to(resolved_root):
        raise ValueError(f"{label} resolves outside the repository")
    if expected_path is not None and path != expected_path.resolve():
        raise ValueError(
            f"{label} path mismatch: expected {expected_path.resolve()}, "
            f"received {path}"
        )
    if not path.is_file():
        raise FileNotFoundError(path)
    actual_hash = _sha256(path)
    if actual_hash != receipt.sha256:
        raise ValueError(
            f"{label} hash mismatch: expected {receipt.sha256}, "
            f"received {actual_hash}"
        )
    return path


def _verified_stage_receipt_path(
    *,
    stage_directory: Path,
    value: object,
    label: str,
    expected_path: Optional[Path] = None,
) -> Path:
    receipt = _parse_artifact_receipt(value, label=label)
    path = (stage_directory / receipt.path).resolve()
    if not path.is_relative_to(stage_directory.resolve()):
        raise ValueError(f"{label} resolves outside its stage directory")
    if expected_path is not None and path != expected_path.resolve():
        raise ValueError(
            f"{label} path mismatch: expected {expected_path.resolve()}, "
            f"received {path}"
        )
    if not path.is_file():
        raise FileNotFoundError(path)
    if _sha256(path) != receipt.sha256:
        raise ValueError(f"{label} hash mismatch")
    return path


def _verify_structured_stage_manifest(
    *,
    stage_directory: Path,
    expected_model: str,
    expected_input_path: Path,
    expected_prompt_path: Path,
    expected_prompt_text: str,
    expected_image_path: Path,
    expected_validated_path: Path,
    label: str,
) -> int:
    manifest_path = stage_directory / "stage_manifest.json"
    manifest = _read_json_object(
        manifest_path,
        label=f"{label} stage manifest",
    )
    if manifest.get("schema_version") != "unidomain-structured-stage-run-v1":
        raise ValueError(f"{label}: unexpected structured-stage schema")
    if manifest.get("model") != expected_model:
        raise ValueError(f"{label}: structured-stage model mismatch")
    if manifest.get("sampling") != {"temperature": 0.0}:
        raise ValueError(f"{label}: structured-stage sampling mismatch")

    _verified_stage_receipt_path(
        stage_directory=stage_directory,
        value=manifest.get("input"),
        label=f"{label} inference input",
        expected_path=expected_input_path,
    )
    _verified_stage_receipt_path(
        stage_directory=stage_directory,
        value=manifest.get("prompt"),
        label=f"{label} prompt",
        expected_path=expected_prompt_path,
    )
    _verified_stage_receipt_path(
        stage_directory=stage_directory,
        value=manifest.get("schema"),
        label=f"{label} schema",
        expected_path=stage_directory / "schema.json",
    )
    _verified_stage_receipt_path(
        stage_directory=stage_directory,
        value=manifest.get("validated"),
        label=f"{label} validated output",
        expected_path=expected_validated_path,
    )
    if expected_prompt_path.read_text(encoding="utf-8") != expected_prompt_text:
        raise ValueError(f"{label}: frozen prompt differs from current renderer")
    if manifest.get("image_sha256") != _sha256(expected_image_path):
        raise ValueError(f"{label}: structured-stage image hash mismatch")

    accepted_attempt = manifest.get("accepted_attempt")
    attempts = manifest.get("attempts")
    if (
        type(accepted_attempt) is not int
        or accepted_attempt < 1
        or not isinstance(attempts, list)
        or len(attempts) != accepted_attempt
    ):
        raise ValueError(f"{label}: invalid accepted-attempt accounting")

    final_record: Optional[dict[str, object]] = None
    for attempt_index, attempt_receipt in enumerate(attempts, start=1):
        record_path = _verified_stage_receipt_path(
            stage_directory=stage_directory,
            value=attempt_receipt,
            label=f"{label} attempt {attempt_index} record",
            expected_path=(
                stage_directory
                / f"attempt_{attempt_index:02d}_record.json"
            ),
        )
        record = _read_json_object(
            record_path,
            label=f"{label} attempt {attempt_index} record",
        )
        if record.get("attempt") != attempt_index:
            raise ValueError(f"{label}: attempt index mismatch")
        for receipt_name in (
            "agent_response",
            "attempt_prompt",
            "validated_candidate",
            "validated",
        ):
            if receipt_name in record:
                _verified_stage_receipt_path(
                    stage_directory=stage_directory,
                    value=record[receipt_name],
                    label=(
                        f"{label} attempt {attempt_index} "
                        f"{receipt_name}"
                    ),
                )
        final_record = record

    assert final_record is not None
    if (
        final_record.get("status") != "valid"
        or final_record.get("validated") != manifest.get("validated")
    ):
        raise ValueError(
            f"{label}: accepted attempt is not the validated stage output"
        )
    return accepted_attempt


def _validate_run_evaluation_binding(
    value: object,
    *,
    case: AuditCase,
) -> None:
    if not isinstance(value, dict):
        raise ValueError(
            f"{case.task_id}: run manifest evaluation_binding must be an object"
        )
    if set(value) != {"phase", "phase_index", "task_id"}:
        raise ValueError(
            f"{case.task_id}: run manifest evaluation_binding fields mismatch"
        )
    phase_index = value.get("phase_index")
    if type(phase_index) is not int:
        raise ValueError(
            f"{case.task_id}: evaluation_binding phase_index must be an integer"
        )
    expected = {
        "phase": "failure15",
        "phase_index": case.task_index,
        "task_id": case.task_id,
    }
    if value != expected:
        raise ValueError(
            f"{case.task_id}: run manifest evaluation_binding mismatch: "
            f"expected {expected}, received {value}"
        )


def _verify_accepted_planner_artifacts(
    *,
    root: Path,
    live_directory: Path,
    manifest: Mapping[str, object],
    case: AuditCase,
) -> tuple[Path, ArtifactReceipt, Path, ArtifactReceipt]:
    planner = manifest.get("planner")
    if not isinstance(planner, dict):
        raise ValueError(f"{case.task_id}: run manifest planner must be an object")
    if planner.get("plan_accepted") is not True:
        raise ValueError(f"{case.task_id}: Week-5 plan was not accepted")
    artifacts = planner.get("artifacts")
    if not isinstance(artifacts, dict):
        raise ValueError(
            f"{case.task_id}: planner artifacts must be an object"
        )
    problem_receipt = _parse_artifact_receipt(
        artifacts.get("accepted_problem"),
        label=f"{case.task_id} accepted_problem",
    )
    plan_receipt = _parse_artifact_receipt(
        artifacts.get("accepted_plan"),
        label=f"{case.task_id} accepted_plan",
    )
    problem_path = _resolve_verified_receipt(
        root=root,
        receipt=problem_receipt,
        label=f"{case.task_id} accepted_problem",
        expected_path=live_directory / "accepted_problem.pddl",
    )
    plan_path = _resolve_verified_receipt(
        root=root,
        receipt=plan_receipt,
        label=f"{case.task_id} accepted_plan",
        expected_path=live_directory / "accepted_plan.txt",
    )
    return problem_path, problem_receipt, plan_path, plan_receipt


def _safe_task_image_path(
    *,
    root: Path,
    tasks_manifest_path: Path,
    task_id: str,
    task_entry: object,
) -> Path:
    if not isinstance(task_entry, dict):
        raise ValueError(f"{task_id}: tasks manifest entry must be an object")
    relative_value = task_entry.get("path")
    if not isinstance(relative_value, str) or not relative_value:
        raise ValueError(f"{task_id}: tasks manifest image path is invalid")
    relative_path = Path(relative_value)
    if (
        relative_path.is_absolute()
        or ".." in relative_path.parts
        or relative_path.suffix.lower() != ".jpg"
    ):
        raise ValueError(
            f"{task_id}: tasks manifest must identify a safe JPG path"
        )
    tasks_directory = tasks_manifest_path.parent.resolve()
    image_path = (tasks_directory / relative_path).resolve()
    if not image_path.is_relative_to(tasks_directory):
        raise ValueError(f"{task_id}: source task image escapes data/tasks")
    if not image_path.is_relative_to(root.resolve()):
        raise ValueError(f"{task_id}: source task image escapes repository")
    if not image_path.is_file():
        raise FileNotFoundError(image_path)
    return image_path


def _verify_frozen_normalization(
    *,
    source_task_image_path: Path,
    frozen_normalized_image_path: Path,
    task_id: str,
) -> None:
    if not frozen_normalized_image_path.is_file():
        raise FileNotFoundError(frozen_normalized_image_path)
    with tempfile.TemporaryDirectory(prefix="unidomain-week6-normalize-") as temporary:
        replay_path = Path(temporary) / "normalized_image.png"
        replay_receipt = normalize_visual_image(
            source_path=source_task_image_path,
            output_path=replay_path,
        )
        frozen_receipt = image_receipt(frozen_normalized_image_path)
        if replay_receipt != frozen_receipt:
            raise ValueError(
                f"{task_id}: normalized image receipt disagrees with frozen evidence"
            )
        if replay_path.read_bytes() != frozen_normalized_image_path.read_bytes():
            raise ValueError(
                f"{task_id}: normalized image bytes disagree with frozen evidence"
            )


def _verify_case_sources(
    *,
    root: Path,
    live_root: Path,
    case: AuditCase,
) -> VerifiedAuditSources:
    live = live_root / f"task_{case.task_index:02d}"
    run_manifest_path = live / "run_manifest.json"
    manifest = _read_json_object(
        run_manifest_path,
        label=f"{case.task_id} Week-5 run manifest",
    )
    _validate_run_evaluation_binding(
        manifest.get("evaluation_binding"),
        case=case,
    )
    (
        problem_path,
        problem_receipt,
        plan_path,
        plan_receipt,
    ) = _verify_accepted_planner_artifacts(
        root=root,
        live_directory=live,
        manifest=manifest,
        case=case,
    )

    prepared_receipt = _parse_artifact_receipt(
        manifest.get("prepared_manifest"),
        label=f"{case.task_id} prepared_manifest",
    )
    prepared_path = _resolve_verified_receipt(
        root=root,
        receipt=prepared_receipt,
        label=f"{case.task_id} prepared_manifest",
    )
    try:
        prepared = PreparedFailureCohort.model_validate_json(
            prepared_path.read_text(encoding="utf-8")
        )
    except ValueError as error:
        raise ValueError(
            f"{case.task_id}: prepared manifest failed schema validation"
        ) from error
    if case.task_index > len(prepared.prepared_tasks):
        raise ValueError(
            f"{case.task_id}: phase_index is outside the prepared task roster"
        )
    prepared_task = prepared.prepared_tasks[case.task_index - 1]
    if prepared_task.evaluation_task_id != case.task_id:
        raise ValueError(
            f"{case.task_id}: prepared task at phase_index "
            f"{case.task_index} is {prepared_task.evaluation_task_id}"
        )
    binding_receipt = prepared_task.artifacts.get("evaluation_binding")
    if binding_receipt is None:
        raise ValueError(
            f"{case.task_id}: prepared task lacks evaluation_binding receipt"
        )
    bundle_relative = Path(prepared_task.bundle_directory)
    if (
        bundle_relative.is_absolute()
        or ".." in bundle_relative.parts
        or not prepared_task.bundle_directory
    ):
        raise ValueError(
            f"{case.task_id}: prepared bundle directory is unsafe"
        )
    binding_path = _resolve_verified_receipt(
        root=root,
        receipt=binding_receipt,
        label=f"{case.task_id} evaluation_binding",
        expected_path=(
            root / bundle_relative / "evaluation_binding.json"
        ),
    )
    try:
        binding = EvaluationBinding.model_validate_json(
            binding_path.read_text(encoding="utf-8")
        )
    except ValueError as error:
        raise ValueError(
            f"{case.task_id}: evaluation binding failed schema validation"
        ) from error
    if binding.task_id != case.task_id:
        raise ValueError(
            f"{case.task_id}: evaluation binding task_id is {binding.task_id}"
        )

    cohort_receipt = prepared.cohort_manifest
    cohort_path = _resolve_verified_receipt(
        root=root,
        receipt=cohort_receipt,
        label=f"{case.task_id} cohort_manifest",
    )
    try:
        cohort = FailureCohortManifest.model_validate_json(
            cohort_path.read_text(encoding="utf-8")
        )
    except ValueError as error:
        raise ValueError(
            f"{case.task_id}: cohort manifest failed schema validation"
        ) from error
    if cohort.cohort_id != prepared.cohort_id:
        raise ValueError(
            f"{case.task_id}: prepared/cohort manifest IDs disagree"
        )
    failure_phase = next(
        phase
        for phase in prepared.evaluation_phases
        if phase.phase_id == "failure15"
    )
    if cohort.task_ids != failure_phase.task_ids:
        raise ValueError(
            f"{case.task_id}: cohort and prepared failure15 rosters disagree"
        )

    tasks_receipt = cohort.tasks_manifest
    tasks_path = _resolve_verified_receipt(
        root=root,
        receipt=tasks_receipt,
        label=f"{case.task_id} tasks_manifest",
        expected_path=root / TASKS_MANIFEST_RELATIVE,
    )
    tasks = _read_json_object(tasks_path, label="tasks manifest")
    if case.task_id not in tasks:
        raise ValueError(f"{case.task_id}: task ID is absent from tasks manifest")
    source_image_path = _safe_task_image_path(
        root=root,
        tasks_manifest_path=tasks_path,
        task_id=case.task_id,
        task_entry=tasks[case.task_id],
    )
    source_image_receipt = _source_receipt(root, source_image_path)
    if source_image_receipt != binding.image:
        raise ValueError(
            f"{case.task_id}: tasks manifest image disagrees with "
            "evaluation binding receipt"
        )

    frozen_visual = (root / case.frozen_visual_directory).resolve()
    if not frozen_visual.is_relative_to(root.resolve()):
        raise ValueError(f"{case.task_id}: frozen visual path escapes repository")
    frozen_image = frozen_visual / "normalized_image.png"
    frozen_observation = frozen_visual / case.frozen_observation_name
    if not frozen_observation.is_file():
        raise FileNotFoundError(frozen_observation)
    _verify_frozen_normalization(
        source_task_image_path=source_image_path,
        frozen_normalized_image_path=frozen_image,
        task_id=case.task_id,
    )

    return VerifiedAuditSources(
        run_manifest_path=run_manifest_path,
        run_manifest_receipt=_source_receipt(root, run_manifest_path),
        prepared_manifest_path=prepared_path,
        prepared_manifest_receipt=prepared_receipt,
        cohort_manifest_path=cohort_path,
        cohort_manifest_receipt=cohort_receipt,
        tasks_manifest_path=tasks_path,
        tasks_manifest_receipt=tasks_receipt,
        evaluation_binding_path=binding_path,
        evaluation_binding_receipt=binding_receipt,
        source_task_image_path=source_image_path,
        source_task_image_receipt=source_image_receipt,
        accepted_problem_path=problem_path,
        accepted_problem_receipt=problem_receipt,
        accepted_plan_path=plan_path,
        accepted_plan_receipt=plan_receipt,
        frozen_visual_directory=frozen_visual,
        frozen_normalized_image_path=frozen_image,
        frozen_observation_path=frozen_observation,
    )


def _verify_region_source(
    *,
    root: Path,
    case: AuditCase,
    sources: VerifiedAuditSources,
    contract: PhysicalSemanticContract,
) -> VerifiedRegionSources:
    source_directory = sources.frozen_visual_directory.resolve()
    if not source_directory.is_relative_to(root.resolve()):
        raise ValueError(
            f"{case.task_id}: region source escapes repository"
        )
    normalized_image_path = sources.frozen_normalized_image_path
    coordinate_grid_path = source_directory / "coordinate_grid.png"
    region_request_path = source_directory / "region_request.json"
    observation_path = sources.frozen_observation_path
    call_accounting_path = source_directory / "call_accounting.json"
    stage_directory = source_directory / "region_stage"
    prompt_path = stage_directory / "prompt.txt"
    inference_view_path = stage_directory / "inference_view.json"
    stage_manifest_path = stage_directory / "stage_manifest.json"
    validated_path = stage_directory / "validated.json"
    required_paths = (
        normalized_image_path,
        coordinate_grid_path,
        region_request_path,
        observation_path,
        call_accounting_path,
        prompt_path,
        inference_view_path,
        stage_manifest_path,
        validated_path,
    )
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    problem = parse_problem_text(
        sources.accepted_problem_path.read_text(encoding="utf-8")
    )
    plan = parse_plan_text(
        sources.accepted_plan_path.read_text(encoding="utf-8")
    )
    visual_request = build_visual_grounding_request(
        problem=problem,
        plan=plan,
        contract=contract,
        image=image_receipt(normalized_image_path),
        gravity_axis="positive_y",
    )
    expected_region_request = build_visual_region_request(visual_request)
    region_request = VisualRegionRequest.model_validate_json(
        region_request_path.read_text(encoding="utf-8")
    )
    inference_view = VisualRegionRequest.model_validate_json(
        inference_view_path.read_text(encoding="utf-8")
    )
    if region_request != expected_region_request:
        raise ValueError(
            f"{case.task_id}: frozen region request mismatch"
        )
    if inference_view != expected_region_request:
        raise ValueError(
            f"{case.task_id}: frozen region inference view mismatch"
        )
    if region_request_path.read_bytes() != inference_view_path.read_bytes():
        raise ValueError(
            f"{case.task_id}: region request and inference bytes differ"
        )

    accepted_attempt = _verify_structured_stage_manifest(
        stage_directory=stage_directory,
        expected_model="gpt-4.1",
        expected_input_path=inference_view_path,
        expected_prompt_path=prompt_path,
        expected_prompt_text=render_visual_region_prompt(
            expected_region_request,
            coordinate_grid=True,
        ),
        expected_image_path=coordinate_grid_path,
        expected_validated_path=validated_path,
        label=f"{case.task_id} region",
    )
    draft = VisualGroundingObservationDraft.model_validate_json(
        validated_path.read_text(encoding="utf-8")
    )
    expected_observation = VisualGroundingObservation(
        schema_version="unidomain-visual-grounding-observation-v1",
        image=draft.image,
        gravity_axis=draft.gravity_axis,
        producer="gpt-4.1",
        entities=draft.entities,
        floor_surfaces=draft.floor_surfaces,
    )
    observation = VisualGroundingObservation.model_validate_json(
        observation_path.read_text(encoding="utf-8")
    )
    if observation != expected_observation:
        raise ValueError(
            f"{case.task_id}: runtime observation is not derived from "
            "the accepted GPT-4.1 draft"
        )

    accounting = _read_json_object(
        call_accounting_path,
        label=f"{case.task_id} region call accounting",
    )
    if accounting.get("actual_vlm_calls") != accepted_attempt:
        raise ValueError(
            f"{case.task_id}: region call count disagrees with attempts"
        )
    if accounting.get("coordinate_grid_used") is not True:
        raise ValueError(
            f"{case.task_id}: frozen region evidence lacks coordinate grid"
        )

    return VerifiedRegionSources(
        source_directory=source_directory,
        normalized_image_path=normalized_image_path,
        coordinate_grid_path=coordinate_grid_path,
        region_request_path=region_request_path,
        observation_path=observation_path,
        call_accounting_path=call_accounting_path,
        prompt_path=prompt_path,
        inference_view_path=inference_view_path,
        stage_manifest_path=stage_manifest_path,
        validated_path=validated_path,
        observation=observation,
        actual_vlm_calls=accepted_attempt,
    )


def _verify_relation_source(
    *,
    root: Path,
    case: AuditCase,
    sources: VerifiedAuditSources,
    contract: PhysicalSemanticContract,
) -> Optional[VerifiedRelationSources]:
    if case.frozen_relation_observation is None:
        return None

    resolved_root = root.resolve()
    observation_path = (
        resolved_root / case.frozen_relation_observation
    ).resolve()
    if not observation_path.is_relative_to(resolved_root):
        raise ValueError(
            f"{case.task_id}: relation observation escapes repository"
        )
    source_directory = observation_path.parent
    request_path = source_directory / "request.json"
    call_accounting_path = source_directory / "call_accounting.json"
    prompt_path = source_directory / "review_stage/prompt.txt"
    inference_view_path = (
        source_directory / "review_stage/inference_view.json"
    )
    stage_manifest_path = (
        source_directory / "review_stage/stage_manifest.json"
    )
    validated_path = source_directory / "review_stage/validated.json"
    required_paths = (
        observation_path,
        request_path,
        call_accounting_path,
        prompt_path,
        inference_view_path,
        stage_manifest_path,
        validated_path,
    )
    for path in required_paths:
        if not path.is_file():
            raise FileNotFoundError(path)

    problem = parse_problem_text(
        sources.accepted_problem_path.read_text(encoding="utf-8")
    )
    plan = parse_plan_text(
        sources.accepted_plan_path.read_text(encoding="utf-8")
    )
    visual_request = build_visual_grounding_request(
        problem=problem,
        plan=plan,
        contract=contract,
        image=image_receipt(sources.frozen_normalized_image_path),
        gravity_axis="positive_y",
    )
    expected_request = build_relation_graph_request(
        build_visual_region_request(visual_request)
    )
    relation_request = RelationGraphRequest.model_validate_json(
        request_path.read_text(encoding="utf-8")
    )
    inference_view = RelationGraphRequest.model_validate_json(
        inference_view_path.read_text(encoding="utf-8")
    )
    if relation_request != expected_request:
        raise ValueError(
            f"{case.task_id}: relation request is not the exact role-free "
            "entity request"
        )
    if inference_view != expected_request:
        raise ValueError(
            f"{case.task_id}: relation inference view mismatch"
        )
    if request_path.read_bytes() != inference_view_path.read_bytes():
        raise ValueError(
            f"{case.task_id}: relation request and inference bytes differ"
        )

    accepted_attempt = _verify_structured_stage_manifest(
        stage_directory=source_directory / "review_stage",
        expected_model="gpt-4.1",
        expected_input_path=inference_view_path,
        expected_prompt_path=prompt_path,
        expected_prompt_text=render_relation_graph_prompt(
            expected_request
        ),
        expected_image_path=sources.frozen_normalized_image_path,
        expected_validated_path=validated_path,
        label=f"{case.task_id} relation",
    )
    draft = RelationGraphObservationDraft.model_validate_json(
        validated_path.read_text(encoding="utf-8")
    )
    expected_observation = RelationGraphObservation(
        schema_version="unidomain-relation-graph-observation-v1",
        image=draft.image,
        gravity_axis=draft.gravity_axis,
        producer="gpt-4.1",
        assignments=draft.assignments,
    )
    observation = RelationGraphObservation.model_validate_json(
        observation_path.read_text(encoding="utf-8")
    )
    if observation != expected_observation:
        raise ValueError(
            f"{case.task_id}: runtime relation observation is not derived "
            "from the accepted GPT-4.1 draft"
        )
    context_feedback = validate_relation_graph_context(
        request=expected_request,
        observation=draft,
    )
    if context_feedback:
        raise ValueError(
            f"{case.task_id}: relation observation context failed: "
            + "; ".join(context_feedback)
        )

    accounting = RelationGraphCallAccounting.model_validate_json(
        call_accounting_path.read_text(encoding="utf-8")
    )
    if (
        accounting.status != "COMPLETE"
        or accounting.model != "gpt-4.1"
        or accounting.actual_vlm_calls != accepted_attempt
        or accounting.image != expected_request.image
    ):
        raise ValueError(
            f"{case.task_id}: relation call accounting mismatch"
        )
    expected_artifacts = {
        "request": request_path,
        "observation": observation_path,
        "stage_manifest": stage_manifest_path,
    }
    for name, expected_path in expected_artifacts.items():
        artifact = accounting.artifacts.get(name)
        if artifact is None:
            raise ValueError(
                f"{case.task_id}: relation accounting lacks {name}"
            )
        if artifact.path != expected_path.relative_to(
            source_directory
        ).as_posix():
            raise ValueError(
                f"{case.task_id}: relation {name} path mismatch"
            )
        if artifact.sha256 != _sha256(expected_path):
            raise ValueError(
                f"{case.task_id}: relation {name} hash mismatch"
            )

    return VerifiedRelationSources(
        source_directory=source_directory,
        request_path=request_path,
        observation_path=observation_path,
        call_accounting_path=call_accounting_path,
        prompt_path=prompt_path,
        inference_view_path=inference_view_path,
        stage_manifest_path=stage_manifest_path,
        validated_path=validated_path,
        observation=observation,
        actual_vlm_calls=accepted_attempt,
    )


def _workspace_object_id(region_request) -> Optional[str]:
    table_ids = [
        entity.object_id
        for entity in region_request.entities
        if "table" in entity.type_predicates
    ]
    return table_ids[0] if len(table_ids) == 1 else None


def _nonpass_claims(certificate) -> list[dict[str, object]]:
    return [
        {
            "claim_id": result.claim_id,
            "status": result.status,
            "issue_codes": [issue.code for issue in result.issues],
        }
        for result in certificate.claim_results
        if result.status != "PASS"
    ]


def _resolved_output_directory(
    *,
    repository_root: Path,
    output_directory: Optional[Path],
) -> Path:
    root = repository_root.expanduser().resolve()
    if output_directory is None:
        return root / DEFAULT_OUTPUT_RELATIVE
    return output_directory.expanduser().resolve()


def build_audit(
    *,
    repository_root: Path,
    output_directory: Optional[Path] = None,
) -> None:
    root = repository_root.expanduser().resolve()
    output = _resolved_output_directory(
        repository_root=root,
        output_directory=output_directory,
    )
    if not output.is_relative_to(root):
        raise ValueError("output directory must be inside the repository")

    contract = load_physical_contract(
        root / "data/online_repair/physical_semantic_contract_v1.json"
    )
    policy = load_visual_grounding_policy()
    live_root = root / LIVE_ROOT_RELATIVE
    verified_sources = [
        _verify_case_sources(root=root, live_root=live_root, case=case)
        for case in CASES
    ]
    verified_region_sources = [
        _verify_region_source(
            root=root,
            case=case,
            sources=sources,
            contract=contract,
        )
        for case, sources in zip(CASES, verified_sources, strict=True)
    ]
    verified_relation_sources = [
        _verify_relation_source(
            root=root,
            case=case,
            sources=sources,
            contract=contract,
        )
        for case, sources in zip(CASES, verified_sources, strict=True)
    ]

    # Create-only publication happens after every identity and image binding has
    # passed, so a mismatch cannot leave a misleading partial audit directory.
    output.mkdir(parents=True, exist_ok=False)
    rows = []

    for case, sources, region_sources, relation_sources in zip(
        CASES,
        verified_sources,
        verified_region_sources,
        verified_relation_sources,
        strict=True,
    ):
        case_output = output / f"task_{case.task_index:02d}"
        case_output.mkdir()

        normalized_image = case_output / "normalized_image.png"
        receipt = normalize_visual_image(
            source_path=sources.source_task_image_path,
            output_path=normalized_image,
        )
        if (
            receipt
            != image_receipt(sources.frozen_normalized_image_path)
            or normalized_image.read_bytes()
            != sources.frozen_normalized_image_path.read_bytes()
        ):
            raise ValueError(
                f"{case.task_id}: published normalization disagrees "
                "with frozen evidence"
            )
        problem = parse_problem_text(
            sources.accepted_problem_path.read_text(encoding="utf-8")
        )
        plan = parse_plan_text(
            sources.accepted_plan_path.read_text(encoding="utf-8")
        )
        request = build_visual_grounding_request(
            problem=problem,
            plan=plan,
            contract=contract,
            image=receipt,
            gravity_axis="positive_y",
        )
        region_request = build_visual_region_request(request)
        vlm_observation = region_sources.observation
        if (
            vlm_observation.image != receipt
            or vlm_observation.gravity_axis != request.gravity_axis
        ):
            raise ValueError(
                f"{case.task_id}: frozen observation context mismatch"
            )
        requested_ids = {
            entity.object_id for entity in region_request.entities
        }
        observed_ids = {
            entity.object_id for entity in vlm_observation.entities
        }
        if requested_ids != observed_ids:
            raise ValueError(
                f"{case.task_id}: frozen observation roster mismatch"
            )

        _write_model(case_output / "request.json", request)
        _write_model(case_output / "region_request.json", region_request)
        _write_model(
            case_output / "vlm_observation.json",
            vlm_observation,
        )
        adaptive_color = propose_adaptive_color_regions(
            image=normalized_image,
            request=region_request,
        )
        _write_model(
            case_output / "adaptive_color_regions.json",
            adaptive_color,
        )
        observation = merge_adaptive_color_observation(
            base=vlm_observation,
            adaptive=adaptive_color,
            workspace_object_id=_workspace_object_id(region_request),
        )
        _write_model(
            case_output / "color_anchored_observation.json",
            observation,
        )
        adaptive_fixture = propose_adaptive_fixture_surfaces(
            image=normalized_image,
            request=region_request,
            base=observation,
        )
        _write_model(
            case_output / "adaptive_fixture_surfaces.json",
            adaptive_fixture,
        )
        observation = merge_adaptive_fixture_surfaces(
            base=observation,
            adaptive=adaptive_fixture,
        )
        _write_model(case_output / "observation.json", observation)

        geometry = certify_visual_grounding(
            request=request,
            observation=observation,
            policy=policy,
        )
        _write_model(case_output / "geometry_certificate.json", geometry)
        eligibility = assess_visual_relation_fusion_eligibility(
            request=request,
            base_certificate=geometry,
            policy=policy,
        )
        _write_model(
            case_output / "relation_review_eligibility.json",
            eligibility,
        )

        final_certificate = geometry
        fusion = None
        relation_calls = 0
        if relation_sources is not None:
            relation = relation_sources.observation
            _write_model(
                case_output / "relation_observation.json",
                relation,
            )
            relation_calls = relation_sources.actual_vlm_calls
            if eligibility.should_run_relation_review:
                fusion = fuse_visual_relation_evidence(
                    request=request,
                    base_certificate=geometry,
                    policy=policy,
                    relation_observation=relation,
                )
                _write_model(case_output / "relation_fusion.json", fusion)
                final_certificate = fusion.final_certificate

        _write_model(
            case_output / "certificate.json",
            final_certificate,
        )
        region_calls = region_sources.actual_vlm_calls
        source_artifacts = {
            "week5_run_manifest": sources.run_manifest_receipt,
            "prepared_manifest": sources.prepared_manifest_receipt,
            "cohort_manifest": sources.cohort_manifest_receipt,
            "tasks_manifest": sources.tasks_manifest_receipt,
            "evaluation_binding": sources.evaluation_binding_receipt,
            "source_task_image": sources.source_task_image_receipt,
            "accepted_problem": sources.accepted_problem_receipt,
            "accepted_plan": sources.accepted_plan_receipt,
            "normalized_image": _source_receipt(
                root,
                sources.frozen_normalized_image_path,
            ),
            "vlm_observation": _source_receipt(
                root,
                region_sources.observation_path,
            ),
            "region_request": _source_receipt(
                root,
                region_sources.region_request_path,
            ),
            "region_call_accounting": _source_receipt(
                root,
                region_sources.call_accounting_path,
            ),
            "region_coordinate_grid": _source_receipt(
                root,
                region_sources.coordinate_grid_path,
            ),
            "region_stage_prompt": _source_receipt(
                root,
                region_sources.prompt_path,
            ),
            "region_stage_inference_view": _source_receipt(
                root,
                region_sources.inference_view_path,
            ),
            "region_stage_manifest": _source_receipt(
                root,
                region_sources.stage_manifest_path,
            ),
            "region_stage_validated": _source_receipt(
                root,
                region_sources.validated_path,
            ),
        }
        if relation_sources is not None:
            relation_artifact_paths = {
                "relation_request": relation_sources.request_path,
                "relation_observation": relation_sources.observation_path,
                "relation_call_accounting": (
                    relation_sources.call_accounting_path
                ),
                "relation_stage_prompt": relation_sources.prompt_path,
                "relation_stage_inference_view": (
                    relation_sources.inference_view_path
                ),
                "relation_stage_manifest": (
                    relation_sources.stage_manifest_path
                ),
                "relation_stage_validated": (
                    relation_sources.validated_path
                ),
            }
            source_artifacts.update(
                {
                    name: _source_receipt(root, path)
                    for name, path in relation_artifact_paths.items()
                }
            )
        accounting = {
            "schema_version": "unidomain-week6-evidence-replay-v2",
            "evaluation_mode": (
                "deterministic_replay_of_frozen_gpt41_evidence"
            ),
            "new_vlm_calls": 0,
            "frozen_region_vlm_calls": region_calls,
            "frozen_relation_graph_vlm_calls": relation_calls,
            "frozen_total_vlm_calls": region_calls + relation_calls,
            "geometry_certificate_status": geometry.status,
            "final_certificate_status": final_certificate.status,
            "relation_review_requested": (
                eligibility.should_run_relation_review
            ),
            "relation_fusion_applied": fusion is not None,
            "source_artifacts": {
                name: artifact.model_dump(mode="json")
                for name, artifact in source_artifacts.items()
            },
        }
        _write_json(case_output / "call_accounting.json", accounting)
        rows.append(
            {
                "task_index": case.task_index,
                "task_id": case.task_id,
                "plan_steps": len(plan),
                "geometry_certificate_status": geometry.status,
                "geometry_nonpass_claims": _nonpass_claims(geometry),
                "relation_review_eligibility": (
                    eligibility.model_dump(mode="json")
                ),
                "relation_fusion_applied": fusion is not None,
                "upgraded_claim_ids": (
                    [] if fusion is None else fusion.upgraded_claim_ids
                ),
                "final_certificate_status": final_certificate.status,
                "final_nonpass_claims": _nonpass_claims(
                    final_certificate
                ),
                "new_vlm_calls": 0,
                "frozen_evidence_vlm_calls": (
                    region_calls + relation_calls
                ),
                "source_task_image": (
                    sources.source_task_image_receipt.model_dump(mode="json")
                ),
                "evaluation_binding_receipt": (
                    sources.evaluation_binding_receipt.model_dump(mode="json")
                ),
                "case_directory": case_output.relative_to(root).as_posix(),
            }
        )

    summary = {
        "schema_version": "unidomain-week6-four-case-audit-v2",
        "evaluation_mode": (
            "deterministic_replay_of_frozen_gpt41_evidence"
        ),
        "runtime_policy_uses_task_ids": False,
        "evaluation_case_selection_uses_task_ids": True,
        "real_robot_execution_performed": False,
        "new_vlm_calls": 0,
        "task_count": len(rows),
        "final_status_counts": {
            status: sum(
                row["final_certificate_status"] == status for row in rows
            )
            for status in ("PASS", "FAIL", "UNKNOWN")
        },
        "tasks": rows,
    }
    _write_json(output / "summary.json", summary)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
    )
    parser.add_argument(
        "--output",
        type=Path,
        help=(
            "Create-only output directory; defaults to "
            f"{DEFAULT_OUTPUT_RELATIVE.as_posix()}"
        ),
    )
    args = parser.parse_args()
    build_audit(
        repository_root=args.root,
        output_directory=args.output,
    )


if __name__ == "__main__":
    main()
