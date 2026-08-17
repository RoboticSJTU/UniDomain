"""Auditable Week-3 entry points over the frozen Week-2 candidate release.

This module deliberately lives beside, rather than inside, the frozen Week-2
CLI.  Every command that consumes a candidate verifies the complete release,
the hash-locked input manifest, and the candidate's adjacent run manifest
before evaluating or resolving anything.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from unidomain.phygraph.belief_schemas import (
    PhysicalBeliefScene,
    ProjectionStatus,
    Week3InputBinding,
)
from unidomain.phygraph.compiler import _parse_sexpression, load_oracle_scene
from unidomain.phygraph.consistency import (
    load_category_role_catalog,
    load_week3_resolver_config,
    load_week3_task_context,
    make_input_binding,
    resolve_physical_belief,
)
from unidomain.phygraph.environment import (
    load_runtime_environment,
    verify_runtime_environment,
)
from unidomain.phygraph.pipeline import oracle_phygraph_pipeline
from unidomain.phygraph.plan_validation import validate_fast_downward_plan
from unidomain.phygraph.release import (
    ReleaseArtifact,
    Week2ReleaseManifest,
    load_week2_release,
    verify_week2_release,
)
from unidomain.phygraph.study import (
    StudyEvaluationScene,
    Week3StudyManifest,
    load_week3_study,
    require_study_artifact,
    require_study_phase,
    verify_week3_study,
)
from unidomain.phygraph.vlm_schemas import RawVLMCandidateScene
from unidomain.phygraph.week2_manifest import (
    Week2Manifest,
    Week2SceneSpec,
    load_week2_manifest,
    verify_week2_assets,
)
from unidomain.phygraph.week2_sparse import evaluate_sparse_closed_inventory
from unidomain.phygraph.week3_evaluation import evaluate_belief_against_oracle


@dataclass(frozen=True)
class _VerifiedWeek2Inputs:
    """One candidate and the complete provenance chain that authenticates it."""

    root: Path
    release_path: Path
    release: Week2ReleaseManifest
    release_sha256: str
    release_artifact_count: int
    week2_manifest_path: Optional[Path]
    week2_manifest_sha256: Optional[str]
    manifest_artifact: Optional[ReleaseArtifact]
    manifest_scene: str
    scene: Optional[Week2SceneSpec]
    image_path: Path
    image_sha256: str
    oracle_path: Optional[Path]
    oracle_sha256: Optional[str]
    candidate_path: Path
    candidate_sha256: str
    candidate_artifact: ReleaseArtifact
    prediction: RawVLMCandidateScene
    run_manifest_path: Path
    run_manifest_sha256: str
    run_manifest_artifact: ReleaseArtifact
    run_manifest: Dict[str, object]
    run_linked_artifacts: List[Dict[str, str]]


@dataclass(frozen=True)
class _VerifiedStudy:
    path: Path
    sha256: str
    manifest: Week3StudyManifest
    verified_artifact_count: int
    runtime_environment: Dict[str, object]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _resolved_file(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"Missing {label}: {resolved}")
    return resolved


def _repository_file(path: Path, root: Path, label: str) -> Path:
    resolved = _resolved_file(path, label)
    if not resolved.is_relative_to(root):
        raise ValueError(f"{label} must be inside repository root: {resolved}")
    return resolved


def _load_json_object(path: Path, label: str) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    if not isinstance(value, dict):
        raise ValueError(f"{label} must contain a JSON object: {path}")
    return value


def _verified_study(
    path: Path,
    root: Path,
    *,
    phase: str,
    label: str,
) -> _VerifiedStudy:
    resolved = _repository_file(path, root, label)
    sha256 = _sha256_file(resolved)
    manifest = load_week3_study(resolved)
    require_study_phase(manifest, phase)  # type: ignore[arg-type]
    verified = verify_week3_study(manifest, root)
    environment_artifacts = [
        artifact
        for artifact in manifest.artifacts
        if artifact.kind == "environment"
    ]
    if len(environment_artifacts) != 1:
        raise ValueError("Week-3 study needs one frozen runtime environment")
    environment_path = (root / environment_artifacts[0].path).resolve()
    runtime_environment = verify_runtime_environment(
        load_runtime_environment(environment_path),
        root,
    )
    _assert_hash(resolved, sha256, label)
    return _VerifiedStudy(
        path=resolved,
        sha256=sha256,
        manifest=manifest,
        verified_artifact_count=len(verified),
        runtime_environment=runtime_environment,
    )


def _verified_evaluation_studies(
    args: argparse.Namespace,
    root: Path,
) -> Tuple[_VerifiedStudy, _VerifiedStudy]:
    inference = _verified_study(
        args.inference_study_manifest,
        root,
        phase="inference",
        label="Week-3 inference study manifest",
    )
    evaluation = _verified_study(
        args.evaluation_study_manifest,
        root,
        phase="evaluation",
        label="Week-3 evaluation study manifest",
    )
    inference_receipt = require_study_artifact(
        evaluation.manifest,
        root,
        inference.path,
        "inference_study",
    )
    if inference_receipt.sha256 != inference.sha256:
        raise ValueError(
            "Evaluation study binds a different inference-study checksum"
        )
    comparable_fields = (
        "week2_release_id",
        "inventory_track",
        "strategies",
        "run_matrix",
    )
    for field in comparable_fields:
        if getattr(inference.manifest, field) != getattr(
            evaluation.manifest, field
        ):
            raise ValueError(
                f"Inference and evaluation studies disagree on {field}"
            )
    return inference, evaluation


def _evaluation_oracle_path(
    evaluation_study: _VerifiedStudy,
    root: Path,
    scene_id: str,
) -> Tuple[Path, str, StudyEvaluationScene]:
    matches = [
        item
        for item in evaluation_study.manifest.evaluation_scenes
        if item.scene_id == scene_id
    ]
    if len(matches) != 1:
        raise ValueError(f"No unique frozen evaluation Oracle for {scene_id!r}")
    entry = matches[0]
    path = _repository_file(
        root / entry.fused_oracle_path,
        root,
        "fused evaluation Oracle",
    )
    artifact = require_study_artifact(
        evaluation_study.manifest,
        root,
        path,
        "evaluation_oracle",
    )
    if artifact.sha256 != entry.fused_oracle_sha256:
        raise ValueError("Evaluation Oracle mapping disagrees with artifact receipt")
    _assert_hash(path, entry.fused_oracle_sha256, "fused evaluation Oracle")
    return path, entry.fused_oracle_sha256, entry


def _json_text(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"


def _write_json_exclusive(path: Path, value: object) -> str:
    """Create one JSON artifact without ever replacing an existing file."""

    text = _json_text(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        file.write(text)
    return _sha256_file(path)


def _create_output_directory(path: Path) -> Path:
    output = path.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    return output


def _manifest_scene(manifest: Week2Manifest, scene_id: str) -> Week2SceneSpec:
    matches = [scene for scene in manifest.scenes if scene.scene_id == scene_id]
    if len(matches) != 1:
        raise ValueError(f"Unknown Week-2 manifest scene: {scene_id!r}")
    return matches[0]


def _release_artifact(
    release: Week2ReleaseManifest,
    root: Path,
    path: Path,
    expected_kind: str,
) -> ReleaseArtifact:
    try:
        relative_path = path.relative_to(root).as_posix()
    except ValueError as error:
        raise ValueError(f"Release input escapes repository root: {path}") from error
    matches = [artifact for artifact in release.artifacts if artifact.path == relative_path]
    if len(matches) != 1:
        raise ValueError(f"Input is not hash-locked by the Week-2 release: {relative_path}")
    artifact = matches[0]
    if artifact.kind != expected_kind:
        raise ValueError(
            f"Release kind mismatch for {relative_path}: "
            f"expected {expected_kind!r}, got {artifact.kind!r}"
        )
    return artifact


def _recorded_repository_path(value: object, root: Path, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty path string")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    resolved = path.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{label} escapes repository root: {resolved}")
    return resolved


def _run_relative_file(run_dir: Path, value: object, label: str) -> Path:
    run_dir = run_dir.resolve()
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a non-empty run-relative path")
    relative = Path(value)
    if relative.is_absolute():
        raise ValueError(f"{label} must be relative to its run directory")
    path = (run_dir / relative).resolve()
    if not path.is_relative_to(run_dir):
        raise ValueError(f"{label} escapes its run directory")
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    return path


def _expected_sha256(value: object, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    if any(character not in "0123456789abcdef" for character in value):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _linked_artifact_record(
    path: Path,
    run_dir: Path,
    binding: str,
) -> Dict[str, str]:
    run_dir = run_dir.resolve()
    return {
        "path": path.relative_to(run_dir).as_posix(),
        "sha256": _sha256_file(path),
        "binding": binding,
    }


def _verify_run_linked_artifacts(
    run_dir: Path,
    run_manifest: Mapping[str, object],
) -> List[Dict[str, str]]:
    """Verify no-gold replay files transitively named by the frozen run."""

    run_dir = run_dir.resolve()
    stages = run_manifest.get("stages")
    if not isinstance(stages, dict):
        raise ValueError("Week-2 run manifest has no stage records")
    records: List[Dict[str, str]] = []
    for stage_name in ("inventory", "relations"):
        stage = stages.get(stage_name)
        if not isinstance(stage, dict):
            raise ValueError(f"Week-2 run manifest has no {stage_name} stage record")

        stage_manifest_path = _run_relative_file(
            run_dir,
            f"{stage_name}/stage_manifest.json",
            f"{stage_name} stage manifest",
        )
        stage_manifest = _load_json_object(
            stage_manifest_path,
            f"{stage_name} stage manifest",
        )
        if stage_manifest != stage:
            raise ValueError(
                f"{stage_name} stage manifest disagrees with the frozen run manifest"
            )
        records.append(
            _linked_artifact_record(
                stage_manifest_path,
                run_dir,
                "content_equal_to_frozen_run_manifest",
            )
        )

        attempts = stage.get("attempts")
        if not isinstance(attempts, list):
            raise ValueError(f"{stage_name} stage attempts must be a list")
        attempts_path = run_dir / stage_name / "attempts.json"
        if attempts_path.is_file():
            with attempts_path.open("r", encoding="utf-8") as file:
                recorded_attempts = json.load(file)
            if recorded_attempts != attempts:
                raise ValueError(
                    f"{stage_name} attempts.json disagrees with the frozen run manifest"
                )
            records.append(
                _linked_artifact_record(
                    attempts_path,
                    run_dir,
                    "content_equal_to_frozen_run_manifest",
                )
            )
        elif attempts:
            raise FileNotFoundError(f"Missing {stage_name} attempts.json: {attempts_path}")

        prompt_path_value = stage.get("prompt_path")
        prompt_sha_value = stage.get("prompt_sha256")
        if (prompt_path_value is None) != (prompt_sha_value is None):
            raise ValueError(f"{stage_name} prompt path/hash must be present together")
        if prompt_path_value is not None:
            prompt_path = _run_relative_file(
                run_dir,
                prompt_path_value,
                f"{stage_name} rendered prompt",
            )
            prompt_sha256 = _expected_sha256(
                prompt_sha_value,
                f"{stage_name} rendered prompt hash",
            )
            _assert_hash(prompt_path, prompt_sha256, f"{stage_name} rendered prompt")
            records.append(
                _linked_artifact_record(
                    prompt_path,
                    run_dir,
                    "sha256_in_frozen_run_manifest",
                )
            )

        validated_path = _run_relative_file(
            run_dir,
            stage.get("validated_path"),
            f"{stage_name} validated output",
        )
        validated_sha_value = stage.get("validated_sha256")
        validated_binding = "existence_only_no_frozen_hash"
        if validated_sha_value is not None:
            validated_sha256 = _expected_sha256(
                validated_sha_value,
                f"{stage_name} validated output hash",
            )
            _assert_hash(
                validated_path,
                validated_sha256,
                f"{stage_name} validated output",
            )
            validated_binding = "sha256_in_frozen_run_manifest"
        records.append(
            _linked_artifact_record(validated_path, run_dir, validated_binding)
        )

        response_hashes = set()
        for index, attempt in enumerate(attempts):
            if not isinstance(attempt, dict):
                raise ValueError(f"{stage_name} attempt {index} must be an object")
            raw_path = _run_relative_file(
                run_dir,
                attempt.get("raw_path"),
                f"{stage_name} raw attempt {index}",
            )
            response_sha256 = _expected_sha256(
                attempt.get("response_sha256"),
                f"{stage_name} raw attempt {index} hash",
            )
            _assert_hash(raw_path, response_sha256, f"{stage_name} raw attempt {index}")
            response_hashes.add(response_sha256)
            records.append(
                _linked_artifact_record(
                    raw_path,
                    run_dir,
                    "sha256_in_frozen_run_manifest",
                )
            )
        final_response_sha256 = stage.get("final_response_sha256")
        if final_response_sha256 is not None:
            final_response_sha256 = _expected_sha256(
                final_response_sha256,
                f"{stage_name} final response hash",
            )
            if final_response_sha256 not in response_hashes:
                raise ValueError(
                    f"{stage_name} final response is absent from the recorded attempts"
                )
    return records


def _verify_candidate_run(
    candidate_path: Path,
    prediction: RawVLMCandidateScene,
    manifest_scene: str,
    root: Path,
) -> Tuple[Path, Dict[str, object], str, str, Path, str]:
    run_dir = candidate_path.parent
    run_manifest_path = _repository_file(
        run_dir / "run_manifest.json",
        root,
        "Week-2 run manifest",
    )
    run_manifest = _load_json_object(run_manifest_path, "Week-2 run manifest")
    if run_manifest.get("schema_version") != "week2-observer-v1":
        raise ValueError("Unsupported Week-2 observer run-manifest schema")
    if run_manifest.get("replay_protocol_version") != "week2_locked_replay_v1":
        raise ValueError("Run manifest does not use the locked Week-2 replay protocol")
    if run_manifest.get("status") != "complete":
        raise ValueError("A frozen Week-2 candidate requires a complete run manifest")

    relative_candidate = run_manifest.get("raw_candidate_scene_path")
    if not isinstance(relative_candidate, str) or not relative_candidate:
        raise ValueError("Complete run manifest has no raw_candidate_scene_path")
    relative_candidate_path = Path(relative_candidate)
    if relative_candidate_path.is_absolute():
        raise ValueError("Run-manifest candidate path must be relative to its run directory")
    recorded_candidate = (run_dir / relative_candidate_path).resolve()
    if not recorded_candidate.is_relative_to(run_dir):
        raise ValueError("Run-manifest candidate path escapes its run directory")
    if recorded_candidate != candidate_path:
        raise ValueError("Candidate path does not match its adjacent run manifest")

    candidate_sha256 = _sha256_file(candidate_path)
    if run_manifest.get("raw_candidate_scene_sha256") != candidate_sha256:
        raise ValueError("Candidate checksum does not match its adjacent run manifest")
    image_sha256 = run_manifest.get("image_sha256")
    if not isinstance(image_sha256, str) or len(image_sha256) != 64:
        raise ValueError("Run manifest has no valid image SHA-256 digest")
    if any(character not in "0123456789abcdef" for character in image_sha256):
        raise ValueError("Run-manifest image SHA-256 must be lowercase hexadecimal")
    expected_image = _recorded_repository_path(
        run_manifest.get("image_path"), root, "run-manifest image_path"
    )
    if not expected_image.is_file():
        raise FileNotFoundError(f"Missing Week-2 image: {expected_image}")
    _assert_hash(expected_image, image_sha256, "Week-2 image")
    expected_run_fields: Mapping[str, object] = {
        "scene_id": manifest_scene,
        "inventory_mode": "closed_inventory",
    }
    for field, expected in expected_run_fields.items():
        if run_manifest.get(field) != expected:
            raise ValueError(
                f"Run-manifest {field} disagrees with the selected frozen scene"
            )

    if prediction.scene_id != manifest_scene:
        raise ValueError("Candidate scene id does not match --manifest-scene")
    if prediction.source_task != run_manifest.get("source_task"):
        raise ValueError("Candidate source task does not match its run manifest")
    if prediction.input.image_sha256 != image_sha256:
        raise ValueError("Candidate image hash does not match its run manifest")
    if _recorded_repository_path(
        prediction.input.image, root, "candidate input image"
    ) != expected_image:
        raise ValueError("Candidate image path does not match its run manifest")
    if prediction.input.observation_scope != "image_only":
        raise ValueError("Formal Week-3 inputs must be image-only Week-2 candidates")
    if prediction.input.instruction_supplied or prediction.input.goal_supplied:
        raise ValueError("Formal Week-3 inputs reject instruction/goal leakage into Week 2")
    if prediction.input.inventory_mode != "closed_inventory":
        raise ValueError("Formal Week-3 inputs require the closed-inventory track")

    return (
        run_manifest_path,
        run_manifest,
        _sha256_file(run_manifest_path),
        candidate_sha256,
        expected_image,
        image_sha256,
    )


def _strict_week2_inputs(
    args: argparse.Namespace,
    *,
    load_gold: bool,
) -> _VerifiedWeek2Inputs:
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Repository root does not exist: {root}")
    release_path = _repository_file(
        args.week2_release,
        root,
        "Week-2 release manifest",
    )
    week2_manifest_argument = getattr(args, "week2_manifest", None)
    if load_gold and week2_manifest_argument is None:
        raise ValueError("Gold evaluation requires --week2-manifest")
    if not load_gold and week2_manifest_argument is not None:
        raise ValueError("Inference forbids --week2-manifest")
    week2_manifest_path = (
        _repository_file(
            week2_manifest_argument,
            root,
            "Week-2 input manifest",
        )
        if week2_manifest_argument is not None
        else None
    )
    candidate_path = _repository_file(args.candidate, root, "Week-2 candidate")

    release_sha256 = _sha256_file(release_path)
    release = load_week2_release(release_path)
    if not load_gold and release.release_scope != "inference_only":
        raise ValueError(
            "Resolution requires a Week-2 inference-only release; mixed "
            "evaluation releases are forbidden"
        )
    verified_release_paths = verify_week2_release(release, root)
    _assert_hash(release_path, release_sha256, "Week-2 release manifest")
    manifest_artifact = (
        _release_artifact(
            release,
            root,
            week2_manifest_path,
            "input_manifest",
        )
        if week2_manifest_path is not None
        else None
    )
    candidate_artifact = _release_artifact(
        release,
        root,
        candidate_path,
        "candidate",
    )
    if week2_manifest_path is not None and manifest_artifact is not None:
        _assert_hash(
            week2_manifest_path,
            manifest_artifact.sha256,
            "Week-2 input manifest",
        )
    _assert_hash(candidate_path, candidate_artifact.sha256, "Week-2 candidate")

    prediction = RawVLMCandidateScene.model_validate_json(
        candidate_path.read_text(encoding="utf-8")
    )
    (
        run_manifest_path,
        run_manifest,
        run_manifest_sha256,
        candidate_sha256,
        image_path,
        image_sha256,
    ) = _verify_candidate_run(
        candidate_path,
        prediction,
        args.manifest_scene,
        root,
    )
    run_manifest_artifact = _release_artifact(
        release,
        root,
        run_manifest_path,
        "run_manifest",
    )
    _assert_hash(
        run_manifest_path,
        run_manifest_artifact.sha256,
        "Week-2 run manifest",
    )
    run_linked_artifacts = _verify_run_linked_artifacts(
        run_manifest_path.parent,
        run_manifest,
    )

    scene = None
    oracle_path = None
    oracle_sha256 = None
    if load_gold:
        if week2_manifest_path is None or manifest_artifact is None:
            raise AssertionError("Gold evaluation requires a frozen input manifest")
        manifest = load_week2_manifest(week2_manifest_path)
        verified_assets = verify_week2_assets(manifest, root)
        scene = _manifest_scene(manifest, args.manifest_scene)
        manifest_image = Path(verified_assets[scene.scene_id]["image"]).resolve()
        if manifest_image != image_path or scene.image_sha256 != image_sha256:
            raise ValueError(
                "Candidate/run image binding disagrees with the Week-2 input manifest"
            )
        if scene.source_task != prediction.source_task:
            raise ValueError(
                "Candidate source task disagrees with the Week-2 input manifest"
            )
        oracle_path = Path(verified_assets[scene.scene_id]["oracle"]).resolve()
        oracle_sha256 = scene.oracle_sha256
    return _VerifiedWeek2Inputs(
        root=root,
        release_path=release_path,
        release=release,
        release_sha256=release_sha256,
        release_artifact_count=len(verified_release_paths),
        week2_manifest_path=week2_manifest_path,
        week2_manifest_sha256=(
            manifest_artifact.sha256 if manifest_artifact is not None else None
        ),
        manifest_artifact=manifest_artifact,
        manifest_scene=args.manifest_scene,
        scene=scene,
        image_path=image_path,
        image_sha256=image_sha256,
        oracle_path=oracle_path,
        oracle_sha256=oracle_sha256,
        candidate_path=candidate_path,
        candidate_sha256=candidate_sha256,
        candidate_artifact=candidate_artifact,
        prediction=prediction,
        run_manifest_path=run_manifest_path,
        run_manifest_sha256=run_manifest_sha256,
        run_manifest_artifact=run_manifest_artifact,
        run_manifest=run_manifest,
        run_linked_artifacts=run_linked_artifacts,
    )


def _assert_hash(path: Path, expected: str, label: str) -> None:
    actual = _sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"{label} changed during this command: expected {expected}, got {actual}"
        )


def _reverify_week2_inputs(inputs: _VerifiedWeek2Inputs) -> None:
    """Close the load/use race for every Week-2 input consumed by this CLI."""

    _assert_hash(inputs.release_path, inputs.release_sha256, "Week-2 release manifest")
    verify_week2_release(inputs.release, inputs.root)
    _assert_hash(inputs.release_path, inputs.release_sha256, "Week-2 release manifest")
    linked_artifacts = _verify_run_linked_artifacts(
        inputs.run_manifest_path.parent,
        inputs.run_manifest,
    )
    if linked_artifacts != inputs.run_linked_artifacts:
        raise ValueError("Week-2 run-linked artifacts changed during this command")
    checks: List[Tuple[Path, str, str]] = [
        (inputs.candidate_path, inputs.candidate_sha256, "Week-2 candidate"),
        (inputs.run_manifest_path, inputs.run_manifest_sha256, "Week-2 run manifest"),
        (inputs.image_path, inputs.image_sha256, "Week-2 image"),
    ]
    if (
        inputs.week2_manifest_path is not None
        and inputs.week2_manifest_sha256 is not None
    ):
        checks.append(
            (
                inputs.week2_manifest_path,
                inputs.week2_manifest_sha256,
                "Week-2 input manifest",
            )
        )
    if inputs.oracle_path is not None and inputs.oracle_sha256 is not None:
        checks.append(
            (inputs.oracle_path, inputs.oracle_sha256, "Week-2 Oracle fixture")
        )
    for path, expected, label in checks:
        _assert_hash(path, expected, label)


def _strict_provenance(inputs: _VerifiedWeek2Inputs) -> Dict[str, object]:
    scene_record: Dict[str, object] = {
        "manifest_scene": inputs.manifest_scene,
        "source_task": inputs.prediction.source_task,
        "image_path": str(inputs.image_path),
        "image_sha256": inputs.image_sha256,
        "gold_loaded": inputs.scene is not None,
    }
    if inputs.scene is not None:
        scene_record["manifest_entry"] = inputs.scene.model_dump(mode="json")
    if inputs.oracle_path is not None and inputs.oracle_sha256 is not None:
        scene_record["oracle_path"] = str(inputs.oracle_path)
        scene_record["oracle_sha256"] = inputs.oracle_sha256
    provenance = {
        "verified": True,
        "repository_root": str(inputs.root),
        "release_manifest": {
            "path": str(inputs.release_path),
            "sha256": inputs.release_sha256,
            "release_id": inputs.release.release_id,
            "git_head_at_freeze": inputs.release.git_head_at_freeze,
            "verified_artifact_count": inputs.release_artifact_count,
        },
        "scene": scene_record,
        "candidate": {
            "path": str(inputs.candidate_path),
            "sha256": inputs.candidate_sha256,
            "release_entry": inputs.candidate_artifact.model_dump(mode="json"),
        },
        "run_manifest": {
            "path": str(inputs.run_manifest_path),
            "sha256": inputs.run_manifest_sha256,
            "schema_version": inputs.run_manifest.get("schema_version"),
            "model": inputs.run_manifest.get("model"),
            "release_entry": inputs.run_manifest_artifact.model_dump(mode="json"),
            "linked_artifacts": inputs.run_linked_artifacts,
        },
    }
    if (
        inputs.week2_manifest_path is not None
        and inputs.week2_manifest_sha256 is not None
        and inputs.manifest_artifact is not None
    ):
        provenance["week2_input_manifest"] = {
            "path": str(inputs.week2_manifest_path),
            "sha256": inputs.week2_manifest_sha256,
            "release_entry": inputs.manifest_artifact.model_dump(mode="json"),
        }
    return provenance


def _assert_binding(
    inputs: _VerifiedWeek2Inputs,
    binding: Week3InputBinding,
) -> None:
    expected = {
        "candidate_sha256": inputs.candidate_sha256,
        "run_manifest_sha256": inputs.run_manifest_sha256,
        "week2_release_manifest_sha256": inputs.release_sha256,
    }
    for field, digest in expected.items():
        if getattr(binding, field) != digest:
            raise ValueError(f"Week-3 input binding disagrees on {field}")
    if binding.week2_input_manifest_sha256 != inputs.week2_manifest_sha256:
        raise ValueError(
            "Week-3 input binding disagrees on week2_input_manifest_sha256"
        )


def _output_artifacts(output: Path) -> List[Dict[str, str]]:
    kinds = {
        "physical_belief.json": "physical_belief",
        "planning_projection.json": "planning_projection",
        "resolver_config.json": "resolver_config_snapshot",
        "compiler_scene.json": "compiler_scene",
        "input_binding.json": "input_binding",
        "constraint_trace.json": "constraint_trace",
    }
    artifacts = []
    for path in sorted(item for item in output.rglob("*") if item.is_file()):
        relative = path.relative_to(output).as_posix()
        if relative == "resolution_manifest.json":
            continue
        artifacts.append(
            {
                "kind": kinds.get(relative, "compiler_output"),
                "path": relative,
                "sha256": _sha256_file(path),
            }
        )
    return artifacts


def _add_frozen_input_arguments(
    parser: argparse.ArgumentParser,
    *,
    include_week2_manifest: bool,
) -> None:
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--week2-release", required=True, type=Path)
    if include_week2_manifest:
        parser.add_argument("--week2-manifest", required=True, type=Path)
    parser.add_argument("--manifest-scene", required=True)
    parser.add_argument("--root", required=True, type=Path)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify, evaluate, and resolve frozen Week-2 PhyGraph candidates."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    verify_parser = subparsers.add_parser(
        "verify-release",
        help="Verify every artifact in a frozen Week-2 release.",
    )
    verify_parser.add_argument("--week2-release", required=True, type=Path)
    verify_parser.add_argument("--root", required=True, type=Path)
    verify_parser.add_argument(
        "--output",
        type=Path,
        help="Optional create-only JSON verification receipt.",
    )

    sparse_parser = subparsers.add_parser(
        "sparse-evaluate",
        help="Evaluate one frozen sparse candidate against its manifest-scoped Oracle.",
    )
    _add_frozen_input_arguments(
        sparse_parser,
        include_week2_manifest=True,
    )
    sparse_parser.add_argument("--output", required=True, type=Path)

    resolve_parser = subparsers.add_parser(
        "resolve",
        help="Resolve one frozen candidate into a fail-closed physical belief.",
    )
    _add_frozen_input_arguments(
        resolve_parser,
        include_week2_manifest=False,
    )
    resolve_parser.add_argument("--role-catalog", required=True, type=Path)
    resolve_parser.add_argument("--task-context", required=True, type=Path)
    resolve_parser.add_argument("--resolver-config", required=True, type=Path)
    resolve_parser.add_argument(
        "--inference-study-manifest",
        required=True,
        type=Path,
    )
    resolve_parser.add_argument("--output", required=True, type=Path)
    resolve_parser.add_argument(
        "--strategy",
        choices=(
            "local_top1",
            "typed_local_anchor",
            "global_consistency",
        ),
        default="global_consistency",
    )
    resolve_parser.add_argument(
        "--domain",
        type=Path,
        help="Optional UniDomain JSON domain; supplying it enables compilation.",
    )
    resolve_parser.add_argument("--spec", type=Path)
    resolve_parser.add_argument(
        "--plan",
        action="store_true",
        help="Run the planner after compilation; requires --domain.",
    )
    resolve_parser.add_argument(
        "--allow-unknown",
        action="store_true",
        help="Unsafe diagnostic: allow classical planning to collapse unknown into false.",
    )

    evaluate_belief_parser = subparsers.add_parser(
        "evaluate-belief",
        help="Post-hoc Oracle evaluation of an immutable resolved belief.",
    )
    evaluate_belief_parser.add_argument("--belief", required=True, type=Path)
    evaluate_belief_parser.add_argument(
        "--resolution-manifest", required=True, type=Path
    )
    evaluate_belief_parser.add_argument(
        "--inference-study-manifest", required=True, type=Path
    )
    evaluate_belief_parser.add_argument(
        "--evaluation-study-manifest", required=True, type=Path
    )
    evaluate_belief_parser.add_argument("--root", required=True, type=Path)
    evaluate_belief_parser.add_argument("--manifest-scene", required=True)
    evaluate_belief_parser.add_argument(
        "--track",
        required=True,
        choices=("perception", "planning_fused"),
    )
    evaluate_belief_parser.add_argument("--week2-manifest", type=Path)
    evaluate_belief_parser.add_argument("--output", required=True, type=Path)

    validate_plan_parser = subparsers.add_parser(
        "validate-plan",
        help="Post-hoc replay of a predicted plan from the fused Oracle state.",
    )
    validate_plan_parser.add_argument("--plan", required=True, type=Path)
    validate_plan_parser.add_argument(
        "--resolution-manifest", required=True, type=Path
    )
    validate_plan_parser.add_argument(
        "--inference-study-manifest", required=True, type=Path
    )
    validate_plan_parser.add_argument(
        "--evaluation-study-manifest", required=True, type=Path
    )
    validate_plan_parser.add_argument("--domain", required=True, type=Path)
    validate_plan_parser.add_argument("--spec", required=True, type=Path)
    validate_plan_parser.add_argument("--root", required=True, type=Path)
    validate_plan_parser.add_argument("--output", required=True, type=Path)
    return parser


def _run_verify_release(args: argparse.Namespace) -> int:
    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Repository root does not exist: {root}")
    release_path = _repository_file(
        args.week2_release,
        root,
        "Week-2 release manifest",
    )
    release_sha256 = _sha256_file(release_path)
    release = load_week2_release(release_path)
    verified = verify_week2_release(release, root)
    _assert_hash(release_path, release_sha256, "Week-2 release manifest")
    receipt = {
        "schema_version": "week3-release-verification-v1",
        "command": "verify-release",
        "verified_at": _utc_now(),
        "repository_root": str(root),
        "release_manifest_path": str(release_path),
        "release_manifest_sha256": release_sha256,
        "release_id": release.release_id,
        "git_head_at_freeze": release.git_head_at_freeze,
        "verified_artifact_count": len(verified),
    }
    if args.output is None:
        print(_json_text(receipt), end="")
    else:
        output = args.output.expanduser().resolve()
        _write_json_exclusive(output, receipt)
        print(f"Verification receipt -> {output}")
    return 0


def _run_sparse_evaluate(args: argparse.Namespace) -> int:
    inputs = _strict_week2_inputs(args, load_gold=True)
    if inputs.oracle_path is None or inputs.scene is None:
        raise AssertionError("Sparse evaluation requires manifest-scoped gold")
    oracle = load_oracle_scene(inputs.oracle_path)
    scored_relations = [relation.key() for relation in inputs.scene.scored_relations]
    evaluation = evaluate_sparse_closed_inventory(
        inputs.prediction,
        oracle,
        scored_relations=scored_relations,
    )
    _reverify_week2_inputs(inputs)
    payload = {
        "schema_version": "week3-sparse-evaluation-v1",
        "command": "sparse-evaluate",
        "created_at": _utc_now(),
        "write_policy": "create_only_no_overwrite",
        "strict_input_binding": _strict_provenance(inputs),
        "evaluation": evaluation.as_dict(),
    }
    output = args.output.expanduser().resolve()
    _write_json_exclusive(output, payload)
    print(f"Sparse evaluation -> {output}")
    return 0 if any(sample.schema_valid for sample in evaluation.samples) else 2


def _run_evaluate_belief(args: argparse.Namespace) -> int:
    """Load Oracle data only after resolution and write a separate sidecar."""

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Repository root does not exist: {root}")
    inference_study, evaluation_study = _verified_evaluation_studies(
        args, root
    )
    belief_path = _repository_file(args.belief, root, "physical belief")
    resolution_manifest_path = _repository_file(
        args.resolution_manifest,
        root,
        "resolution manifest",
    )
    resolution_manifest_sha256 = _sha256_file(resolution_manifest_path)
    if belief_path.parent != resolution_manifest_path.parent:
        raise ValueError("Belief and resolution manifest must share one run directory")
    resolution_manifest = _load_json_object(
        resolution_manifest_path, "resolution manifest"
    )
    if resolution_manifest.get("schema_version") != "week3-resolution-run-v1":
        raise ValueError("Unsupported resolution-manifest schema")
    if resolution_manifest.get("command") != "resolve":
        raise ValueError("Resolution manifest was not produced by resolve")
    artifacts = resolution_manifest.get("artifacts")
    if not isinstance(artifacts, list):
        raise ValueError("Resolution manifest has no artifact receipt")
    belief_receipts = [
        item
        for item in artifacts
        if isinstance(item, dict) and item.get("path") == belief_path.name
    ]
    if len(belief_receipts) != 1:
        raise ValueError("Resolution manifest does not bind the physical belief")
    belief_sha256 = _sha256_file(belief_path)
    if belief_receipts[0].get("sha256") != belief_sha256:
        raise ValueError("Physical belief hash disagrees with resolution manifest")
    belief = PhysicalBeliefScene.model_validate_json(
        belief_path.read_text(encoding="utf-8")
    )
    if resolution_manifest.get("formal_result") is not True:
        raise ValueError("Post-hoc evaluation requires a formal resolution run")
    integrity = resolution_manifest.get("input_integrity")
    if not isinstance(integrity, dict) or (
        integrity.get("status") != "verified_after_execution"
    ):
        raise ValueError("Resolution inputs were not verified after execution")
    if resolution_manifest.get("input_binding") != belief.input_binding.model_dump(
        mode="json"
    ):
        raise ValueError("Belief input binding disagrees with resolution manifest")
    if resolution_manifest.get("strategy") != belief.diagnostics.strategy:
        raise ValueError("Belief strategy disagrees with resolution manifest")
    if belief.input_binding.study_manifest_sha256 != inference_study.sha256:
        raise ValueError(
            "Belief was not produced under the selected inference study"
        )
    if belief.scene_id != args.manifest_scene:
        raise ValueError("Belief scene disagrees with --manifest-scene")

    scored_relations = None
    if args.track == "perception":
        if args.week2_manifest is None:
            raise ValueError(
                "Perception evaluation requires --week2-manifest"
            )
        manifest_path = _repository_file(
            args.week2_manifest, root, "Week-2 input manifest"
        )
        require_study_artifact(
            evaluation_study.manifest,
            root,
            manifest_path,
            "week2_input_manifest",
        )
        manifest = load_week2_manifest(manifest_path)
        verified_assets = verify_week2_assets(manifest, root)
        scene = _manifest_scene(manifest, args.manifest_scene)
        if scene.source_task != belief.source_task:
            raise ValueError(
                "Perception gold scope disagrees with resolved source task"
            )
        oracle_path = Path(verified_assets[scene.scene_id]["oracle"]).resolve()
        oracle_sha256 = scene.oracle_sha256
        scored_relations = [relation.key() for relation in scene.scored_relations]
        gold_scope = f"week2_manifest:{scene.gold_scope}:scored_relations"
    else:
        if args.week2_manifest is not None:
            raise ValueError(
                "planning_fused evaluation forbids --week2-manifest"
            )
        oracle_path, oracle_sha256, oracle_mapping = _evaluation_oracle_path(
            evaluation_study,
            root,
            belief.scene_id,
        )
        gold_scope = "oracle_fused:all_planning_relevant_true_locations"

    oracle = load_oracle_scene(oracle_path)
    if args.track == "planning_fused" and (
        oracle.scene_id != oracle_mapping.oracle_scene_id
        or oracle.source_task != oracle_mapping.source_task
        or belief.source_task != oracle_mapping.source_task
    ):
        raise ValueError(
            "Evaluation Oracle mapping disagrees with Oracle or resolved belief"
        )
    if args.track == "planning_fused" and oracle.observation_scope != "oracle_fused":
        raise ValueError("planning_fused track requires an oracle_fused scene")
    evaluation = evaluate_belief_against_oracle(
        belief,
        oracle,
        oracle_sha256=oracle_sha256,
        gold_scope=gold_scope,
        scored_relations=scored_relations,
    )
    for verified_study in (inference_study, evaluation_study):
        _assert_hash(
            verified_study.path,
            verified_study.sha256,
            f"Week-3 {verified_study.manifest.study_phase} study manifest",
        )
        verify_week3_study(verified_study.manifest, root)
    _assert_hash(belief_path, belief_sha256, "physical belief")
    _assert_hash(
        resolution_manifest_path,
        resolution_manifest_sha256,
        "resolution manifest",
    )
    _assert_hash(oracle_path, oracle_sha256, "evaluation Oracle")
    payload = {
        "schema_version": "week3-belief-evaluation-v1",
        "command": "evaluate-belief",
        "created_at": _utc_now(),
        "track": args.track,
        "oracle_loaded_post_hoc": True,
        "inference_study_manifest": {
            "path": inference_study.path.relative_to(root).as_posix(),
            "sha256": inference_study.sha256,
            "study_id": inference_study.manifest.study_id,
        },
        "evaluation_study_manifest": {
            "path": evaluation_study.path.relative_to(root).as_posix(),
            "sha256": evaluation_study.sha256,
            "study_id": evaluation_study.manifest.study_id,
        },
        "resolution": {
            "belief_path": belief_path.relative_to(root).as_posix(),
            "belief_sha256": belief_sha256,
            "resolution_manifest_path": resolution_manifest_path.relative_to(
                root
            ).as_posix(),
            "resolution_manifest_sha256": resolution_manifest_sha256,
        },
        "oracle": {
            "path": oracle_path.relative_to(root).as_posix(),
            "sha256": oracle_sha256,
            "observation_scope": oracle.observation_scope,
            "gold_scope": gold_scope,
        },
        "evaluation": evaluation.as_dict(),
    }
    output = args.output.expanduser().resolve()
    _write_json_exclusive(output, payload)
    print(f"Post-hoc belief evaluation -> {output}")
    return 0


def _run_validate_plan(args: argparse.Namespace) -> int:
    """Replay a frozen predicted plan from a separately compiled true state."""

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Repository root does not exist: {root}")
    inference_study, evaluation_study = _verified_evaluation_studies(
        args, root
    )
    plan_path = _repository_file(args.plan, root, "predicted plan")
    resolution_manifest_path = _repository_file(
        args.resolution_manifest,
        root,
        "resolution manifest",
    )
    resolution_manifest_sha256 = _sha256_file(resolution_manifest_path)
    run_dir = resolution_manifest_path.parent
    if not plan_path.is_relative_to(run_dir):
        raise ValueError("Predicted plan must belong to the resolution run")
    resolution_manifest = _load_json_object(
        resolution_manifest_path, "resolution manifest"
    )
    if resolution_manifest.get("schema_version") != "week3-resolution-run-v1":
        raise ValueError("Unsupported resolution-manifest schema")
    if resolution_manifest.get("command") != "resolve":
        raise ValueError("Resolution manifest was not produced by resolve")
    input_binding = resolution_manifest.get("input_binding")
    if not isinstance(input_binding, dict) or (
        input_binding.get("study_manifest_sha256") != inference_study.sha256
    ):
        raise ValueError(
            "Resolution run was not produced under the selected inference study"
        )
    if resolution_manifest.get("formal_result") is not True:
        raise ValueError("Plan validation requires a formal resolution run")
    integrity = resolution_manifest.get("input_integrity")
    if not isinstance(integrity, dict) or (
        integrity.get("status") != "verified_after_execution"
    ):
        raise ValueError("Resolution inputs were not verified after execution")
    pipeline = resolution_manifest.get("pipeline")
    if not isinstance(pipeline, dict) or (
        pipeline.get("planner_requested") is not True
        or pipeline.get("status") != "complete"
        or pipeline.get("allow_unknown") is not False
    ):
        raise ValueError("Plan validation requires a complete fail-closed planner run")
    recorded_plan = pipeline.get("plan_path")
    if not isinstance(recorded_plan, str) or not recorded_plan:
        raise ValueError("Resolution pipeline has no predicted plan path")
    expected_plan_path = _run_relative_file(
        run_dir,
        recorded_plan,
        "pipeline predicted plan",
    )
    if expected_plan_path != plan_path:
        raise ValueError("--plan disagrees with the resolution pipeline plan")
    strict_provenance = resolution_manifest.get("strict_week2_provenance")
    scene_record = (
        strict_provenance.get("scene")
        if isinstance(strict_provenance, dict)
        else None
    )
    scene_id = (
        scene_record.get("manifest_scene")
        if isinstance(scene_record, dict)
        else None
    )
    if not isinstance(scene_id, str) or not scene_id:
        raise ValueError("Resolution manifest has no authenticated scene id")
    artifacts = resolution_manifest.get("artifacts")
    if not isinstance(artifacts, list):
        raise ValueError("Resolution manifest has no artifact receipt")
    compiler_scene_path = run_dir / "compiler_scene.json"
    compiler_scene_receipts = [
        item
        for item in artifacts
        if isinstance(item, dict) and item.get("path") == "compiler_scene.json"
    ]
    if len(compiler_scene_receipts) != 1 or not compiler_scene_path.is_file():
        raise ValueError("Resolution manifest has no bound compiler scene")
    compiler_scene_sha256 = _sha256_file(compiler_scene_path)
    if compiler_scene_receipts[0].get("sha256") != compiler_scene_sha256:
        raise ValueError("Compiler scene hash disagrees with resolution manifest")
    compiler_scene = load_oracle_scene(compiler_scene_path)
    plan_relative = plan_path.relative_to(run_dir).as_posix()
    plan_receipts = [
        item
        for item in artifacts
        if isinstance(item, dict) and item.get("path") == plan_relative
    ]
    if len(plan_receipts) != 1:
        raise ValueError("Resolution manifest does not bind the predicted plan")
    plan_sha256 = _sha256_file(plan_path)
    if plan_receipts[0].get("sha256") != plan_sha256:
        raise ValueError("Predicted plan hash disagrees with resolution manifest")

    domain_path = _repository_file(args.domain, root, "UniDomain JSON domain")
    spec_path = _repository_file(args.spec, root, "observation spec")
    oracle_path, oracle_sha256, oracle_mapping = _evaluation_oracle_path(
        evaluation_study,
        root,
        scene_id,
    )
    require_study_artifact(
        evaluation_study.manifest, root, domain_path, "domain"
    )
    require_study_artifact(
        evaluation_study.manifest, root, spec_path, "observation_spec"
    )
    oracle = load_oracle_scene(oracle_path)
    if oracle.observation_scope != "oracle_fused":
        raise ValueError("Plan validation requires an oracle_fused scene")
    run_source_task = (
        scene_record.get("source_task")
        if isinstance(scene_record, dict)
        else None
    )
    if (
        oracle.scene_id != oracle_mapping.oracle_scene_id
        or oracle.source_task != oracle_mapping.source_task
        or compiler_scene.source_task != oracle_mapping.source_task
        or (
            not isinstance(run_source_task, str)
            or run_source_task != oracle_mapping.source_task
        )
    ):
        raise ValueError(
            "Plan-validation Oracle mapping disagrees with resolution run"
        )
    if _parse_sexpression(compiler_scene.goal) != _parse_sexpression(oracle.goal):
        raise ValueError(
            "Predicted compiler goal and Oracle replay goal are not identical"
        )
    domain_sha256 = _sha256_file(domain_path)
    spec_sha256 = _sha256_file(spec_path)
    for key, selected_path, selected_sha256, label in (
        ("domain", domain_path, domain_sha256, "pipeline domain"),
        (
            "observation_spec",
            spec_path,
            spec_sha256,
            "pipeline observation spec",
        ),
    ):
        record = pipeline.get(key)
        if not isinstance(record, dict):
            raise ValueError(f"Resolution pipeline has no {key} receipt")
        recorded_path = _recorded_repository_path(
            record.get("path"),
            root,
            f"{label} path",
        )
        if recorded_path != selected_path or record.get("sha256") != selected_sha256:
            raise ValueError(f"{label} disagrees with validation inputs")

    output = _create_output_directory(args.output)
    oracle_compilation = oracle_phygraph_pipeline(
        oracle_scene_path=oracle_path,
        meta_domain_path=domain_path,
        save_dir=output / "oracle_compilation",
        observation_spec_path=spec_path,
        run_planner=False,
        reject_unsafe_observations=True,
    )
    validation = validate_fast_downward_plan(
        plan_path,
        oracle_compilation.save_dir / "compiled_problem.json",
        oracle_compilation.save_dir / "observation_domain.json",
    )
    for verified_study in (inference_study, evaluation_study):
        _assert_hash(
            verified_study.path,
            verified_study.sha256,
            f"Week-3 {verified_study.manifest.study_phase} study manifest",
        )
        verify_week3_study(verified_study.manifest, root)
    for path, digest, label in (
        (plan_path, plan_sha256, "predicted plan"),
        (oracle_path, oracle_sha256, "fused Oracle"),
        (domain_path, domain_sha256, "UniDomain JSON domain"),
        (spec_path, spec_sha256, "observation spec"),
        (compiler_scene_path, compiler_scene_sha256, "compiler scene"),
        (
            resolution_manifest_path,
            resolution_manifest_sha256,
            "resolution manifest",
        ),
    ):
        _assert_hash(path, digest, label)
    validation_path = output / "plan_validation.json"
    _write_json_exclusive(validation_path, validation.as_dict())
    receipt = {
        "schema_version": "week3-oracle-plan-validation-v1",
        "command": "validate-plan",
        "created_at": _utc_now(),
        "interpretation": "symbolic_oracle_relative_not_real_execution",
        "inference_study_manifest": {
            "path": inference_study.path.relative_to(root).as_posix(),
            "sha256": inference_study.sha256,
            "study_id": inference_study.manifest.study_id,
        },
        "evaluation_study_manifest": {
            "path": evaluation_study.path.relative_to(root).as_posix(),
            "sha256": evaluation_study.sha256,
            "study_id": evaluation_study.manifest.study_id,
        },
        "predicted_plan": {
            "path": plan_path.relative_to(root).as_posix(),
            "sha256": plan_sha256,
            "resolution_manifest": resolution_manifest_path.relative_to(
                root
            ).as_posix(),
            "resolution_manifest_sha256": resolution_manifest_sha256,
        },
        "true_state": {
            "oracle_path": oracle_path.relative_to(root).as_posix(),
            "oracle_sha256": oracle_sha256,
            "domain_sha256": domain_sha256,
            "observation_spec_sha256": spec_sha256,
        },
        "goal_binding": {
            "compiler_scene_path": compiler_scene_path.relative_to(root).as_posix(),
            "compiler_scene_sha256": compiler_scene_sha256,
            "predicted_goal": compiler_scene.goal,
            "oracle_goal": oracle.goal,
            "sexpression_equal": True,
        },
        "result": {
            "applicable": validation.applicable,
            "goal_satisfied": validation.goal_satisfied,
            "executed_steps": validation.executed_steps,
            "failed_step": validation.failed_step,
        },
        "artifacts": _output_artifacts(output),
    }
    receipt_path = output / "validation_manifest.json"
    _write_json_exclusive(receipt_path, receipt)
    print(f"Oracle-relative plan validation -> {validation_path}")
    return 0 if validation.applicable and validation.goal_satisfied else 2


def _run_resolve(args: argparse.Namespace) -> int:
    if args.plan and args.domain is None:
        raise ValueError("--plan requires --domain")
    if args.domain is not None and args.spec is None:
        raise ValueError("--domain requires an explicit frozen --spec")
    if args.spec is not None and args.domain is None:
        raise ValueError("--spec requires --domain")
    if args.allow_unknown and not args.plan:
        raise ValueError("--allow-unknown is only meaningful with --plan")

    # The resolver receives neither a Week-2 gold manifest nor an Oracle file.
    inputs = _strict_week2_inputs(args, load_gold=False)
    inference_study = _verified_study(
        args.inference_study_manifest,
        inputs.root,
        phase="inference",
        label="Week-3 inference study manifest",
    )
    study_path = inference_study.path
    study_sha256 = inference_study.sha256
    study = inference_study.manifest
    if inputs.release.release_id != study.week2_release_id:
        raise ValueError("Week-2 release id disagrees with the Week-3 study")
    if args.strategy not in study.strategies:
        raise ValueError("Resolution strategy is not frozen by the Week-3 study")
    run_entry = next(
        (
            entry
            for entry in study.run_matrix
            if entry.scene_id == inputs.manifest_scene
        ),
        None,
    )
    sample_dir = inputs.candidate_path.parent.name
    if not sample_dir.startswith("sample_") or not sample_dir[7:].isdigit():
        raise ValueError("Frozen candidate must live in a sample_<index> directory")
    sample_index = int(sample_dir[7:])
    if run_entry is None or sample_index not in run_entry.sample_indices:
        raise ValueError("Candidate scene/sample is outside the frozen study matrix")
    role_catalog_path = _repository_file(
        args.role_catalog,
        inputs.root,
        "Week-3 role catalog",
    )
    task_context_path = _repository_file(
        args.task_context,
        inputs.root,
        "Week-3 task context",
    )
    resolver_config_path = _repository_file(
        args.resolver_config,
        inputs.root,
        "Week-3 resolver config",
    )
    require_study_artifact(
        study, inputs.root, inputs.release_path, "week2_release"
    )
    require_study_artifact(
        study, inputs.root, role_catalog_path, "role_catalog"
    )
    require_study_artifact(
        study, inputs.root, task_context_path, "task_context"
    )
    require_study_artifact(
        study, inputs.root, resolver_config_path, "resolver_config"
    )
    binding = make_input_binding(
        repository_root=inputs.root,
        study_manifest_path=study_path,
        candidate_path=inputs.candidate_path,
        week2_release_path=inputs.release_path,
        week2_input_manifest_path=None,
        role_catalog_path=role_catalog_path,
        task_context_path=task_context_path,
        resolver_config_path=resolver_config_path,
    )
    _assert_binding(inputs, binding)
    if binding.study_manifest_sha256 != study_sha256:
        raise ValueError("Week-3 input binding disagrees on study manifest")
    catalog = load_category_role_catalog(role_catalog_path)
    context = load_week3_task_context(task_context_path)
    resolver_config = load_week3_resolver_config(resolver_config_path)
    belief, projection = resolve_physical_belief(
        inputs.prediction,
        catalog,
        context,
        binding,
        strategy=args.strategy,
        config=resolver_config,
    )

    domain_path = _resolved_file(args.domain, "UniDomain JSON domain") if args.domain else None
    spec_path = _resolved_file(args.spec, "observation spec") if args.spec else None
    if domain_path is not None:
        require_study_artifact(study, inputs.root, domain_path, "domain")
    if spec_path is not None:
        require_study_artifact(
            study, inputs.root, spec_path, "observation_spec"
        )
    domain_sha256 = _sha256_file(domain_path) if domain_path is not None else None
    spec_sha256 = _sha256_file(spec_path) if spec_path is not None else None

    _reverify_week2_inputs(inputs)
    week3_hashes = (
        (study_path, binding.study_manifest_sha256, "Week-3 study manifest"),
        (role_catalog_path, binding.role_catalog_sha256, "Week-3 role catalog"),
        (task_context_path, binding.task_context_sha256, "Week-3 task context"),
        (resolver_config_path, binding.resolver_config_sha256, "Week-3 resolver config"),
    )
    for path, digest, label in week3_hashes:
        _assert_hash(path, digest, label)

    output = _create_output_directory(args.output)
    _write_json_exclusive(
        output / "physical_belief.json",
        belief.model_dump(mode="json", exclude_none=True),
    )
    _write_json_exclusive(
        output / "planning_projection.json",
        projection.model_dump(mode="json", exclude_none=True),
    )
    _write_json_exclusive(
        output / "resolver_config.json",
        resolver_config.model_dump(mode="json"),
    )
    _write_json_exclusive(
        output / "input_binding.json",
        binding.model_dump(mode="json"),
    )
    _write_json_exclusive(
        output / "constraint_trace.json",
        [entry.model_dump(mode="json") for entry in belief.constraint_trace],
    )
    compiler_scene_path = None
    if projection.scene is not None:
        compiler_scene_path = output / "compiler_scene.json"
        _write_json_exclusive(
            compiler_scene_path,
            projection.scene.model_dump(mode="json", exclude_none=True),
        )

    pipeline_record: Dict[str, object] = {
        "requested": domain_path is not None,
        "planner_requested": args.plan,
        "allow_unknown": args.allow_unknown,
        "mode": "unsafe_diagnostic" if args.allow_unknown else "fail_closed",
        "status": "not_requested",
    }
    exit_code = 0 if projection.status == ProjectionStatus.READY else 2
    if domain_path is not None:
        pipeline_record["domain"] = {
            "path": str(domain_path),
            "sha256": domain_sha256,
        }
        if spec_path is not None:
            pipeline_record["observation_spec"] = {
                "path": str(spec_path),
                "sha256": spec_sha256,
            }
        if compiler_scene_path is None:
            pipeline_record["status"] = "skipped_projection_not_ready"
            exit_code = 2
        else:
            try:
                pipeline_result = oracle_phygraph_pipeline(
                    oracle_scene_path=compiler_scene_path,
                    meta_domain_path=domain_path,
                    save_dir=output / "compiler",
                    observation_spec_path=spec_path,
                    run_planner=args.plan,
                    reject_unsafe_observations=not args.allow_unknown,
                )
                pipeline_record["status"] = (
                    "complete"
                    if not args.plan or pipeline_result.plan_path is not None
                    else "no_plan"
                )
                pipeline_record["compiled_scene_id"] = pipeline_result.compilation.scene_id
                if pipeline_result.plan_path is not None:
                    pipeline_record["plan_path"] = pipeline_result.plan_path.relative_to(
                        output
                    ).as_posix()
                if args.plan and pipeline_result.plan_path is None:
                    exit_code = 2
                _assert_hash(domain_path, domain_sha256, "UniDomain JSON domain")
                if spec_path is not None and spec_sha256 is not None:
                    _assert_hash(spec_path, spec_sha256, "observation spec")
            except Exception as error:  # Preserve partial compiler artifacts for audit.
                pipeline_record["status"] = "failed"
                pipeline_record["error"] = {
                    "type": type(error).__name__,
                    "message": str(error),
                }
                exit_code = 2

    integrity_record: Dict[str, object] = {"status": "verified_after_execution"}
    try:
        _reverify_week2_inputs(inputs)
        reverified_study = _verified_study(
            study_path,
            inputs.root,
            phase="inference",
            label="Week-3 inference study manifest",
        )
        if (
            reverified_study.sha256 != inference_study.sha256
            or reverified_study.runtime_environment
            != inference_study.runtime_environment
        ):
            raise ValueError("Inference study changed during execution")
        for path, digest, label in week3_hashes:
            _assert_hash(path, digest, label)
    except Exception as error:
        integrity_record = {
            "status": "input_changed_during_execution",
            "error": {"type": type(error).__name__, "message": str(error)},
        }
        exit_code = 2

    manifest = {
        "schema_version": "week3-resolution-run-v1",
        "command": "resolve",
        "created_at": _utc_now(),
        "status": "complete" if exit_code == 0 else "fail_closed",
        "formal_result": not args.allow_unknown,
        "write_policy": "create_only_no_overwrite_with_sha256_receipt",
        "strategy": args.strategy,
        "projection_status": projection.status.value,
        "projection_blockers": projection.blockers,
        "strict_week2_provenance": _strict_provenance(inputs),
        "input_binding": binding.model_dump(mode="json"),
        "week3_inputs": {
            "inference_study_manifest": {
                "path": str(study_path),
                "sha256": study_sha256,
                "study_id": study.study_id,
                "verified_artifact_count": (
                    inference_study.verified_artifact_count
                ),
                "sample_index": sample_index,
            },
            "runtime_environment": inference_study.runtime_environment,
            "role_catalog": {
                "path": str(role_catalog_path),
                "sha256": binding.role_catalog_sha256,
                "catalog_id": catalog.catalog_id,
            },
            "task_context": {
                "path": str(task_context_path),
                "sha256": binding.task_context_sha256,
                "scene_id": context.scene_id,
            },
            "resolver_config": {
                "path": str(resolver_config_path),
                "sha256": binding.resolver_config_sha256,
                "config_id": resolver_config.config_id,
            },
        },
        "input_integrity": integrity_record,
        "pipeline": pipeline_record,
        "artifacts": _output_artifacts(output),
    }
    manifest_path = output / "resolution_manifest.json"
    _write_json_exclusive(manifest_path, manifest)
    print(f"Physical belief -> {output / 'physical_belief.json'}")
    print(f"Planning projection ({projection.status.value}) -> {output / 'planning_projection.json'}")
    print(f"Resolution manifest -> {manifest_path}")
    if pipeline_record.get("status") == "failed":
        print(
            f"Compiler/planner failed: {pipeline_record['error']}",
            file=sys.stderr,
        )
    return exit_code


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "verify-release":
        return _run_verify_release(args)
    if args.command == "sparse-evaluate":
        return _run_sparse_evaluate(args)
    if args.command == "evaluate-belief":
        return _run_evaluate_belief(args)
    if args.command == "validate-plan":
        return _run_validate_plan(args)
    if args.command == "resolve":
        return _run_resolve(args)
    raise AssertionError(f"Unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
