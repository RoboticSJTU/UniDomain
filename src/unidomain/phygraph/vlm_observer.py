"""Two-stage, image-only VLM candidate observation.

This module deliberately stops before physical consistency inference, Oracle
materialization, PDDL compilation, or planning.  It records the raw model
responses needed to audit the Week-2 perception baseline.
"""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple, Type, Union

from pydantic import BaseModel, ValidationError

from unidomain.phygraph.schemas import TruthValue
from unidomain.phygraph.vlm_schemas import (
    RawVLMCandidateScene,
    TruthProbabilities,
    VLMCategoryJudgment,
    VLMEntityCandidate,
    VLMEvidence,
    VLMExistenceJudgment,
    VLMInputMetadata,
    VLMInventoryOutput,
    VLMPropertyCandidate,
    VLMRelationCandidate,
    VLMRelationOutput,
    VLMSample,
)

PROMPT_DIR = Path(__file__).resolve().parent / "prompts"
DEFAULT_INVENTORY_PROMPT = PROMPT_DIR / "inventory_candidates.txt"
DEFAULT_RELATION_PROMPT = PROMPT_DIR / "relation_candidates.txt"
IDENTIFIER_PATTERN = re.compile(r"^[a-z][a-z0-9_-]*$")
SECRET_KEY_PATTERN = re.compile(
    r"(?:api[-_]?key|authorization|bearer|password|secret|token)",
    re.IGNORECASE,
)
REPLAY_PROTOCOL_VERSION = "week2_locked_replay_v1"


class InventoryMode(str, Enum):
    """How the entity inventory supplied to relation perception is obtained."""

    OPEN = "open_inventory"
    CLOSED = "closed_inventory"


class CandidateAgent(Protocol):
    """Small interface implemented by ``LLMAgent`` and offline test doubles."""

    model: str

    def call(
        self,
        prompt: str,
        image_path_list: Optional[List[Path]] = None,
        n: int = 1,
    ) -> Union[str, List[str]]:
        """Return one JSON response for a prompt and its image."""


@dataclass(frozen=True)
class ClosedInventoryHint:
    """System-provided identity/category pair for a closed-inventory run."""

    id: str
    category: str

    def __post_init__(self) -> None:
        for field_name, value in (("id", self.id), ("category", self.category)):
            if not IDENTIFIER_PATTERN.fullmatch(value):
                raise ValueError(f"Invalid closed-inventory {field_name}: {value!r}")

    def as_dict(self) -> Dict[str, str]:
        return {"id": self.id, "category": self.category}


@dataclass(frozen=True)
class VLMObserverResult:
    """Validated candidate outputs and their audit artifact directory."""

    inventory_mode: InventoryMode
    inventory: Optional[VLMInventoryOutput]
    closed_inventory: Tuple[ClosedInventoryHint, ...]
    relations: VLMRelationOutput
    candidate_scene: RawVLMCandidateScene
    save_dir: Path
    manifest_path: Path
    candidate_scene_path: Path


class VLMOutputValidationError(RuntimeError):
    """Raised after all raw responses fail the strict output schema."""


class ReplayAgent:
    """Sequential, network-free response source for deterministic replay."""

    def __init__(
        self,
        responses: Sequence[str],
        *,
        source_model: str = "unknown",
        source_manifest_sha256: Optional[str] = None,
    ) -> None:
        if not responses:
            raise ValueError("ReplayAgent needs at least one response")
        self._responses = list(responses)
        self._index = 0
        self.model = f"offline-replay:{source_model}"
        self.kwargs: Dict[str, Any] = {}
        if source_manifest_sha256 is not None:
            self.kwargs["source_manifest_sha256"] = source_manifest_sha256

    @classmethod
    def from_run(cls, run_dir: Union[str, Path]) -> "ReplayAgent":
        """Load all recorded attempts in original stage/attempt order."""

        source_dir = Path(run_dir).expanduser().resolve()
        manifest_path = source_dir / "run_manifest.json"
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
        responses: List[str] = []
        for stage_name in ("inventory", "relations"):
            stage = manifest["stages"].get(stage_name)
            if not stage or stage.get("source") != "model":
                continue
            _verify_source_prompt(source_dir, stage_name, stage)
            for attempt in stage.get("attempts", []):
                raw_path = attempt.get("raw_path")
                if raw_path:
                    response_bytes = _read_locked_artifact(
                        source_dir,
                        raw_path,
                        attempt.get("response_sha256"),
                        f"{stage_name} response",
                    )
                    response = response_bytes.decode("utf-8")
                    responses.append(response)
        return cls(
            responses,
            source_model=str(manifest.get("model", "unknown")),
            source_manifest_sha256=_sha256_bytes(manifest_bytes),
        )

    def call(
        self,
        prompt: str,
        image_path_list: Optional[List[Path]] = None,
        n: int = 1,
    ) -> str:
        del prompt, image_path_list
        if n != 1:
            raise ValueError("ReplayAgent only supports n=1")
        if self._index >= len(self._responses):
            raise RuntimeError("Replay responses exhausted")
        response = self._responses[self._index]
        self._index += 1
        return response

    @property
    def remaining(self) -> int:
        return len(self._responses) - self._index


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value: str) -> str:
    return _sha256_bytes(value.encode("utf-8"))


def _resolve_run_artifact(run_dir: Path, relative_path: object, label: str) -> Path:
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError(f"Replay {label} path is missing")
    relative = Path(relative_path)
    if relative.is_absolute():
        raise ValueError(f"Replay {label} path must be relative")
    path = (run_dir / relative).resolve()
    if not path.is_relative_to(run_dir):
        raise ValueError(f"Replay {label} escapes run directory: {relative_path}")
    if not path.is_file():
        raise ValueError(f"Replay {label} is missing: {relative_path}")
    return path


def _read_locked_artifact(
    run_dir: Path,
    relative_path: object,
    expected_sha256: object,
    label: str,
) -> bytes:
    if not isinstance(expected_sha256, str):
        raise ValueError(f"Replay {label} hash is missing")
    path = _resolve_run_artifact(run_dir, relative_path, label)
    content = path.read_bytes()
    if _sha256_bytes(content) != expected_sha256:
        raise ValueError(f"Replay {label} hash mismatch")
    return content


def _verify_source_prompt(run_dir: Path, stage_name: str, stage: Mapping[str, Any]) -> bytes:
    if stage.get("source") != "model":
        raise ValueError(f"Replay {stage_name} stage is not a model stage")
    return _read_locked_artifact(
        run_dir,
        stage.get("prompt_path"),
        stage.get("prompt_sha256"),
        f"{stage_name} prompt",
    )


def _write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(value.encode("utf-8"))


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _safe_json_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        safe: Dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            safe[key] = "<redacted>" if SECRET_KEY_PATTERN.search(key) else _safe_json_value(item)
        return safe
    if isinstance(value, (list, tuple)):
        return [_safe_json_value(item) for item in value]
    return f"<{type(value).__name__}>"


def _agent_metadata(agent: CandidateAgent) -> Tuple[str, Dict[str, Any]]:
    model = str(getattr(agent, "model", type(agent).__name__))
    raw_kwargs = getattr(agent, "kwargs", getattr(agent, "_kwargs", {}))
    kwargs = _safe_json_value(raw_kwargs)
    if not isinstance(kwargs, dict):
        kwargs = {"value": kwargs}
    return model, kwargs


def _render_prompt(template_path: Path, replacements: Mapping[str, str]) -> str:
    template = template_path.read_text(encoding="utf-8")
    rendered = template
    for name, value in replacements.items():
        placeholder = "{" + name + "}"
        if placeholder not in rendered:
            raise ValueError(f"Prompt template {template_path} has no {placeholder}")
        rendered = rendered.replace(placeholder, value)
    unresolved = re.findall(r"\{[a-z_][a-z0-9_]*\}", rendered)
    if unresolved:
        raise ValueError(f"Unresolved prompt placeholders in {template_path}: {unresolved}")
    return rendered


def _schema_json(model: Type[BaseModel]) -> str:
    return json.dumps(
        model.model_json_schema(),
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    )


def _normalize_closed_inventory(
    hints: Optional[Sequence[Union[ClosedInventoryHint, Mapping[str, str]]]],
) -> Tuple[ClosedInventoryHint, ...]:
    if not hints or isinstance(hints, (str, bytes)):
        raise ValueError("closed_inventory requires at least one id/category hint")
    normalized: List[ClosedInventoryHint] = []
    for hint in hints:
        if isinstance(hint, ClosedInventoryHint):
            normalized.append(hint)
            continue
        if not isinstance(hint, Mapping):
            raise ValueError("Closed-inventory hints must be id/category objects")
        extra = set(hint) - {"id", "category"}
        missing = {"id", "category"} - set(hint)
        if extra or missing:
            raise ValueError(
                "Closed-inventory hints accept exactly id/category; "
                f"missing={sorted(missing)}, extra={sorted(extra)}"
            )
        normalized.append(
            ClosedInventoryHint(id=str(hint["id"]), category=str(hint["category"]))
        )
    ids = [hint.id for hint in normalized]
    if len(ids) != len(set(ids)):
        raise ValueError("Closed-inventory ids must be unique")
    return tuple(normalized)


def _verify_current_replay_prompt(
    run_dir: Path,
    manifest: Mapping[str, Any],
    stage_name: str,
    current_prompt: str,
) -> None:
    stages = manifest.get("stages")
    if not isinstance(stages, Mapping) or stage_name not in stages:
        raise ValueError(f"Replay manifest has no {stage_name} stage")
    source_prompt = _verify_source_prompt(run_dir, stage_name, stages[stage_name])
    if source_prompt != current_prompt.encode("utf-8"):
        raise ValueError(
            f"Replay {stage_name} prompt does not match the current rendered prompt"
        )


def _validate_model_stage_protocol(
    run_dir: Path,
    stage_name: str,
    stage: Mapping[str, Any],
) -> None:
    _verify_source_prompt(run_dir, stage_name, stage)
    attempts = stage.get("attempts")
    if not isinstance(attempts, list) or not attempts:
        raise ValueError(f"Replay {stage_name} stage has no attempts")
    valid_attempts = [attempt for attempt in attempts if attempt.get("valid") is True]
    if len(valid_attempts) != 1:
        raise ValueError(f"Replay {stage_name} stage must have exactly one valid attempt")
    final_hash = stage.get("final_response_sha256")
    if final_hash != valid_attempts[0].get("response_sha256"):
        raise ValueError(f"Replay {stage_name} final response hash is inconsistent")


def _closed_pairs_from_raw_scene(
    scene: RawVLMCandidateScene,
) -> Tuple[Tuple[str, str], ...]:
    pairs = []
    for entity in scene.entities:
        if entity.origin != "supplied_inventory":
            raise ValueError("Replay closed inventory has a non-supplied raw entity")
        labels = [
            judgment.label
            for judgment in entity.category_judgments
            if judgment.judgment == TruthValue.TRUE
        ]
        if len(labels) != 1:
            raise ValueError("Replay closed inventory needs one true category per entity")
        pairs.append((entity.id, labels[0]))
    return tuple(pairs)


def _validate_replay_source(
    *,
    run_dir: Path,
    manifest: Mapping[str, Any],
    mode: InventoryMode,
    scene_id: str,
    source_task: Optional[str],
    image_hash: str,
) -> Optional[Tuple[ClosedInventoryHint, ...]]:
    if manifest.get("schema_version") != "week2-observer-v1":
        raise ValueError("Unsupported replay source manifest schema")
    if manifest.get("replay_protocol_version") != REPLAY_PROTOCOL_VERSION:
        raise ValueError("Replay protocol version mismatch")
    if manifest.get("status") != "complete":
        raise ValueError("Replay source run is not complete")
    if manifest.get("inventory_mode") != mode.value:
        raise ValueError("Replay inventory mode does not match the recorded run")
    if manifest.get("scene_id") != scene_id or manifest.get("source_task") != source_task:
        raise ValueError("Replay scene identity does not match the recorded run")
    if manifest.get("image_sha256") != image_hash:
        raise ValueError("Replay image hash does not match the recorded run")

    stages = manifest.get("stages")
    if not isinstance(stages, Mapping) or set(stages) != {"inventory", "relations"}:
        raise ValueError("Replay manifest must contain exactly inventory/relations stages")
    relation_stage = stages["relations"]
    if not isinstance(relation_stage, Mapping):
        raise ValueError("Replay relations stage is invalid")
    _validate_model_stage_protocol(run_dir, "relations", relation_stage)

    inventory_stage = stages["inventory"]
    if not isinstance(inventory_stage, Mapping):
        raise ValueError("Replay inventory stage is invalid")
    if mode == InventoryMode.OPEN:
        _validate_model_stage_protocol(run_dir, "inventory", inventory_stage)
        closed_hints = None
    else:
        if inventory_stage.get("source") != "system_id_category_hints":
            raise ValueError("Replay closed inventory source is invalid")
        if (
            inventory_stage.get("prompt_path") is not None
            or inventory_stage.get("prompt_sha256") is not None
            or inventory_stage.get("attempts") != []
            or inventory_stage.get("final_response_sha256") is not None
        ):
            raise ValueError("Replay closed inventory stage violates the system-hint protocol")
        inventory_bytes = _read_locked_artifact(
            run_dir,
            inventory_stage.get("validated_path"),
            inventory_stage.get("validated_sha256"),
            "closed inventory",
        )
        try:
            inventory_data = json.loads(inventory_bytes)
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError("Replay closed inventory is not valid UTF-8 JSON") from error
        if not isinstance(inventory_data, dict) or set(inventory_data) != {"entities"}:
            raise ValueError("Replay closed inventory must contain only entities")
        closed_hints = _normalize_closed_inventory(inventory_data["entities"])

    raw_scene_bytes = _read_locked_artifact(
        run_dir,
        manifest.get("raw_candidate_scene_path"),
        manifest.get("raw_candidate_scene_sha256"),
        "raw candidate scene",
    )
    try:
        raw_scene = RawVLMCandidateScene.model_validate_json(raw_scene_bytes)
    except ValidationError as error:
        raise ValueError("Replay raw candidate scene is invalid") from error
    if raw_scene.scene_id != scene_id or raw_scene.source_task != source_task:
        raise ValueError("Replay raw candidate scene identity is inconsistent")
    if (
        raw_scene.input.image_sha256 != image_hash
        or raw_scene.input.inventory_mode != mode.value
        or raw_scene.input.observation_scope != "image_only"
        or raw_scene.input.instruction_supplied
        or raw_scene.input.goal_supplied
    ):
        raise ValueError("Replay raw candidate scene input protocol is inconsistent")
    if closed_hints is not None:
        expected_pairs = tuple((hint.id, hint.category) for hint in closed_hints)
        if _closed_pairs_from_raw_scene(raw_scene) != expected_pairs:
            raise ValueError("Replay closed inventory disagrees with the raw candidate scene")
    return closed_hints


def _call_and_validate(
    *,
    stage_name: str,
    prompt: str,
    image_path: Path,
    save_dir: Path,
    agent: CandidateAgent,
    validator: Type[BaseModel],
    max_attempts: int,
) -> Tuple[BaseModel, Dict[str, Any]]:
    stage_dir = save_dir / stage_name
    prompt_path = stage_dir / "prompt.txt"
    _write_text(prompt_path, prompt)
    prompt_hash = _sha256_text(prompt)
    attempts: List[Dict[str, Any]] = []
    stage_start = time.perf_counter_ns()

    for attempt_index in range(1, max_attempts + 1):
        attempt_start = time.perf_counter_ns()
        try:
            response = agent.call(prompt, image_path_list=[image_path], n=1)
        except Exception as error:
            latency = (time.perf_counter_ns() - attempt_start) / 1e9
            attempts.append(
                {
                    "attempt": attempt_index,
                    "latency_seconds": latency,
                    "raw_path": None,
                    "response_sha256": None,
                    "valid": False,
                    "sample_status": "api_error",
                    "call_error": type(error).__name__,
                }
            )
            _write_json(stage_dir / "attempts.json", attempts)
            stage_manifest = {
                "source": "model",
                "prompt_path": prompt_path.relative_to(save_dir).as_posix(),
                "prompt_sha256": prompt_hash,
                "attempts": attempts,
                "final_response_sha256": None,
                "latency_seconds": (time.perf_counter_ns() - stage_start) / 1e9,
            }
            _write_json(stage_dir / "stage_manifest.json", stage_manifest)
            raise

        latency = (time.perf_counter_ns() - attempt_start) / 1e9
        if isinstance(response, list):
            if len(response) != 1:
                raise TypeError(f"{stage_name} expected one response, received {len(response)}")
            response = response[0]
        if not isinstance(response, str):
            raise TypeError(f"{stage_name} response must be str, got {type(response).__name__}")

        relative_raw_path = Path(stage_name) / "raw_attempts" / f"attempt_{attempt_index:02d}.txt"
        _write_text(save_dir / relative_raw_path, response)
        attempt_record: Dict[str, Any] = {
            "attempt": attempt_index,
            "latency_seconds": latency,
            "raw_path": relative_raw_path.as_posix(),
            "response_sha256": _sha256_text(response),
            "valid": False,
        }
        try:
            validated = validator.model_validate_json(response)
        except ValidationError as error:
            attempt_record["validation_error"] = str(error)
            try:
                json.loads(response)
            except json.JSONDecodeError:
                attempt_record["sample_status"] = "invalid_json"
            else:
                attempt_record["sample_status"] = "schema_error"
            attempts.append(attempt_record)
            _write_json(stage_dir / "attempts.json", attempts)
            if attempt_index == max_attempts:
                total_latency = (time.perf_counter_ns() - stage_start) / 1e9
                stage_manifest = {
                    "source": "model",
                    "prompt_path": prompt_path.relative_to(save_dir).as_posix(),
                    "prompt_sha256": prompt_hash,
                    "attempts": attempts,
                    "final_response_sha256": None,
                    "latency_seconds": total_latency,
                }
                _write_json(stage_dir / "stage_manifest.json", stage_manifest)
                raise VLMOutputValidationError(
                    f"{stage_name} failed strict validation after {max_attempts} attempts"
                ) from error
            continue

        attempt_record["valid"] = True
        attempt_record["sample_status"] = "valid"
        attempts.append(attempt_record)
        normalized_path = stage_dir / "validated.json"
        _write_json(normalized_path, validated.model_dump(mode="json"))
        _write_json(stage_dir / "attempts.json", attempts)
        total_latency = (time.perf_counter_ns() - stage_start) / 1e9
        stage_manifest = {
            "source": "model",
            "prompt_path": prompt_path.relative_to(save_dir).as_posix(),
            "prompt_sha256": prompt_hash,
            "attempts": attempts,
            "final_response_sha256": attempt_record["response_sha256"],
            "validated_path": normalized_path.relative_to(save_dir).as_posix(),
            "latency_seconds": total_latency,
        }
        _write_json(stage_dir / "stage_manifest.json", stage_manifest)
        return validated, stage_manifest

    raise AssertionError("unreachable validation loop")


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _sampling_metadata(kwargs: Mapping[str, Any]) -> Tuple[float, Optional[int]]:
    raw_temperature = kwargs.get("temperature", 0.0)
    if isinstance(raw_temperature, (int, float)) and not isinstance(raw_temperature, bool):
        temperature = max(0.0, float(raw_temperature))
    else:
        temperature = 0.0
    raw_seed = kwargs.get("seed")
    seed = raw_seed if isinstance(raw_seed, int) and not isinstance(raw_seed, bool) else None
    return temperature, seed


def _append_model_samples(
    *,
    stage_name: str,
    stage_manifest: Mapping[str, Any],
    model: str,
    kwargs: Mapping[str, Any],
    samples: List[VLMSample],
) -> str:
    """Persist every raw attempt and return the valid attempt's sample id."""

    temperature, seed = _sampling_metadata(kwargs)
    valid_sample_id: Optional[str] = None
    prompt_hash = stage_manifest.get("prompt_sha256")
    if not isinstance(prompt_hash, str):
        raise ValueError(f"Model stage {stage_name!r} has no prompt hash")
    for attempt in stage_manifest.get("attempts", []):
        attempt_number = int(attempt["attempt"])
        sample_id = f"{stage_name}_attempt_{attempt_number:02d}"
        status = str(attempt.get("sample_status", "valid" if attempt.get("valid") else "schema_error"))
        sample = VLMSample(
            sample_id=sample_id,
            stage=stage_name,
            model=model,
            sample_index=len(samples),
            temperature=temperature,
            seed=seed,
            prompt_sha256=prompt_hash,
            raw_response_sha256=attempt.get("response_sha256"),
            status=status,
        )
        samples.append(sample)
        if sample.status == "valid":
            if valid_sample_id is not None:
                raise ValueError(f"Model stage {stage_name!r} has multiple valid attempts")
            valid_sample_id = sample_id
    if valid_sample_id is None:
        raise ValueError(f"Model stage {stage_name!r} has no valid attempt")
    return valid_sample_id


def _positive_probabilities(confidence: float) -> TruthProbabilities:
    return TruthProbabilities(
        true=confidence,
        false=0.0,
        unknown=1.0 - confidence,
    )


def _compose_candidate_scene(
    *,
    scene_id: str,
    source_task: Optional[str],
    image_path: Path,
    image_hash: str,
    mode: InventoryMode,
    model: str,
    kwargs: Mapping[str, Any],
    stage_manifests: Mapping[str, Mapping[str, Any]],
    inventory_output: Optional[VLMInventoryOutput],
    closed_hints: Tuple[ClosedInventoryHint, ...],
    inventory_payload: Mapping[str, Any],
    relation_output: VLMRelationOutput,
) -> RawVLMCandidateScene:
    """Attach audit ids/metadata without changing any VLM judgment."""

    samples: List[VLMSample] = []
    evidence: List[VLMEvidence] = []
    entities: List[VLMEntityCandidate] = []

    if mode == InventoryMode.OPEN:
        if inventory_output is None:
            raise ValueError("Open-inventory composition needs validated inventory output")
        inventory_sample_id = _append_model_samples(
            stage_name="inventory",
            stage_manifest=stage_manifests["inventory"],
            model=model,
            kwargs=kwargs,
            samples=samples,
        )
        inventory_rows = [
            (entity.id, entity.category, float(entity.confidence), entity.evidence)
            for entity in inventory_output.entities
        ]
        entity_origin = "vlm_detected"
        evidence_type = "full_image"
    else:
        system_response = _canonical_json(inventory_payload)
        inventory_sample_id = "inventory_system_0001"
        samples.append(
            VLMSample(
                sample_id=inventory_sample_id,
                stage="system_inventory",
                model="system_closed_inventory",
                sample_index=0,
                temperature=0.0,
                seed=None,
                prompt_sha256=_sha256_text("closed_inventory_id_category_v1"),
                raw_response_sha256=_sha256_text(system_response),
                status="valid",
            )
        )
        inventory_rows = [
            (
                hint.id,
                hint.category,
                1.0,
                f"System closed-inventory hint: id={hint.id}, category={hint.category}",
            )
            for hint in closed_hints
        ]
        entity_origin = "supplied_inventory"
        evidence_type = "inventory"

    for index, (entity_id, category, confidence, observation) in enumerate(
        inventory_rows,
        start=1,
    ):
        evidence_id = f"inventory_evidence_{index:04d}"
        evidence.append(
            VLMEvidence(
                evidence_id=evidence_id,
                sample_id=inventory_sample_id,
                evidence_type=evidence_type,
                observation=observation,
            )
        )
        probabilities = _positive_probabilities(confidence)
        entities.append(
            VLMEntityCandidate(
                id=entity_id,
                origin=entity_origin,
                existence=VLMExistenceJudgment(
                    candidate_id=f"entity_existence_{index:04d}",
                    sample_id=inventory_sample_id,
                    judgment=TruthValue.TRUE,
                    confidence=confidence,
                    probabilities=probabilities,
                    evidence_ids=[evidence_id],
                ),
                category_judgments=[
                    VLMCategoryJudgment(
                        candidate_id=f"entity_category_{index:04d}",
                        sample_id=inventory_sample_id,
                        judgment=TruthValue.TRUE,
                        confidence=confidence,
                        probabilities=probabilities,
                        evidence_ids=[evidence_id],
                        label=category,
                    )
                ],
                role_judgments=[],
            )
        )

    relation_sample_id = _append_model_samples(
        stage_name="relations",
        stage_manifest=stage_manifests["relations"],
        model=model,
        kwargs=kwargs,
        samples=samples,
    )
    relation_candidates: List[VLMRelationCandidate] = []
    for index, prediction in enumerate(relation_output.relation_candidates, start=1):
        evidence_id = f"relation_evidence_{index:04d}"
        evidence.append(
            VLMEvidence(
                evidence_id=evidence_id,
                sample_id=relation_sample_id,
                evidence_type="full_image",
                observation=prediction.evidence,
            )
        )
        relation_candidates.append(
            VLMRelationCandidate(
                candidate_id=f"relation_candidate_{index:04d}",
                sample_id=relation_sample_id,
                judgment=prediction.judgment,
                confidence=prediction.confidence,
                probabilities=prediction.probabilities,
                evidence_ids=[evidence_id],
                uncertainty_reason=prediction.uncertainty_reason,
                kind=prediction.kind,
                subject=prediction.subject,
                target=prediction.target,
                query_group=prediction.query_group,
                rank=prediction.rank,
            )
        )

    property_candidates: List[VLMPropertyCandidate] = []
    for index, prediction in enumerate(relation_output.property_candidates, start=1):
        evidence_id = f"property_evidence_{index:04d}"
        evidence.append(
            VLMEvidence(
                evidence_id=evidence_id,
                sample_id=relation_sample_id,
                evidence_type="full_image",
                observation=prediction.evidence,
            )
        )
        property_candidates.append(
            VLMPropertyCandidate(
                candidate_id=f"property_candidate_{index:04d}",
                sample_id=relation_sample_id,
                judgment=prediction.judgment,
                confidence=prediction.confidence,
                probabilities=prediction.probabilities,
                evidence_ids=[evidence_id],
                uncertainty_reason=prediction.uncertainty_reason,
                predicate=prediction.predicate,
                arguments=prediction.arguments,
            )
        )

    return RawVLMCandidateScene(
        scene_id=scene_id,
        source_task=source_task,
        input=VLMInputMetadata(
            image=str(image_path),
            image_sha256=image_hash,
            observation_scope="image_only",
            inventory_mode=mode.value,
            instruction_supplied=False,
            goal_supplied=False,
            prompt_version="week2_image_only_two_stage_v1",
            ontology_version="phygraph_physical_relations_v0_2",
        ),
        samples=samples,
        evidence=evidence,
        entities=entities,
        relation_candidates=relation_candidates,
        property_candidates=property_candidates,
    )


def observe_image_only_candidates(
    image_path: Union[str, Path],
    save_dir: Union[str, Path],
    *,
    scene_id: str,
    source_task: Optional[str] = None,
    inventory_mode: Union[InventoryMode, str] = InventoryMode.OPEN,
    agent: Optional[CandidateAgent] = None,
    closed_inventory: Optional[
        Sequence[Union[ClosedInventoryHint, Mapping[str, str]]]
    ] = None,
    replay_dir: Optional[Union[str, Path]] = None,
    max_validation_attempts: int = 3,
    inventory_prompt_path: Union[str, Path] = DEFAULT_INVENTORY_PROMPT,
    relation_prompt_path: Union[str, Path] = DEFAULT_RELATION_PROMPT,
) -> VLMObserverResult:
    """Extract inventory and relation candidates from an image only.

    The signature intentionally has no instruction, goal, role, relation, domain,
    Oracle, or planner arguments.  In open mode the VLM first extracts entities;
    in closed mode the caller may supply only entity ids and visual categories.
    """

    output_dir = Path(save_dir).expanduser().resolve()
    replay_source = (
        Path(replay_dir).expanduser().resolve()
        if replay_dir is not None
        else None
    )
    if replay_source == output_dir:
        raise ValueError("Replay output directory must differ from the source run")
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_scene_path = output_dir / "raw_candidate_scene.json"
    if candidate_scene_path.is_file() or candidate_scene_path.is_symlink():
        candidate_scene_path.unlink()

    try:
        mode = InventoryMode(inventory_mode)
    except ValueError as error:
        raise ValueError(f"Unsupported inventory mode: {inventory_mode!r}") from error
    if max_validation_attempts < 1:
        raise ValueError("max_validation_attempts must be at least 1")
    if not scene_id.strip():
        raise ValueError("scene_id must be non-empty")
    if source_task is not None and not source_task.strip():
        raise ValueError("source_task must be non-empty when supplied")
    if agent is not None and replay_dir is not None:
        raise ValueError("Pass either agent or replay_dir, not both")
    if isinstance(agent, ReplayAgent):
        raise ValueError("ReplayAgent must be used through replay_dir for protocol validation")

    image = Path(image_path).expanduser().resolve()
    if not image.is_file():
        raise FileNotFoundError(image)
    mime_type, _ = mimetypes.guess_type(str(image))
    if not mime_type or not mime_type.startswith("image/"):
        raise ValueError(f"Input is not a recognized image: {image}")
    source_replay_manifest: Optional[Mapping[str, Any]] = None
    replay_closed_hints: Optional[Tuple[ClosedInventoryHint, ...]] = None
    image_hash = _sha256_bytes(image.read_bytes())
    if replay_source is not None:
        replay_manifest_data = json.loads(
            (replay_source / "run_manifest.json").read_text(encoding="utf-8")
        )
        if not isinstance(replay_manifest_data, Mapping):
            raise ValueError("Replay source manifest must be a JSON object")
        source_replay_manifest = replay_manifest_data
        replay_closed_hints = _validate_replay_source(
            run_dir=replay_source,
            manifest=source_replay_manifest,
            mode=mode,
            scene_id=scene_id,
            source_task=source_task,
            image_hash=image_hash,
        )
        agent = ReplayAgent.from_run(replay_source)
    if agent is None:
        raise ValueError("An injected agent or replay_dir is required; no API client is created implicitly")

    model, kwargs = _agent_metadata(agent)
    manifest: Dict[str, Any] = {
        "schema_version": "week2-observer-v1",
        "replay_protocol_version": REPLAY_PROTOCOL_VERSION,
        "scene_id": scene_id,
        "source_task": source_task,
        "inventory_mode": mode.value,
        "image_path": str(image),
        "image_sha256": image_hash,
        "model": model,
        "kwargs": kwargs,
        "offline_replay": isinstance(agent, ReplayAgent),
        "stages": {},
    }
    if source_replay_manifest is not None:
        manifest["source_run_model"] = source_replay_manifest.get("model")

    inventory_output: Optional[VLMInventoryOutput] = None
    closed_hints: Tuple[ClosedInventoryHint, ...] = ()
    try:
        if mode == InventoryMode.OPEN:
            if closed_inventory is not None:
                raise ValueError("closed_inventory hints are not allowed in open_inventory mode")
            inventory_prompt = _render_prompt(
                Path(inventory_prompt_path).expanduser().resolve(),
                {"output_schema": _schema_json(VLMInventoryOutput)},
            )
            if replay_source is not None:
                _verify_current_replay_prompt(
                    replay_source,
                    source_replay_manifest,
                    "inventory",
                    inventory_prompt,
                )
            validated_inventory, inventory_stage = _call_and_validate(
                stage_name="inventory",
                prompt=inventory_prompt,
                image_path=image,
                save_dir=output_dir,
                agent=agent,
                validator=VLMInventoryOutput,
                max_attempts=max_validation_attempts,
            )
            inventory_output = validated_inventory  # type: ignore[assignment]
            inventory_payload = {
                "entities": [
                    {"id": entity.id, "category": entity.category}
                    for entity in inventory_output.entities
                ]
            }
            manifest["stages"]["inventory"] = inventory_stage
        else:
            if replay_source is not None:
                if replay_closed_hints is None:
                    raise ValueError("Replay source has no locked closed inventory")
                if closed_inventory is not None:
                    supplied_replay_hints = _normalize_closed_inventory(closed_inventory)
                    if supplied_replay_hints != replay_closed_hints:
                        raise ValueError("Replay closed inventory differs from the source run")
                closed_hints = replay_closed_hints
            else:
                closed_hints = _normalize_closed_inventory(closed_inventory)
            inventory_payload = {"entities": [hint.as_dict() for hint in closed_hints]}
            closed_inventory_path = output_dir / "inventory" / "validated.json"
            _write_json(closed_inventory_path, inventory_payload)
            inventory_stage = {
                "source": "system_id_category_hints",
                "prompt_path": None,
                "prompt_sha256": None,
                "attempts": [],
                "final_response_sha256": None,
                "validated_path": closed_inventory_path.relative_to(output_dir).as_posix(),
                "validated_sha256": _sha256_bytes(closed_inventory_path.read_bytes()),
                "latency_seconds": 0.0,
            }
            _write_json(output_dir / "inventory" / "stage_manifest.json", inventory_stage)
            manifest["stages"]["inventory"] = inventory_stage

        relation_prompt = _render_prompt(
            Path(relation_prompt_path).expanduser().resolve(),
            {
                "inventory_json": json.dumps(
                    inventory_payload,
                    ensure_ascii=False,
                    indent=2,
                    sort_keys=True,
                ),
                "output_schema": _schema_json(VLMRelationOutput),
            },
        )
        if replay_source is not None:
            _verify_current_replay_prompt(
                replay_source,
                source_replay_manifest,
                "relations",
                relation_prompt,
            )
        validated_relations, relation_stage = _call_and_validate(
            stage_name="relations",
            prompt=relation_prompt,
            image_path=image,
            save_dir=output_dir,
            agent=agent,
            validator=VLMRelationOutput,
            max_attempts=max_validation_attempts,
        )
        relations = validated_relations  # type: ignore[assignment]
        manifest["stages"]["relations"] = relation_stage
        candidate_scene = _compose_candidate_scene(
            scene_id=scene_id,
            source_task=source_task,
            image_path=image,
            image_hash=image_hash,
            mode=mode,
            model=model,
            kwargs=kwargs,
            stage_manifests=manifest["stages"],
            inventory_output=inventory_output,
            closed_hints=closed_hints,
            inventory_payload=inventory_payload,
            relation_output=relations,
        )
        _write_json(candidate_scene_path, candidate_scene.model_dump(mode="json"))
        manifest["raw_candidate_scene_path"] = candidate_scene_path.relative_to(
            output_dir
        ).as_posix()
        manifest["raw_candidate_scene_sha256"] = _sha256_bytes(
            candidate_scene_path.read_bytes()
        )
        manifest["total_latency_seconds"] = sum(
            float(stage["latency_seconds"])
            for stage in manifest["stages"].values()
        )
        manifest["status"] = "complete"
        manifest_path = output_dir / "run_manifest.json"
        _write_json(manifest_path, manifest)
    except Exception:
        if candidate_scene_path.is_file() or candidate_scene_path.is_symlink():
            candidate_scene_path.unlink()
        for stage_name in ("inventory", "relations"):
            stage_path = output_dir / stage_name / "stage_manifest.json"
            if stage_name not in manifest["stages"] and stage_path.exists():
                manifest["stages"][stage_name] = json.loads(
                    stage_path.read_text(encoding="utf-8")
                )
        manifest["status"] = "failed"
        _write_json(output_dir / "run_manifest.json", manifest)
        raise

    return VLMObserverResult(
        inventory_mode=mode,
        inventory=inventory_output,
        closed_inventory=closed_hints,
        relations=relations,
        candidate_scene=candidate_scene,
        save_dir=output_dir,
        manifest_path=manifest_path,
        candidate_scene_path=candidate_scene_path,
    )


__all__ = [
    "CandidateAgent",
    "ClosedInventoryHint",
    "InventoryMode",
    "ReplayAgent",
    "VLMObserverResult",
    "VLMOutputValidationError",
    "observe_image_only_candidates",
]
