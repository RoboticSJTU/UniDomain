"""Auditable create-only execution for one structured multimodal reviewer."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import (
    Callable,
    Dict,
    Generic,
    List,
    Mapping,
    Optional,
    Protocol,
    Sequence,
    Type,
    TypeVar,
    Union,
)

from pydantic import BaseModel, ValidationError

ValidatedModel = TypeVar("ValidatedModel", bound=BaseModel)


class StructuredReviewAgent(Protocol):
    model: str

    def call(
        self,
        prompt: str,
        image_path_list: Optional[List[Path]] = None,
        n: int = 1,
    ) -> Union[str, List[str]]:
        """Return one agent-level response."""


@dataclass(frozen=True)
class StructuredStageResult(Generic[ValidatedModel]):
    validated: ValidatedModel
    stage_dir: Path
    manifest_path: Path


class StructuredReviewValidationError(RuntimeError):
    """All reviewer responses failed strict local validation."""


def _canonical_json(value: object) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ) + "\n"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _write_bytes_atomic_exclusive(path: Path, content: bytes) -> None:
    """Publish complete bytes without overwriting or exposing a partial file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        os.link(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_text_atomic_exclusive(path: Path, content: str) -> None:
    _write_bytes_atomic_exclusive(path, content.encode("utf-8"))


def _receipt(path: Path, root: Path) -> Dict[str, str]:
    content = path.read_bytes()
    return {
        "path": path.relative_to(root).as_posix(),
        "sha256": _sha256_bytes(content),
    }


def _schema_without_titles(model: Type[BaseModel]) -> Dict[str, object]:
    schema = model.model_json_schema()

    def strip_titles(value: object) -> object:
        if isinstance(value, dict):
            return {
                key: strip_titles(child)
                for key, child in value.items()
                if key != "title"
            }
        if isinstance(value, list):
            return [strip_titles(child) for child in value]
        return value

    return strip_titles(schema)


def _sampling_metadata(agent: StructuredReviewAgent) -> Dict[str, object]:
    kwargs = getattr(agent, "kwargs", getattr(agent, "_kwargs", {}))
    if not isinstance(kwargs, Mapping):
        return {}
    temperature = kwargs.get("temperature")
    if (
        isinstance(temperature, (int, float))
        and not isinstance(temperature, bool)
    ):
        return {"temperature": float(temperature)}
    return {}


def run_structured_stage(
    *,
    agent: StructuredReviewAgent,
    prompt: str,
    inference_view: BaseModel,
    image_path: Union[str, Path],
    validator: Type[ValidatedModel],
    stage_dir: Union[str, Path],
    max_attempts: int = 3,
    semantic_validator: Optional[
        Callable[[ValidatedModel], Sequence[str]]
    ] = None,
) -> StructuredStageResult[ValidatedModel]:
    """Run one reviewer with immutable prompt, responses, and validation trace.

    ``semantic_validator`` runs after Pydantic validation and returns explicit
    contextual errors, such as reconstruction confidence or graph-consistency
    blockers.  A non-empty result is fed back to the same reviewer stage and
    consumes one of ``max_attempts`` just like a schema-invalid response.
    """

    if max_attempts < 1:
        raise ValueError("max_attempts must be positive")
    output = Path(stage_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    image = Path(image_path).expanduser().resolve()
    if not image.is_file():
        raise FileNotFoundError(image)

    inference_path = output / "inference_view.json"
    schema_path = output / "schema.json"
    prompt_path = output / "prompt.txt"
    _write_text_atomic_exclusive(
        inference_path,
        _canonical_json(inference_view.model_dump(mode="json")),
    )
    _write_text_atomic_exclusive(
        schema_path,
        _canonical_json(_schema_without_titles(validator)),
    )
    _write_text_atomic_exclusive(prompt_path, prompt)

    started = time.perf_counter_ns()
    attempt_receipts = []
    attempt_prompt = prompt
    exhaustion_reason = "schema_validation_exhausted"
    for attempt in range(1, max_attempts + 1):
        attempt_started = time.perf_counter_ns()
        attempt_prompt_path = output / f"attempt_{attempt:02d}_prompt.txt"
        _write_text_atomic_exclusive(attempt_prompt_path, attempt_prompt)
        attempt_prompt_receipt = _receipt(attempt_prompt_path, output)
        try:
            response = agent.call(
                attempt_prompt,
                image_path_list=[image],
                n=1,
            )
        except Exception as error:
            record = {
                "attempt": attempt,
                "status": "agent_error",
                "error_type": type(error).__name__,
                "attempt_prompt": attempt_prompt_receipt,
                "latency_seconds": (
                    time.perf_counter_ns() - attempt_started
                )
                / 1e9,
            }
            record_path = output / f"attempt_{attempt:02d}_record.json"
            _write_text_atomic_exclusive(
                record_path,
                _canonical_json(record),
            )
            failure = {
                "schema_version": "unidomain-structured-stage-failure-v1",
                "model": agent.model,
                "sampling": _sampling_metadata(agent),
                "input": _receipt(inference_path, output),
                "schema": _receipt(schema_path, output),
                "prompt": _receipt(prompt_path, output),
                "attempts": [*attempt_receipts, _receipt(record_path, output)],
                "failure": "agent_error",
                "latency_seconds": (
                    time.perf_counter_ns() - started
                )
                / 1e9,
            }
            _write_text_atomic_exclusive(
                output / "failure_manifest.json",
                _canonical_json(failure),
            )
            raise
        if not isinstance(response, str):
            raise TypeError("Structured reviewer must return one string")

        response_path = output / f"attempt_{attempt:02d}_agent_response.txt"
        _write_text_atomic_exclusive(response_path, response)
        response_receipt = _receipt(response_path, output)
        try:
            validated = validator.model_validate_json(response)
        except ValidationError as error:
            feedback_rows = [
                (
                    ".".join(str(item) for item in detail["loc"])
                    + ": "
                    + str(detail["msg"])
                )
                for detail in error.errors()
            ]
            record = {
                "attempt": attempt,
                "status": "schema_error",
                "agent_response": response_receipt,
                "attempt_prompt": attempt_prompt_receipt,
                "validation_error_count": error.error_count(),
                "validation_feedback": feedback_rows,
                "latency_seconds": (
                    time.perf_counter_ns() - attempt_started
                )
                / 1e9,
            }
            record_path = output / f"attempt_{attempt:02d}_record.json"
            _write_text_atomic_exclusive(
                record_path,
                _canonical_json(record),
            )
            attempt_receipts.append(_receipt(record_path, output))
            attempt_prompt = (
                prompt
                + "\n\nYour previous response failed validation. Return a "
                "corrected JSON object. Fix every item below:\n- "
                + "\n- ".join(feedback_rows)
            )
            exhaustion_reason = "schema_validation_exhausted"
            continue

        semantic_feedback = (
            []
            if semantic_validator is None
            else list(semantic_validator(validated))
        )
        if any(
            not isinstance(item, str) or not item.strip()
            for item in semantic_feedback
        ):
            raise TypeError(
                "semantic_validator must return non-empty error strings"
            )
        if semantic_feedback:
            candidate_path = (
                output / f"attempt_{attempt:02d}_validated_candidate.json"
            )
            _write_text_atomic_exclusive(
                candidate_path,
                _canonical_json(validated.model_dump(mode="json")),
            )
            record = {
                "attempt": attempt,
                "status": "semantic_error",
                "agent_response": response_receipt,
                "attempt_prompt": attempt_prompt_receipt,
                "validated_candidate": _receipt(candidate_path, output),
                "validation_error_count": len(semantic_feedback),
                "validation_feedback": semantic_feedback,
                "latency_seconds": (
                    time.perf_counter_ns() - attempt_started
                )
                / 1e9,
            }
            record_path = output / f"attempt_{attempt:02d}_record.json"
            _write_text_atomic_exclusive(
                record_path,
                _canonical_json(record),
            )
            attempt_receipts.append(_receipt(record_path, output))
            attempt_prompt = (
                prompt
                + "\n\nYour previous JSON matched the schema but failed "
                "contextual reconstruction validation. Return a corrected "
                "JSON object whose contextual semantics satisfy every item "
                "below:\n- "
                + "\n- ".join(semantic_feedback)
            )
            exhaustion_reason = "semantic_validation_exhausted"
            continue

        validated_path = output / "validated.json"
        _write_text_atomic_exclusive(
            validated_path,
            _canonical_json(validated.model_dump(mode="json")),
        )
        record = {
            "attempt": attempt,
            "status": "valid",
            "agent_response": response_receipt,
            "attempt_prompt": attempt_prompt_receipt,
            "validated": _receipt(validated_path, output),
            "latency_seconds": (
                time.perf_counter_ns() - attempt_started
            )
            / 1e9,
        }
        record_path = output / f"attempt_{attempt:02d}_record.json"
        _write_text_atomic_exclusive(record_path, _canonical_json(record))
        attempt_receipts.append(_receipt(record_path, output))
        manifest = {
            "schema_version": "unidomain-structured-stage-run-v1",
            "model": agent.model,
            "sampling": _sampling_metadata(agent),
            "input": _receipt(inference_path, output),
            "schema": _receipt(schema_path, output),
            "prompt": _receipt(prompt_path, output),
            "image_sha256": _sha256_bytes(image.read_bytes()),
            "attempts": attempt_receipts,
            "accepted_attempt": attempt,
            "validated": _receipt(validated_path, output),
            "latency_seconds": (
                time.perf_counter_ns() - started
            )
            / 1e9,
        }
        manifest_path = output / "stage_manifest.json"
        _write_text_atomic_exclusive(
            manifest_path,
            _canonical_json(manifest),
        )
        return StructuredStageResult(
            validated=validated,
            stage_dir=output,
            manifest_path=manifest_path,
        )

    failure = {
        "schema_version": "unidomain-structured-stage-failure-v1",
        "model": agent.model,
        "sampling": _sampling_metadata(agent),
        "input": _receipt(inference_path, output),
        "schema": _receipt(schema_path, output),
        "prompt": _receipt(prompt_path, output),
        "attempts": attempt_receipts,
        "failure": exhaustion_reason,
        "latency_seconds": (time.perf_counter_ns() - started) / 1e9,
    }
    _write_text_atomic_exclusive(
        output / "failure_manifest.json",
        _canonical_json(failure),
    )
    raise StructuredReviewValidationError(
        f"{validator.__name__} failed after {max_attempts} attempts"
    )


def structured_stage_attempt_count(
    stage_dir: Union[str, Path],
) -> int:
    """Read the number of actual schema/semantic attempts from one stage."""

    output = Path(stage_dir).expanduser().resolve()
    manifest_path = output / "stage_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return int(manifest["accepted_attempt"])
    failure_path = output / "failure_manifest.json"
    if failure_path.is_file():
        failure = json.loads(failure_path.read_text(encoding="utf-8"))
        attempts = failure.get("attempts", [])
        if not isinstance(attempts, list):
            raise ValueError("structured-stage failure attempts must be a list")
        return len(attempts)
    return 0


__all__ = [
    "StructuredReviewAgent",
    "StructuredReviewValidationError",
    "StructuredStageResult",
    "run_structured_stage",
    "structured_stage_attempt_count",
]
