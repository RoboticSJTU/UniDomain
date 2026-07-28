"""Method adapter around the existing, frozen PhySemRepair pipeline."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping, cast

from physemrepair.artifacts import artifact_receipt
from physemrepair.method.base_method import (
    AgentFactory,
    BaseMethod,
    MethodInvocation,
    RecordingReviewAgent,
    callable_source_binding,
)
from physemrepair.pipeline import (
    PhySemRepairOutcome,
    run_physem_repair,
)

PipelineCallable = Callable[..., PhySemRepairOutcome]

_PIPELINE_DEFAULTS: dict[str, object] = {
    "contract_path": None,
    "enable_visual_review": True,
    "review_max_attempts": 3,
    "review_min_confidence": 0.80,
    "require_visual_grounding": True,
    "visual_grounding_policy_path": None,
    "visual_grounding_max_attempts": 3,
}
_CONFIG_METADATA_KEYS = frozenset(
    {
        "method",
        "name",
        "schema_version",
        "target",
        "type",
        "_target_",
    }
)
_PATH_OPTION_KEYS = frozenset(
    {
        "contract_path",
        "visual_grounding_policy_path",
    }
)


def _bind_option_value(
    key: str,
    value: object,
) -> object:
    """Convert one effective option into deterministic audit metadata."""

    if value is None or isinstance(value, (bool, int, float, str)):
        if key not in _PATH_OPTION_KEYS or value is None:
            return value
    if key in _PATH_OPTION_KEYS:
        path = Path(cast(str | Path, value)).expanduser().resolve()
        if path.is_file():
            return artifact_receipt(path)
        return {
            "path": str(path),
            "missing": True,
        }
    if isinstance(value, Path):
        return str(value.expanduser().resolve())
    if isinstance(value, Mapping):
        return {
            str(child_key): _bind_option_value(
                str(child_key),
                child_value,
            )
            for child_key, child_value in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _bind_option_value(key, child)
            for child in value
        ]
    raise TypeError(
        f"Method option {key!r} is not JSON-bindable: "
        f"{type(value).__name__}"
    )


def _default_agent_factory(
    *,
    model: str,
    temperature: float,
    save_dir: Path,
) -> RecordingReviewAgent:
    """Construct the standard UniDomain agent lazily."""

    from unidomain.configs.llm import LLMAgentConfig
    from unidomain.services.llm_agent import LLMAgent

    return cast(
        RecordingReviewAgent,
        LLMAgent(
            LLMAgentConfig(
                model=model,
                kwargs={"temperature": temperature},
            ),
            save_dir,
        ),
    )


def _config_mapping(config: object | None) -> dict[str, object]:
    """Normalize mapping, dataclass, or Pydantic-style method config."""

    if config is None:
        return {}
    if isinstance(config, Mapping):
        return dict(config)
    model_dump = getattr(config, "model_dump", None)
    if callable(model_dump):
        value = model_dump(mode="python", exclude_none=True)
        if not isinstance(value, Mapping):
            raise TypeError("strategy_config.model_dump() must return a mapping")
        return dict(value)
    if is_dataclass(config) and not isinstance(config, type):
        value = asdict(config)
        if not isinstance(value, dict):
            raise TypeError("dataclass strategy_config must serialize to a mapping")
        return value
    raise TypeError(
        "strategy_config must be a mapping, dataclass, or Pydantic model"
    )


class PhySemRepairMethod(BaseMethod):
    """Create a fresh agent and invoke ``run_physem_repair`` exactly once."""

    def __init__(
        self,
        model: str = "gpt-4.1",
        *,
        temperature: float = 0.0,
        strategy_config: object | None = None,
        agent_factory: AgentFactory | None = None,
        pipeline_callable: PipelineCallable | None = None,
    ) -> None:
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-empty string")
        if isinstance(temperature, bool) or not isinstance(
            temperature,
            (int, float),
        ):
            raise TypeError("temperature must be numeric")

        raw_config = _config_mapping(strategy_config)
        unknown = sorted(
            set(raw_config).difference(
                {*_PIPELINE_DEFAULTS, *_CONFIG_METADATA_KEYS}
            )
        )
        if unknown:
            raise ValueError(
                f"Unknown PhySemRepair strategy option(s): {unknown}"
            )
        options = dict(_PIPELINE_DEFAULTS)
        options.update(
            {
                key: value
                for key, value in raw_config.items()
                if key in _PIPELINE_DEFAULTS
            }
        )

        self._model = model.strip()
        self._temperature = float(temperature)
        self._strategy_config = MappingProxyType(options)
        self._agent_factory = (
            _default_agent_factory
            if agent_factory is None
            else agent_factory
        )
        self._pipeline = (
            run_physem_repair
            if pipeline_callable is None
            else pipeline_callable
        )

    @property
    def name(self) -> str:
        return "PhySemRepair"

    @property
    def model(self) -> str:
        return self._model

    @property
    def temperature(self) -> float:
        return self._temperature

    @property
    def strategy_config(self) -> Mapping[str, object]:
        """Return immutable effective pipeline options."""

        return self._strategy_config

    @property
    def method_options(self) -> Mapping[str, object]:
        """Bind effective strategy values, including policy file bytes."""

        return {
            key: _bind_option_value(key, value)
            for key, value in sorted(self._strategy_config.items())
        }

    def invocation_binding(self) -> Mapping[str, object]:
        binding = dict(super().invocation_binding())
        binding.update(
            {
                "method_options": dict(self.method_options),
                "pipeline_source": callable_source_binding(
                    self._pipeline
                ),
                "agent_factory_source": callable_source_binding(
                    self._agent_factory
                ),
            }
        )
        return binding

    @staticmethod
    def _write_usage(
        agent: RecordingReviewAgent,
        destination: Path,
        *,
        suppress_errors: bool,
    ) -> None:
        writer = getattr(agent, "write_record", None)
        if not callable(writer):
            return
        if suppress_errors:
            try:
                writer(destination)
            except Exception:
                return
        else:
            writer(destination)

    def run(
        self,
        invocation: MethodInvocation,
    ) -> PhySemRepairOutcome:
        attempt = Path(invocation.attempt_directory).expanduser().resolve()
        attempt.mkdir(parents=True, exist_ok=True)
        output = Path(invocation.output_directory).expanduser().resolve()
        if not output.is_relative_to(attempt):
            raise ValueError(
                "method output_directory must stay inside attempt_directory"
            )

        agent = self._agent_factory(
            model=self.model,
            temperature=self.temperature,
            save_dir=attempt,
        )
        try:
            outcome = self._pipeline(
                instruction=invocation.instruction,
                image_path=invocation.image_path,
                meta_domain_path=invocation.meta_domain_path,
                problem_path=invocation.problem_path,
                source_plan_path=invocation.source_plan_path,
                first_pass_problem_path=(
                    invocation.first_pass_problem_path
                ),
                llm_agent=agent,
                output_directory=output,
                **dict(self._strategy_config),
            )
        except BaseException:
            self._write_usage(
                agent,
                attempt / "usage_summary.json",
                suppress_errors=True,
            )
            raise

        self._write_usage(
            agent,
            attempt / "usage_summary.json",
            suppress_errors=False,
        )
        return outcome


__all__ = [
    "PhySemRepairMethod",
    "PipelineCallable",
]
