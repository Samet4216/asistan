"""Configuration-driven Model Router selecting providers by task type."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from personal_ai.core.exceptions import ConfigurationError, ModelRoutingError
from personal_ai.core.task_manager import TaskType
from personal_ai.models.custom_provider import CustomTransformerProvider
from personal_ai.models.external_provider import OpenAICompatibleProvider
from personal_ai.models.local_provider import OllamaProvider
from personal_ai.models.provider import ModelInfo, ModelProvider

ProviderTypeName = Literal["ollama", "openai_compatible", "custom_transformer"]

DEFAULT_MODELS_CONFIG_RELATIVE_PATH = Path("config") / "models.yaml"


class ModelProfileConfig(BaseModel):
    """Declarative configuration for a single model backend."""

    model_config = ConfigDict(extra="forbid")

    provider_type: ProviderTypeName
    enabled: bool = True
    model_name: str = Field(min_length=1)
    base_url: str | None = None
    api_key_env: str | None = None
    checkpoint_path: str | None = None
    tokenizer_path: str | None = None
    device: str = "auto"
    top_k: int | None = Field(default=40, ge=1)
    top_p: float | None = Field(default=0.9, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=1.0)
    context_length: int = Field(default=2048, ge=16)
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    capabilities: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _validate_provider_fields(self) -> ModelProfileConfig:
        if self.provider_type in {"ollama", "openai_compatible"} and not self.base_url:
            raise ValueError(f"{self.provider_type} provider profiles must specify 'base_url'.")
        if self.provider_type == "openai_compatible" and not self.api_key_env:
            raise ValueError("openai_compatible provider profiles must specify 'api_key_env'.")
        if self.provider_type == "custom_transformer" and (
            not self.checkpoint_path or not self.tokenizer_path
        ):
            raise ValueError(
                "custom_transformer provider profiles must specify "
                "'checkpoint_path' and 'tokenizer_path'."
            )
        return self


class ModelsConfig(BaseModel):
    """Root schema for ``config/models.yaml``."""

    model_config = ConfigDict(extra="forbid")

    default_model: str = Field(min_length=1)
    routing: dict[TaskType, str] = Field(default_factory=dict)
    fallback_order: list[str] = Field(default_factory=list)
    models: dict[str, ModelProfileConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_references(self) -> ModelsConfig:
        if self.default_model not in self.models:
            raise ValueError(f"default_model '{self.default_model}' is not defined under 'models'.")
        if not self.models[self.default_model].enabled:
            raise ValueError(f"default_model '{self.default_model}' must be enabled.")

        for task_type, alias in self.routing.items():
            if alias not in self.models:
                raise ValueError(
                    f"Routing target '{alias}' for task type '{task_type.value}' "
                    "is not defined under 'models'."
                )

        for alias in self.fallback_order:
            if alias not in self.models:
                raise ValueError(f"Fallback model '{alias}' is not defined under 'models'.")

        return self


def load_models_config(
    config_path: Path | str | None = None,
    *,
    project_root: Path | None = None,
) -> ModelsConfig:
    """Load and validate ``config/models.yaml`` (or an explicit path)."""
    root = (project_root or Path.cwd()).resolve()

    if config_path is not None:
        candidate = Path(config_path)
        resolved = candidate if candidate.is_absolute() else (root / candidate)
    else:
        env_path = os.environ.get("PERSONAL_AI_MODELS_CONFIG_FILE")
        if env_path:
            candidate = Path(env_path)
            resolved = candidate if candidate.is_absolute() else (root / candidate)
        else:
            resolved = root / DEFAULT_MODELS_CONFIG_RELATIVE_PATH

    resolved = resolved.resolve()
    if not resolved.exists():
        raise ConfigurationError(f"Models configuration file not found: '{resolved}'")

    try:
        raw_content = resolved.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigurationError(
            f"Unable to read models configuration file '{resolved}': {exc}"
        ) from exc

    try:
        parsed = yaml.safe_load(raw_content)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML syntax in '{resolved}': {exc}") from exc

    if not isinstance(parsed, dict):
        raise ConfigurationError(
            f"Models configuration file '{resolved}' must contain a top-level YAML mapping."
        )

    try:
        return ModelsConfig.model_validate(parsed)
    except ValidationError as exc:
        raise ConfigurationError(f"Models configuration validation failed:\n{exc}") from exc


def build_provider_from_profile(
    profile: ModelProfileConfig,
    *,
    transport: httpx.BaseTransport | None = None,
) -> ModelProvider:
    """Instantiate a concrete ``ModelProvider`` from a validated profile."""
    if profile.provider_type == "ollama":
        assert profile.base_url is not None
        return OllamaProvider(
            model_name=profile.model_name,
            base_url=profile.base_url,
            context_length=profile.context_length,
            timeout_seconds=profile.timeout_seconds,
            default_temperature=profile.temperature,
            capabilities=profile.capabilities,
            transport=transport,
        )

    if profile.provider_type == "custom_transformer":
        assert profile.checkpoint_path is not None
        assert profile.tokenizer_path is not None
        return CustomTransformerProvider(
            model_name=profile.model_name,
            checkpoint_path=profile.checkpoint_path,
            tokenizer_path=profile.tokenizer_path,
            context_length=profile.context_length,
            default_temperature=profile.temperature,
            top_k=profile.top_k,
            top_p=profile.top_p,
            repetition_penalty=profile.repetition_penalty,
            device=profile.device,
            capabilities=profile.capabilities,
        )

    assert profile.base_url is not None
    assert profile.api_key_env is not None
    return OpenAICompatibleProvider(
        model_name=profile.model_name,
        base_url=profile.base_url,
        api_key_env=profile.api_key_env,
        context_length=profile.context_length,
        timeout_seconds=profile.timeout_seconds,
        default_temperature=profile.temperature,
        capabilities=profile.capabilities,
        transport=transport,
    )


class ModelRouter:
    """Selects a ``ModelProvider`` for each task type with optional fallback."""

    def __init__(
        self,
        *,
        providers: dict[str, ModelProvider],
        default_model: str,
        routing: dict[TaskType, str] | None = None,
        fallback_order: list[str] | None = None,
    ) -> None:
        if not providers:
            raise ModelRoutingError("ModelRouter requires at least one registered provider.")
        if default_model not in providers:
            raise ModelRoutingError(
                f"Default model '{default_model}' is not registered in providers."
            )

        self._providers = dict(providers)
        self._default_model = default_model
        self._routing = dict(routing or {})
        self._fallback_order = list(fallback_order or [])

    @classmethod
    def from_config(
        cls,
        config: ModelsConfig,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> ModelRouter:
        """Construct a ``ModelRouter`` containing all enabled models from ``config``."""
        providers: dict[str, ModelProvider] = {}
        for alias, profile in config.models.items():
            if profile.enabled:
                providers[alias] = build_provider_from_profile(profile, transport=transport)

        enabled_routing = {
            task_type: alias for task_type, alias in config.routing.items() if alias in providers
        }
        enabled_fallback = [alias for alias in config.fallback_order if alias in providers]

        return cls(
            providers=providers,
            default_model=config.default_model,
            routing=enabled_routing,
            fallback_order=enabled_fallback,
        )

    @property
    def default_model(self) -> str:
        """Return the configured default model alias."""
        return self._default_model

    def list_models(self) -> dict[str, ModelInfo]:
        """Return static metadata for every enabled model alias."""
        return {alias: provider.get_model_info() for alias, provider in self._providers.items()}

    def get_routing_table(self) -> dict[str, str]:
        """Return task-type-to-model-alias routing mapping."""
        return {task_type.value: alias for task_type, alias in self._routing.items()}

    def check_availability(self) -> dict[str, bool]:
        """Probe availability of every enabled model provider."""
        return {alias: provider.is_available() for alias, provider in self._providers.items()}

    def resolve(
        self,
        task_type: TaskType,
        *,
        model_alias: str | None = None,
        check_availability: bool = False,
    ) -> tuple[str, ModelProvider]:
        """Resolve ``(model_alias, provider)`` for ``task_type`` or an explicit override."""
        if model_alias is not None:
            provider = self._providers.get(model_alias)
            if provider is None:
                available = ", ".join(sorted(self._providers))
                raise ModelRoutingError(
                    f"Requested model alias '{model_alias}' is not enabled or registered. "
                    f"Available aliases: {available}"
                )
            if check_availability and not provider.is_available():
                raise ModelRoutingError(
                    f"Explicitly requested model '{model_alias}' is currently unavailable."
                )
            return model_alias, provider

        primary_alias = self._routing.get(task_type, self._default_model)
        candidates: list[str] = [primary_alias]
        for alias in self._fallback_order:
            if alias not in candidates and alias in self._providers:
                candidates.append(alias)
        if self._default_model not in candidates:
            candidates.append(self._default_model)

        if not check_availability:
            chosen = candidates[0]
            return chosen, self._providers[chosen]

        for alias in candidates:
            provider = self._providers[alias]
            if provider.is_available():
                return alias, provider

        raise ModelRoutingError(
            f"No available model provider found for task type '{task_type.value}'. "
            f"Checked aliases: {', '.join(candidates)}"
        )
