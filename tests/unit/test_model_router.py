"""Unit tests for ModelsConfig validation and ModelRouter selection."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from personal_ai.core.exceptions import ConfigurationError, ModelRoutingError
from personal_ai.core.task_manager import TaskType
from personal_ai.models.provider import ChatMessage, ModelInfo, ModelProvider, ModelResponse
from personal_ai.models.router import ModelRouter, load_models_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class StubProvider(ModelProvider):
    """Deterministic in-memory ModelProvider for router unit tests."""

    def __init__(self, model_name: str, *, available: bool = True) -> None:
        self._model_name = model_name
        self._available = available

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> ModelResponse:
        return ModelResponse(
            content=f"stub:{self._model_name}",
            provider="stub",
            model_name=self._model_name,
            duration_ms=1,
        )

    def get_model_info(self) -> ModelInfo:
        return ModelInfo(
            provider="stub",
            model_name=self._model_name,
            context_length=2048,
            is_local=True,
        )

    def is_available(self) -> bool:
        return self._available


def test_load_default_project_models_yaml() -> None:
    """Verify repository config/models.yaml validates and registers enabled local models."""
    config = load_models_config(project_root=PROJECT_ROOT)
    router = ModelRouter.from_config(config)

    models = router.list_models()
    assert "local_coding" in models
    assert "local_reasoning" in models
    assert "external_default" not in models  # disabled by default

    coding_alias, _ = router.resolve(TaskType.CODING)
    math_alias, _ = router.resolve(TaskType.MATHEMATICAL_REASONING)
    assert coding_alias == "local_coding"
    assert math_alias == "local_reasoning"


def test_router_explicit_override_and_unknown_alias() -> None:
    """Verify explicit model alias overrides routing and rejects unknown aliases."""
    router = ModelRouter(
        providers={
            "coding": StubProvider("coder"),
            "reasoning": StubProvider("reasoner"),
        },
        default_model="coding",
        routing={TaskType.CODING: "coding", TaskType.MATHEMATICAL_REASONING: "reasoning"},
    )

    alias, provider = router.resolve(TaskType.CODING, model_alias="reasoning")
    assert alias == "reasoning"
    assert provider.get_model_info().model_name == "reasoner"

    with pytest.raises(ModelRoutingError, match="not enabled or registered"):
        router.resolve(TaskType.CODING, model_alias="unknown")


def test_router_fallback_when_primary_unavailable() -> None:
    """Verify router falls back to next available provider when check_availability=True."""
    router = ModelRouter(
        providers={
            "primary": StubProvider("primary-model", available=False),
            "secondary": StubProvider("secondary-model", available=True),
        },
        default_model="primary",
        routing={TaskType.CODING: "primary"},
        fallback_order=["primary", "secondary"],
    )

    alias, provider = router.resolve(TaskType.CODING, check_availability=True)
    assert alias == "secondary"
    assert provider.get_model_info().model_name == "secondary-model"


def test_router_raises_when_all_candidates_unavailable() -> None:
    """Verify clear error when no candidate provider is available."""
    router = ModelRouter(
        providers={"only": StubProvider("only-model", available=False)},
        default_model="only",
    )

    with pytest.raises(ModelRoutingError, match="No available model provider"):
        router.resolve(TaskType.GENERAL, check_availability=True)


def test_models_config_rejects_invalid_references(tmp_path: Path) -> None:
    """Verify invalid default_model or missing api_key_env fails validation."""
    bad_ref = tmp_path / "bad_models.yaml"
    bad_ref.write_text(
        "default_model: ghost\n"
        "models:\n"
        "  local:\n"
        "    provider_type: ollama\n"
        "    model_name: qwen\n"
        "    base_url: http://127.0.0.1:11434\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="validation failed"):
        load_models_config(config_path=bad_ref)

    missing_key_env = tmp_path / "missing_key_env.yaml"
    missing_key_env.write_text(
        "default_model: ext\n"
        "models:\n"
        "  ext:\n"
        "    provider_type: openai_compatible\n"
        "    model_name: gpt-4o-mini\n"
        "    base_url: https://api.openai.com/v1\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigurationError, match="api_key_env"):
        load_models_config(config_path=missing_key_env)
