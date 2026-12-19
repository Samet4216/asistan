"""Unit and Orchestrator integration tests for CustomTransformerProvider (Milestone B6)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from personal_ai.core.exceptions import ModelProviderError
from personal_ai.core.orchestrator import Orchestrator
from personal_ai.core.task_manager import TaskManager, TaskStatus, TaskType
from personal_ai.models.custom_provider import CustomTransformerProvider, format_chat_prompt
from personal_ai.models.provider import ChatMessage
from personal_ai.models.router import (
    ModelProfileConfig,
    ModelRouter,
    ModelsConfig,
    load_models_config,
)


@dataclass(frozen=True)
class _FakeGenResult:
    prompt: str
    text: str
    prompt_tokens: int
    generated_tokens: int
    total_tokens: int
    stopped_by: str
    latency_ms: float
    tokens_per_second: float
    device: str


class _FakeTextGenerator:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.last_prompt: str | None = None
        self.last_cfg: Any = None

    def generate(self, prompt: str, *, cfg: Any = None) -> _FakeGenResult:
        self.last_prompt = prompt
        self.last_cfg = cfg
        return _FakeGenResult(
            prompt=prompt,
            text=self.reply,
            prompt_tokens=18,
            generated_tokens=6,
            total_tokens=24,
            stopped_by="eos",
            latency_ms=12.4,
            tokens_per_second=480.0,
            device="cuda",
        )


def test_format_chat_prompt_formats_roles_deterministically() -> None:
    prompt = format_chat_prompt(
        [
            ChatMessage(role="system", content="You are a router."),
            ChatMessage(role="user", content="Fix the bug in parser.py"),
        ]
    )
    assert prompt == "SYSTEM: You are a router.\nUSER: Fix the bug in parser.py\nASSISTANT:"


def test_custom_provider_with_injected_generator_serves_orchestrator() -> None:
    fake_gen = _FakeTextGenerator("ROUTE: coding")
    provider = CustomTransformerProvider(
        model_name="custom-conductor-v1",
        generator=fake_gen,
        context_length=256,
        default_temperature=0.0,
    )

    assert provider.is_available() is True
    info = provider.get_model_info()
    assert info.provider == "custom_transformer"
    assert info.is_local is True
    assert "experimental" in info.capabilities

    router = ModelRouter(
        providers={"custom_conductor": provider},
        default_model="custom_conductor",
        routing={TaskType.CODING: "custom_conductor"},
    )
    task_manager = TaskManager()
    orchestrator = Orchestrator(task_manager=task_manager, model_router=router)

    task = orchestrator.submit_task(
        "Fix the bug in ast_parser.py",
        model_alias="custom_conductor",
        max_tokens=32,
        temperature=0.0,
    )

    assert task.status == TaskStatus.COMPLETED
    assert task.result == "ROUTE: coding"
    assert len(task.runs) == 1
    run = task.runs[0]
    assert run.model_provider == "custom_transformer"
    assert run.model_name == "custom-conductor-v1"
    assert run.input_tokens == 18
    assert run.output_tokens == 6
    assert run.duration_ms == 12
    assert fake_gen.last_prompt is not None
    assert "USER: Fix the bug in ast_parser.py" in fake_gen.last_prompt


def test_custom_provider_reports_unavailable_when_artifacts_missing(tmp_path: Path) -> None:
    provider = CustomTransformerProvider(
        model_name="missing-model",
        checkpoint_path=tmp_path / "missing.pt",
        tokenizer_path=tmp_path / "missing.json",
    )
    assert provider.is_available() is False
    with pytest.raises(ModelProviderError):
        provider.generate([ChatMessage(role="user", content="hello")])


def test_router_loads_custom_transformer_profile_from_config(tmp_path: Path) -> None:
    # Default config/models.yaml must remain valid and keep custom_conductor disabled by default.
    default_cfg = load_models_config(project_root=Path.cwd())
    assert "custom_conductor" in default_cfg.models
    assert default_cfg.models["custom_conductor"].enabled is False
    assert default_cfg.default_model == "local_coding"

    # Explicit enabled custom_transformer profile builds a CustomTransformerProvider.
    custom_cfg = ModelsConfig(
        default_model="custom_conductor",
        models={
            "custom_conductor": ModelProfileConfig(
                provider_type="custom_transformer",
                enabled=True,
                model_name="custom-conductor-test",
                checkpoint_path=str(tmp_path / "best.pt"),
                tokenizer_path=str(tmp_path / "tokenizer.json"),
                context_length=128,
            )
        },
    )
    router = ModelRouter.from_config(custom_cfg)
    alias, provider = router.resolve(TaskType.GENERAL)
    assert alias == "custom_conductor"
    assert isinstance(provider, CustomTransformerProvider)
    assert provider.get_model_info().provider == "custom_transformer"
