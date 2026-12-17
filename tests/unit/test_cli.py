"""Unit tests for the Personal Engineering AI CLI commands."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from typer.testing import CliRunner

from personal_ai import __version__
from personal_ai.core.exceptions import ModelConnectionError
from personal_ai.core.orchestrator import Orchestrator
from personal_ai.interface import cli as cli_module
from personal_ai.interface.cli import app
from personal_ai.models.provider import ChatMessage, ModelInfo, ModelProvider, ModelResponse
from personal_ai.models.router import ModelRouter

runner = CliRunner()
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _CliStubProvider(ModelProvider):
    """Minimal provider double for CLI command unit tests."""

    def __init__(self, *, reply: str = "CLI reply", fail: bool = False) -> None:
        self._reply = reply
        self._fail = fail

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> ModelResponse:
        if self._fail:
            raise ModelConnectionError("Backend offline")
        return ModelResponse(
            content=self._reply,
            provider="stub",
            model_name="stub-model",
            model_version="1.0",
            input_tokens=10,
            output_tokens=5,
            duration_ms=12,
            finish_reason="stop",
        )

    def get_model_info(self) -> ModelInfo:
        return ModelInfo(
            provider="stub",
            model_name="stub-model",
            model_version="1.0",
            context_length=2048,
            is_local=True,
        )

    def is_available(self) -> bool:
        return not self._fail


def test_cli_version_command() -> None:
    """Verify `personal-ai version` prints the package version."""
    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert f"personal-engineering-ai {__version__}" in result.stdout


def test_cli_check_config_with_valid_file(tmp_path: Path) -> None:
    """Verify `personal-ai check-config` validates a valid YAML file."""
    cfg_file = tmp_path / "app.yaml"
    cfg_file.write_text(
        "app:\n"
        "  name: personal-engineering-ai\n"
        "  environment: testing\n"
        "logging:\n"
        "  level: WARNING\n"
        "  format: json\n",
        encoding="utf-8",
    )

    result = runner.invoke(app, ["check-config", "--config", str(cfg_file)])

    assert result.exit_code == 0
    assert "Configuration is valid" in result.stdout


def test_cli_check_config_with_missing_file(tmp_path: Path) -> None:
    """Verify `personal-ai check-config` fails with exit code 1 on missing file."""
    missing = tmp_path / "missing.yaml"

    result = runner.invoke(app, ["check-config", "--config", str(missing)])

    assert result.exit_code == 1
    assert "Configuration error:" in result.output


def test_cli_info_plain_output(tmp_path: Path) -> None:
    """Verify `personal-ai info` prints readable runtime and config summary."""
    cfg_file = tmp_path / "app.yaml"
    cfg_file.write_text("app:\n  environment: testing\n", encoding="utf-8")

    result = runner.invoke(app, ["info", "--config", str(cfg_file)])

    assert result.exit_code == 0
    assert "personal-engineering-ai" in result.stdout
    assert "testing" in result.stdout


def test_cli_info_json_output(tmp_path: Path) -> None:
    """Verify `personal-ai info --json` emits valid machine-readable JSON."""
    cfg_file = tmp_path / "app.yaml"
    cfg_file.write_text(
        "app:\n  environment: testing\nlogging:\n  level: WARNING\n",
        encoding="utf-8",
    )

    result = runner.invoke(app, ["info", "--config", str(cfg_file), "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["settings"]["app"]["name"] == "personal-engineering-ai"
    assert payload["settings"]["app"]["environment"] == "testing"
    assert "python_version" in payload["runtime"]


def test_cli_models_command_lists_configured_models() -> None:
    """Verify `personal-ai models --json` outputs enabled models and routing table."""
    models_cfg = PROJECT_ROOT / "config" / "models.yaml"
    result = runner.invoke(app, ["models", "--models-config", str(models_cfg), "--json"])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["default_model"] == "local_coding"
    assert "local_coding" in payload["models"]
    assert "local_reasoning" in payload["models"]
    assert payload["routing"]["mathematical_reasoning"] == "local_reasoning"


def test_cli_run_command_success_and_json(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `personal-ai run` executes a task via Orchestrator and prints output."""
    router = ModelRouter(
        providers={"local_coding": _CliStubProvider()},
        default_model="local_coding",
    )
    stub_orchestrator = Orchestrator(model_router=router)

    def _fake_builder(
        _models_config_path: Path | None,
        *,
        check_availability: bool = False,
    ) -> Orchestrator:
        return stub_orchestrator

    monkeypatch.setattr(cli_module, "_build_orchestrator", _fake_builder)

    plain_result = runner.invoke(app, ["run", "Write a Python function"])
    assert plain_result.exit_code == 0
    assert "CLI reply" in plain_result.stdout

    json_result = runner.invoke(app, ["run", "Write a Python function", "--json"])
    assert json_result.exit_code == 0
    payload = json.loads(json_result.stdout)
    assert payload["status"] == "COMPLETED"
    assert payload["result"] == "CLI reply"
    assert len(payload["runs"]) == 1


def test_cli_run_command_exits_nonzero_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `personal-ai run` exits with code 1 when the model provider fails."""
    router = ModelRouter(
        providers={"local_coding": _CliStubProvider(fail=True)},
        default_model="local_coding",
    )
    stub_orchestrator = Orchestrator(model_router=router)

    def _fake_builder(
        _models_config_path: Path | None,
        *,
        check_availability: bool = False,
    ) -> Orchestrator:
        return stub_orchestrator

    monkeypatch.setattr(cli_module, "_build_orchestrator", _fake_builder)

    result = runner.invoke(app, ["run", "Explain transformers"])
    assert result.exit_code == 1
    assert "Backend offline" in result.output
