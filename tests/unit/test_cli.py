"""Unit tests for the minimal Milestone M0 CLI entry point."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from personal_ai import __version__
from personal_ai.interface.cli import app

runner = CliRunner()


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
