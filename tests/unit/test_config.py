"""Unit tests for application configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from personal_ai.config import load_settings
from personal_ai.core.exceptions import ConfigurationError

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_load_settings_from_default_project_yaml() -> None:
    """Verify default project `config/app.yaml` loads and resolves paths."""
    settings = load_settings(env_file=None, project_root=PROJECT_ROOT)

    assert settings.config_file == (PROJECT_ROOT / "config" / "app.yaml").resolve()
    assert settings.app.name == "personal-engineering-ai"
    assert settings.app.version == "0.1.0"
    assert settings.app.environment == "development"
    assert settings.logging.level == "INFO"
    assert settings.logging.format == "json"
    assert settings.logging.file_enabled is False
    assert settings.paths.workspace_dir == (PROJECT_ROOT / "workspace").resolve()
    assert settings.paths.data_dir == (PROJECT_ROOT / "data").resolve()
    assert settings.paths.logs_dir == (PROJECT_ROOT / "logs").resolve()


def test_load_settings_falls_back_to_defaults_when_no_yaml_present(tmp_path: Path) -> None:
    """Verify built-in defaults are used when no default YAML exists."""
    settings = load_settings(env_file=None, project_root=tmp_path)

    assert settings.config_file is None
    assert settings.app.name == "personal-engineering-ai"
    assert settings.logging.level == "INFO"
    assert settings.paths.workspace_dir == (tmp_path / "workspace").resolve()


def test_env_overrides_yaml_preserving_sibling_fields(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify nested env overrides apply without discarding sibling YAML fields."""
    cfg_file = tmp_path / "custom.yaml"
    cfg_file.write_text(
        "app:\n  environment: production\nlogging:\n  level: WARNING\n  format: console\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PERSONAL_AI_LOGGING__LEVEL", "debug")

    settings = load_settings(config_path=cfg_file, env_file=None, project_root=tmp_path)

    assert settings.app.environment == "production"
    assert settings.logging.level == "DEBUG"
    assert settings.logging.format == "console"


def test_configuration_precedence_env_over_dotenv_over_yaml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify strict precedence: env > .env > YAML > defaults."""
    cfg_file = tmp_path / "app.yaml"
    cfg_file.write_text(
        "app:\n  environment: development\nlogging:\n  level: WARNING\n  format: json\n",
        encoding="utf-8",
    )
    dotenv_file = tmp_path / ".env"
    dotenv_file.write_text(
        "PERSONAL_AI_APP__ENVIRONMENT=testing\n"
        "PERSONAL_AI_LOGGING__LEVEL=ERROR\n"
        "PERSONAL_AI_LOGGING__FORMAT=console\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PERSONAL_AI_LOGGING__LEVEL", "INFO")

    settings = load_settings(
        config_path=cfg_file,
        env_file=dotenv_file,
        project_root=tmp_path,
    )

    assert settings.app.environment == "testing"
    assert settings.logging.format == "console"
    assert settings.logging.level == "INFO"


def test_missing_explicit_config_raises_configuration_error(tmp_path: Path) -> None:
    """Verify explicit missing config path fails loudly."""
    missing = tmp_path / "does_not_exist.yaml"
    with pytest.raises(ConfigurationError, match="Configuration file not found"):
        load_settings(config_path=missing, env_file=None, project_root=tmp_path)


def test_invalid_yaml_syntax_raises_configuration_error(tmp_path: Path) -> None:
    """Verify malformed YAML triggers ConfigurationError."""
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("logging:\n  level: [unterminated\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="Invalid YAML syntax"):
        load_settings(config_path=bad_yaml, env_file=None, project_root=tmp_path)


def test_non_mapping_yaml_raises_configuration_error(tmp_path: Path) -> None:
    """Verify non-dictionary top-level YAML content is rejected."""
    list_yaml = tmp_path / "list.yaml"
    list_yaml.write_text("- item1\n- item2\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="top-level YAML mapping"):
        load_settings(config_path=list_yaml, env_file=None, project_root=tmp_path)


def test_unknown_config_key_raises_configuration_error(tmp_path: Path) -> None:
    """Verify unknown configuration keys are rejected rather than silently ignored."""
    typo_yaml = tmp_path / "typo.yaml"
    typo_yaml.write_text("loging:\n  level: INFO\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="Configuration validation failed"):
        load_settings(config_path=typo_yaml, env_file=None, project_root=tmp_path)


def test_invalid_log_level_raises_configuration_error(tmp_path: Path) -> None:
    """Verify invalid enum values fail Pydantic validation."""
    invalid_yaml = tmp_path / "invalid.yaml"
    invalid_yaml.write_text("logging:\n  level: VERBOSE\n", encoding="utf-8")

    with pytest.raises(ConfigurationError, match="Configuration validation failed"):
        load_settings(config_path=invalid_yaml, env_file=None, project_root=tmp_path)


def test_env_config_file_variable_loads_custom_yaml(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify PERSONAL_AI_CONFIG_FILE directs config loading to a custom file."""
    custom_cfg = tmp_path / "alt.yaml"
    custom_cfg.write_text("app:\n  environment: testing\n", encoding="utf-8")
    monkeypatch.setenv("PERSONAL_AI_CONFIG_FILE", str(custom_cfg))

    settings = load_settings(env_file=None, project_root=tmp_path)

    assert settings.config_file == custom_cfg.resolve()
    assert settings.app.environment == "testing"
