"""Application configuration loading and validation."""

from __future__ import annotations

import os
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from pydantic.fields import FieldInfo
from pydantic_settings import (
    BaseSettings,
    DotEnvSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from personal_ai.core.exceptions import ConfigurationError

EnvironmentName = Literal["development", "testing", "production"]
LogLevelName = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
LogFormatName = Literal["json", "console"]

DEFAULT_CONFIG_RELATIVE_PATH = Path("config") / "app.yaml"

_YAML_CONFIG_DATA: ContextVar[dict[str, Any] | None] = ContextVar(
    "_YAML_CONFIG_DATA",
    default=None,
)
_ENV_FILE_PATH: ContextVar[Path | None] = ContextVar("_ENV_FILE_PATH", default=None)


class AppMetadataConfig(BaseModel):
    """General application metadata and runtime mode."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(default="personal-engineering-ai", min_length=1)
    version: str = Field(default="0.1.0", min_length=1)
    environment: EnvironmentName = "development"

    @field_validator("environment", mode="before")
    @classmethod
    def _normalize_environment(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value


class PathsConfig(BaseModel):
    """Filesystem locations used by the application."""

    model_config = ConfigDict(extra="forbid")

    workspace_dir: Path = Path("workspace")
    data_dir: Path = Path("data")
    logs_dir: Path = Path("logs")

    def resolve_against(self, root: Path) -> PathsConfig:
        """Return a copy whose relative paths are resolved against ``root``."""
        resolved_root = root.resolve()

        def _resolve(path: Path) -> Path:
            return path.resolve() if path.is_absolute() else (resolved_root / path).resolve()

        return PathsConfig(
            workspace_dir=_resolve(self.workspace_dir),
            data_dir=_resolve(self.data_dir),
            logs_dir=_resolve(self.logs_dir),
        )


class LoggingConfig(BaseModel):
    """Structured logging configuration."""

    model_config = ConfigDict(extra="forbid")

    level: LogLevelName = "INFO"
    format: LogFormatName = "json"
    file_enabled: bool = False
    file_name: str = Field(default="personal_ai.log", min_length=1)

    @field_validator("level", mode="before")
    @classmethod
    def _normalize_level(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @field_validator("format", mode="before")
    @classmethod
    def _normalize_format(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value


class _YamlSettingsSource(PydanticBaseSettingsSource):
    """Pydantic settings source reading pre-parsed YAML data from context."""

    def get_field_value(
        self,
        field: FieldInfo,
        field_name: str,
    ) -> tuple[Any, str, bool]:
        data = _YAML_CONFIG_DATA.get() or {}
        return data.get(field_name), field_name, False

    def __call__(self) -> dict[str, Any]:
        return dict(_YAML_CONFIG_DATA.get() or {})


class AppSettings(BaseSettings):
    """Root application settings with YAML base values and environment overrides."""

    model_config = SettingsConfigDict(
        env_prefix="PERSONAL_AI_",
        env_nested_delimiter="__",
        case_sensitive=False,
        extra="forbid",
    )

    config_file: Path | None = None
    models_config_file: Path | None = None
    app: AppMetadataConfig = Field(default_factory=AppMetadataConfig)
    paths: PathsConfig = Field(default_factory=PathsConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        env_file = _ENV_FILE_PATH.get()
        sources: list[PydanticBaseSettingsSource] = [init_settings, env_settings]
        if env_file is not None:
            sources.append(DotEnvSettingsSource(settings_cls, env_file=env_file))
        sources.extend([_YamlSettingsSource(settings_cls), file_secret_settings])
        return tuple(sources)

    def to_safe_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable snapshot of configuration values."""
        return self.model_dump(mode="json")


def _load_yaml_file(path: Path) -> dict[str, Any]:
    """Read and validate a YAML mapping file."""
    try:
        raw_content = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigurationError(f"Unable to read configuration file '{path}': {exc}") from exc

    try:
        parsed = yaml.safe_load(raw_content)
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Invalid YAML syntax in '{path}': {exc}") from exc

    if parsed is None:
        return {}
    if not isinstance(parsed, dict):
        raise ConfigurationError(
            f"Configuration file '{path}' must contain a top-level YAML mapping."
        )
    return parsed


def _resolve_config_path(
    config_path: Path | str | None,
    root: Path,
) -> tuple[Path | None, bool]:
    """Resolve configuration file path and whether its existence is mandatory."""
    if config_path is not None:
        candidate = Path(config_path)
        resolved = candidate if candidate.is_absolute() else (root / candidate)
        return resolved.resolve(), True

    env_config_file = os.environ.get("PERSONAL_AI_CONFIG_FILE")
    if env_config_file:
        candidate = Path(env_config_file)
        resolved = candidate if candidate.is_absolute() else (root / candidate)
        return resolved.resolve(), True

    default_path = (root / DEFAULT_CONFIG_RELATIVE_PATH).resolve()
    if default_path.exists():
        return default_path, False

    return None, False


def load_settings(
    config_path: Path | str | None = None,
    *,
    env_file: Path | str | None = ".env",
    project_root: Path | None = None,
) -> AppSettings:
    """Load and validate application settings.

    Precedence (highest to lowest):
    1. Environment variables (``PERSONAL_AI_*`` with ``__`` nested delimiter)
    2. Optional ``.env`` file
    3. YAML configuration file (``config/app.yaml`` or explicit ``config_path``)
    4. Built-in defaults
    """
    root = (project_root or Path.cwd()).resolve()
    resolved_config_path, is_required = _resolve_config_path(config_path, root)

    yaml_data: dict[str, Any] = {}
    loaded_config_file: Path | None = None

    if resolved_config_path is not None:
        if not resolved_config_path.exists():
            if is_required:
                raise ConfigurationError(f"Configuration file not found: '{resolved_config_path}'")
        else:
            yaml_data = _load_yaml_file(resolved_config_path)
            loaded_config_file = resolved_config_path

    resolved_env_file: Path | None = None
    if env_file is not None:
        env_candidate = Path(env_file)
        resolved_env_candidate = (
            env_candidate if env_candidate.is_absolute() else (root / env_candidate)
        )
        if resolved_env_candidate.is_file():
            resolved_env_file = resolved_env_candidate.resolve()

    yaml_token = _YAML_CONFIG_DATA.set(yaml_data)
    env_token = _ENV_FILE_PATH.set(resolved_env_file)
    try:
        settings = AppSettings()
    except ValidationError as exc:
        raise ConfigurationError(f"Configuration validation failed:\n{exc}") from exc
    finally:
        _YAML_CONFIG_DATA.reset(yaml_token)
        _ENV_FILE_PATH.reset(env_token)

    resolved_paths = settings.paths.resolve_against(root)
    return settings.model_copy(
        update={
            "config_file": loaded_config_file,
            "paths": resolved_paths,
        }
    )
