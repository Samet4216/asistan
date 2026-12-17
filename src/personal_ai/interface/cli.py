"""Minimal command-line interface entry point for Milestone M0."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Annotated

import typer

from personal_ai.config import AppSettings, load_settings
from personal_ai.core.exceptions import ConfigurationError
from personal_ai.logging import configure_logging, get_logger

app = typer.Typer(
    name="personal-ai",
    help="Personal Engineering AI — local autonomous engineering assistant CLI.",
    no_args_is_help=True,
)


def _load_or_exit(config_path: Path | None) -> AppSettings:
    """Load application settings or terminate with exit code 1 on error."""
    try:
        return load_settings(config_path=config_path)
    except ConfigurationError as exc:
        typer.echo(f"Configuration error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


@app.command("version")
def version_command() -> None:
    """Display the installed Personal Engineering AI version."""
    from personal_ai import __version__

    typer.echo(f"personal-engineering-ai {__version__}")


@app.command("check-config")
def check_config_command(
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            "-c",
            help="Optional path to a YAML configuration file.",
        ),
    ] = None,
) -> None:
    """Validate application configuration and exit with status 0 if valid."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)
    logger = get_logger("interface.cli")
    logger.info(
        "Configuration validated successfully",
        extra={
            "context": {
                "config_file": str(settings.config_file) if settings.config_file else "defaults",
                "environment": settings.app.environment,
            }
        },
    )
    source_label = str(settings.config_file) if settings.config_file else "built-in defaults"
    typer.echo(f"Configuration is valid (source: {source_label}).")


@app.command("info")
def info_command(
    config: Annotated[
        Path | None,
        typer.Option(
            "--config",
            "-c",
            help="Optional path to a YAML configuration file.",
        ),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option(
            "--json",
            help="Output application status as JSON.",
        ),
    ] = False,
) -> None:
    """Display application status, active configuration, and runtime metadata."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)
    logger = get_logger("interface.cli")
    logger.info(
        "Displaying application info",
        extra={
            "context": {
                "environment": settings.app.environment,
                "as_json": as_json,
            }
        },
    )

    payload = {
        "runtime": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
        },
        "settings": settings.to_safe_dict(),
    }

    if as_json:
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    config_source = str(settings.config_file) if settings.config_file else "built-in defaults"
    typer.echo(f"Application : {settings.app.name} v{settings.app.version}")
    typer.echo(f"Environment : {settings.app.environment}")
    typer.echo(f"Python      : {platform.python_version()}")
    typer.echo(f"Config      : {config_source}")
    typer.echo(f"Logging     : level={settings.logging.level} format={settings.logging.format}")
    typer.echo(f"Workspace   : {settings.paths.workspace_dir}")
    typer.echo(f"Data Dir    : {settings.paths.data_dir}")
    typer.echo(f"Logs Dir    : {settings.paths.logs_dir}")


def main() -> None:
    """Console script entry point."""
    app()
