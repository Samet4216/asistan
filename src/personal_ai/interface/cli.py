"""Command-line interface entry point for Personal Engineering AI."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Annotated

import typer

from personal_ai.config import AppSettings, load_settings
from personal_ai.core.exceptions import ConfigurationError, ModelRoutingError
from personal_ai.core.orchestrator import Orchestrator
from personal_ai.core.task_manager import TaskStatus, TaskType
from personal_ai.logging import configure_logging, get_logger
from personal_ai.models.router import ModelRouter, load_models_config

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


def _load_router_or_exit(models_config_path: Path | None) -> ModelRouter:
    """Load model configuration and construct a ModelRouter, or exit with code 1."""
    try:
        models_config = load_models_config(config_path=models_config_path)
        return ModelRouter.from_config(models_config)
    except (ConfigurationError, ModelRoutingError) as exc:
        typer.echo(f"Model configuration error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


def _build_orchestrator(
    models_config_path: Path | None,
    *,
    check_availability: bool = False,
) -> Orchestrator:
    """Build an Orchestrator instance from configuration."""
    router = _load_router_or_exit(models_config_path)
    return Orchestrator(model_router=router, check_availability=check_availability)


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


@app.command("models")
def models_command(
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Optional path to app.yaml."),
    ] = None,
    models_config: Annotated[
        Path | None,
        typer.Option("--models-config", "-m", help="Optional path to models.yaml."),
    ] = None,
    check: Annotated[
        bool,
        typer.Option("--check", help="Probe live availability of each enabled provider."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Output model registry as JSON."),
    ] = False,
) -> None:
    """List enabled models, task routing rules, and optional live availability."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)
    router = _load_router_or_exit(models_config or settings.models_config_file)

    models_info = router.list_models()
    routing_table = router.get_routing_table()
    availability = router.check_availability() if check else None

    if as_json:
        payload = {
            "default_model": router.default_model,
            "routing": routing_table,
            "models": {alias: info.model_dump(mode="json") for alias, info in models_info.items()},
            "availability": availability,
        }
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    typer.echo(f"Default model: {router.default_model}")
    typer.echo("Enabled models:")
    for alias, info in models_info.items():
        locality = "local" if info.is_local else "external"
        status_suffix = ""
        if availability is not None:
            status_suffix = f" | available={'yes' if availability[alias] else 'no'}"
        typer.echo(
            f"  - {alias}: {info.provider}/{info.model_name} "
            f"({locality}, ctx={info.context_length}){status_suffix}"
        )

    if routing_table:
        typer.echo("Task routing:")
        for task_type_name, alias in routing_table.items():
            typer.echo(f"  - {task_type_name} -> {alias}")


@app.command("run")
def run_command(
    prompt: Annotated[
        str,
        typer.Argument(..., help="Task prompt to submit to the Personal Engineering AI core."),
    ],
    task_type: Annotated[
        TaskType | None,
        typer.Option(
            "--task-type",
            "-t",
            help="Explicit task type override instead of automatic classification.",
        ),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Explicit model alias from models.yaml."),
    ] = None,
    temperature: Annotated[
        float | None,
        typer.Option("--temperature", help="Sampling temperature override."),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option("--max-tokens", help="Maximum generated tokens."),
    ] = None,
    timeout: Annotated[
        float | None,
        typer.Option("--timeout", help="Request timeout in seconds."),
    ] = None,
    check_availability: Annotated[
        bool,
        typer.Option(
            "--check-availability",
            help="Probe provider availability and use configured fallback order if needed.",
        ),
    ] = False,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Optional path to app.yaml."),
    ] = None,
    models_config: Annotated[
        Path | None,
        typer.Option("--models-config", help="Optional path to models.yaml."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit the complete TaskRecord as JSON."),
    ] = False,
) -> None:
    """Submit a task through the Orchestrator and print the model response."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)
    orchestrator = _build_orchestrator(
        models_config or settings.models_config_file,
        check_availability=check_availability,
    )

    record = orchestrator.submit_task(
        prompt,
        task_type=task_type,
        model_alias=model,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout_seconds=timeout,
    )

    if as_json:
        typer.echo(json.dumps(record.model_dump(mode="json"), indent=2, ensure_ascii=False))
        if record.status != TaskStatus.COMPLETED:
            raise typer.Exit(code=1)
        return

    if record.status != TaskStatus.COMPLETED:
        typer.echo(f"Task {record.task_id} failed: {record.error}", err=True)
        raise typer.Exit(code=1)

    last_run = record.runs[-1] if record.runs else None
    if last_run is not None:
        token_info = ""
        if last_run.input_tokens is not None or last_run.output_tokens is not None:
            token_info = f" | tokens={last_run.input_tokens}/{last_run.output_tokens}"
        typer.echo(
            f"[{record.task_id}] {record.task_type.value} | "
            f"{last_run.model_provider}/{last_run.model_name} | "
            f"{last_run.duration_ms}ms{token_info}",
            err=True,
        )
    typer.echo(record.result or "")


def main() -> None:
    """Console script entry point."""
    app()
