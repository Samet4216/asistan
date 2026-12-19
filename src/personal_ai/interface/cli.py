"""Command-line interface entry point for Personal Engineering AI."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from typing import Annotated

import typer

from personal_ai.agents.coding_agent import CodingAgent
from personal_ai.agents.debugging_agent import DebuggingAgent
from personal_ai.config import AppSettings, load_settings
from personal_ai.core.exceptions import (
    ConfigurationError,
    ExecutionError,
    MemoryStoreError,
    ModelRoutingError,
    RepositoryError,
)
from personal_ai.core.orchestrator import Orchestrator
from personal_ai.core.task_manager import TaskStatus, TaskType
from personal_ai.interface.chat import ChatSession
from personal_ai.interface.web_server import WebAppContext, WebServerError, create_web_server
from personal_ai.knowledge import KnowledgeBase, KnowledgeError
from personal_ai.learning import ExperienceCollector
from personal_ai.logging import configure_logging, get_logger
from personal_ai.memory import MemoryCategory, SQLiteMemoryStore, VerificationStatus
from personal_ai.models.router import ModelRouter, load_models_config
from personal_ai.repository.analyzer import RepositoryAnalyzer
from personal_ai.repository.importer import RepositoryImporter
from personal_ai.testing.test_runner import TestRunner
from personal_ai.tracking import ProjectTracker, ProjectTrackerError
from personal_ai.watching import WatchScanSummary, WorkspaceWatcher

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


def _build_coding_agent(
    models_config_path: Path | None,
    *,
    check_availability: bool = False,
) -> CodingAgent:
    """Build a CodingAgent instance from model configuration."""
    router = _load_router_or_exit(models_config_path)
    return CodingAgent(model_router=router, check_availability=check_availability)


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


@app.command("analyze")
def analyze_command(
    path: Annotated[
        Path,
        typer.Argument(..., help="Path to a local repository directory to analyze."),
    ],
    symbol: Annotated[
        str | None,
        typer.Option("--symbol", "-s", help="Filter and show matching symbol definitions."),
    ] = None,
    impact: Annotated[
        str | None,
        typer.Option(
            "--impact",
            help="Show transitive internal modules impacted by changes to this dotted module.",
        ),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Optional path to app.yaml."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit complete RepositoryAnalysisReport as JSON."),
    ] = False,
) -> None:
    """Analyze a local repository's structure, Python AST symbols, and dependency graph."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)

    analyzer = RepositoryAnalyzer()
    try:
        report, symbol_index, dep_graph = analyzer.analyze_with_index(path)
    except RepositoryError as exc:
        typer.echo(f"Repository analysis error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    matched_symbols = symbol_index.find_by_name(symbol, exact=False) if symbol else None
    impacted_modules = dep_graph.impact_area(impact) if impact else None

    if as_json:
        payload: dict[str, object] = {"report": report.model_dump(mode="json")}
        if matched_symbols is not None:
            payload["matched_symbols"] = [s.model_dump(mode="json") for s in matched_symbols]
        if impacted_modules is not None:
            payload["impact_area"] = {"module": impact, "impacted_modules": impacted_modules}
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    typer.echo(f"Repository   : {report.repo_name} ({report.root_path})")
    if report.git_info.is_git_repo:
        dirty_label = "dirty" if report.git_info.is_dirty else "clean"
        commit_short = report.git_info.head_commit[:7] if report.git_info.head_commit else "unborn"
        typer.echo(
            f"Git          : branch={report.git_info.current_branch} "
            f"commit={commit_short} ({dirty_label})"
        )
    typer.echo(
        f"Files        : {report.total_files} total | "
        f"{len(report.python_modules)} Python modules | {len(report.test_files)} test files"
    )
    langs = ", ".join(f"{lang}={count}" for lang, count in report.language_counts.items())
    typer.echo(f"Languages    : {langs}")
    sym_summary = ", ".join(f"{k}={v}" for k, v in report.symbol_counts.items())
    typer.echo(f"Symbols      : {sym_summary}")
    if report.entry_points:
        typer.echo(f"Entry Points : {', '.join(report.entry_points)}")
    if report.external_imports:
        typer.echo(f"External Pkgs: {', '.join(report.external_imports)}")
    typer.echo(f"Import Cycles: {len(report.dependency_cycles)}")
    if report.parse_errors:
        typer.echo(f"Parse Errors : {len(report.parse_errors)}")

    if matched_symbols is not None:
        typer.echo(f"\nSymbol matches for '{symbol}' ({len(matched_symbols)}):")
        for sym in matched_symbols:
            typer.echo(
                f"  - [{sym.symbol_type}] {sym.qualified_name} "
                f"({sym.file_path}:{sym.start_line}-{sym.end_line})"
            )

    if impacted_modules is not None:
        typer.echo(f"\nImpact area for '{impact}' ({len(impacted_modules)} modules):")
        for mod in impacted_modules:
            typer.echo(f"  - {mod}")


@app.command("import-repo")
def import_repo_command(
    source: Annotated[
        str,
        typer.Argument(..., help="Local directory path or remote Git HTTPS URL."),
    ],
    name: Annotated[
        str | None,
        typer.Option("--name", "-n", help="Optional target repository name."),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Optional path to app.yaml."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit ImportedRepository metadata as JSON."),
    ] = False,
) -> None:
    """Register a local repository or clone a remote Git repository into workspace."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)
    importer = RepositoryImporter(workspace_dir=settings.paths.workspace_dir)

    try:
        is_remote = source.startswith(("https://", "http://", "file://"))
        imported = (
            importer.import_remote(source, name=name)
            if is_remote
            else importer.import_local(source, name=name)
        )
    except RepositoryError as exc:
        typer.echo(f"Repository import error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(imported.model_dump(mode="json"), indent=2, ensure_ascii=False))
        return

    typer.echo(f"Imported ({imported.source_type}): {imported.name} -> {imported.root_path}")


@app.command("code")
def code_command(
    repo_path: Annotated[
        Path,
        typer.Argument(..., help="Path to a local repository directory to modify."),
    ],
    instruction: Annotated[
        str,
        typer.Argument(..., help="Coding instruction describing the desired change."),
    ],
    files: Annotated[
        list[str] | None,
        typer.Option("--file", "-f", help="Optional explicit relative file path(s) to target."),
    ] = None,
    branch: Annotated[
        str | None,
        typer.Option("--branch", "-b", help="Optional isolated Git branch name to create."),
    ] = None,
    no_branch: Annotated[
        bool,
        typer.Option("--no-branch", help="Edit in place without creating a new Git branch."),
    ] = False,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Inspect context and produce a plan without editing files."),
    ] = False,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Explicit model alias from models.yaml."),
    ] = None,
    max_tokens: Annotated[
        int | None,
        typer.Option("--max-tokens", help="Maximum generated tokens."),
    ] = None,
    check_availability: Annotated[
        bool,
        typer.Option("--check-availability", help="Probe provider availability before running."),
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
        typer.Option("--json", help="Emit complete CodingTaskResult as JSON."),
    ] = False,
) -> None:
    """Plan and apply a syntax-verified code change on an isolated Git branch."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)
    agent = _build_coding_agent(
        models_config or settings.models_config_file,
        check_availability=check_availability,
    )

    result = agent.execute(
        repo_path=repo_path,
        request=instruction,
        target_files=files or (),
        model_alias=model,
        branch_name=branch,
        create_branch=not no_branch,
        dry_run=dry_run,
        max_tokens=max_tokens,
    )

    if as_json:
        typer.echo(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False))
        if result.status != TaskStatus.COMPLETED:
            raise typer.Exit(code=1)
        return

    if result.status != TaskStatus.COMPLETED:
        typer.echo(f"Coding task {result.task_id} failed: {result.error}", err=True)
        raise typer.Exit(code=1)

    typer.echo(f"Task         : {result.task_id} ({result.status.value}, {result.duration_ms}ms)")
    if result.branch_name:
        typer.echo(f"Branch       : {result.branch_name}")
    if result.plan:
        typer.echo(f"Target Files : {', '.join(result.plan.target_files) or '(none)'}")
    if result.changed_files:
        typer.echo(f"Changed Files: {', '.join(result.changed_files)}")
    if result.explanation:
        typer.echo(f"Summary      : {result.explanation}")
    if result.diff:
        typer.echo("\nDiff:")
        typer.echo(result.diff)


@app.command("test")
def test_command(
    repo_path: Annotated[
        Path,
        typer.Argument(help="Target repository directory to run pytest inside."),
    ],
    targets: Annotated[
        list[str] | None,
        typer.Option(
            "--target",
            "-t",
            help="Optional relative test file or directory path(s) to execute.",
        ),
    ] = None,
    timeout: Annotated[
        float,
        typer.Option("--timeout", help="Maximum execution time in seconds."),
    ] = 120.0,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Optional path to a YAML configuration file."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit complete TestRunReport as JSON."),
    ] = False,
) -> None:
    """Run pytest inside a confined subprocess sandbox and report structured results."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)

    try:
        runner = TestRunner(workspace_root=repo_path, timeout_seconds=timeout)
        report = runner.run_pytest(test_paths=targets or None)
    except ExecutionError as exc:
        typer.echo(f"Execution error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False))
        if not report.succeeded:
            raise typer.Exit(code=1)
        return

    status_label = "PASSED" if report.succeeded else ("TIMEOUT" if report.timed_out else "FAILED")
    typer.echo(
        f"Tests {status_label}: passed={report.passed} failed={report.failed} "
        f"errors={report.errors} skipped={report.skipped} ({report.duration_ms}ms)"
    )
    for failure in report.failures:
        detail = f" - {failure.summary}" if failure.summary else ""
        typer.echo(f"  FAILED {failure.test_id}{detail}")

    if not report.succeeded:
        raise typer.Exit(code=1)


@app.command("debug")
def debug_command(
    repo_path: Annotated[
        Path,
        typer.Argument(help="Target repository directory containing failing tests."),
    ],
    targets: Annotated[
        list[str] | None,
        typer.Option("--target", "-t", help="Optional test file(s) to run."),
    ] = None,
    files: Annotated[
        list[str] | None,
        typer.Option("--file", "-f", help="Relevant source file(s) to include in context."),
    ] = None,
    max_iterations: Annotated[
        int,
        typer.Option("--max-iterations", min=1, max=5, help="Maximum repair iterations."),
    ] = 3,
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Explicit model alias override."),
    ] = None,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Optional path to a YAML configuration file."),
    ] = None,
    models_config: Annotated[
        Path | None,
        typer.Option("--models-config", help="Optional path to models.yaml."),
    ] = None,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit complete DebugSessionResult as JSON."),
    ] = False,
) -> None:
    """Run iterative hypothesis-driven test debugging with automatic rollback on failure."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)
    router = _load_router_or_exit(models_config or settings.models_config_file)
    agent = DebuggingAgent(model_router=router)

    result = agent.debug(
        repo_path=repo_path,
        test_paths=targets or None,
        target_files=files or (),
        max_iterations=max_iterations,
        model_alias=model,
    )

    if as_json:
        typer.echo(json.dumps(result.model_dump(mode="json"), indent=2, ensure_ascii=False))
        if result.status != TaskStatus.COMPLETED:
            raise typer.Exit(code=1)
        return

    typer.echo(
        f"Debug {result.task_id}: {result.status.value} "
        f"(iterations={result.iterations_run}/{result.max_iterations}, {result.duration_ms}ms)"
    )
    for attempt in result.attempts:
        tag = "PASS" if attempt.succeeded else "FAIL"
        typer.echo(f"  [{attempt.iteration}] {tag}: {attempt.hypothesis}")
    if result.error:
        typer.echo(f"Blocker: {result.error}", err=True)
        raise typer.Exit(code=1)


memory_app = typer.Typer(help="Manage persistent Identity, Project, Episodic, and Skill memories.")
app.add_typer(memory_app, name="memory")


@memory_app.command("add")
def memory_add_command(
    category: Annotated[MemoryCategory, typer.Argument(help="Memory category.")],
    title: Annotated[str, typer.Argument(help="Short memory title.")],
    content: Annotated[str, typer.Argument(help="Memory content (must not contain secrets).")],
    source: Annotated[str, typer.Option("--source", "-s", help="Provenance / source of record.")],
    project: Annotated[str | None, typer.Option("--project", "-p", help="Project ID link.")] = None,
    topic: Annotated[
        str | None,
        typer.Option("--topic", help="Topic key for contradiction detection."),
    ] = None,
    confidence: Annotated[float, typer.Option("--confidence", min=0.0, max=1.0)] = 0.8,
    status: Annotated[VerificationStatus, typer.Option("--status")] = VerificationStatus.OBSERVED,
    db_path: Annotated[Path | None, typer.Option("--db", help="Optional SQLite DB path.")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Add a verified or observed memory entry to the SQLite store."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)
    target_db = db_path or (settings.paths.data_dir / "memory.sqlite3")

    try:
        store = SQLiteMemoryStore(target_db)
        write_res = store.add(
            category=category,
            title=title,
            content=content,
            source=source,
            confidence=confidence,
            verification_status=status,
            project_id=project,
            topic_key=topic,
        )
    except MemoryStoreError as exc:
        typer.echo(f"Memory error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(write_res.model_dump(mode="json"), indent=2, ensure_ascii=False))
        return

    rec = write_res.record
    if not write_res.created:
        typer.echo(f"Duplicate ignored (existing id: {rec.memory_id}).")
        return
    conflict_note = f" [CONTRADICTS {write_res.contradicts_id}]" if write_res.contradicts_id else ""
    typer.echo(
        f"Saved {rec.memory_id} ({rec.category.value}, {rec.verification_status.value})"
        f"{conflict_note}: {rec.title}"
    )


@memory_app.command("search")
def memory_search_command(
    query: Annotated[str | None, typer.Argument(help="Optional keyword filter.")] = None,
    category: Annotated[MemoryCategory | None, typer.Option("--category")] = None,
    project: Annotated[str | None, typer.Option("--project", "-p")] = None,
    include_outdated: Annotated[bool, typer.Option("--include-outdated")] = False,
    limit: Annotated[int, typer.Option("--limit", min=1, max=100)] = 20,
    db_path: Annotated[Path | None, typer.Option("--db", help="Optional SQLite DB path.")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Search stored memories by keyword, category, and project."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)
    target_db = db_path or (settings.paths.data_dir / "memory.sqlite3")
    store = SQLiteMemoryStore(target_db)
    records = store.search(
        query,
        category=category,
        project_id=project,
        include_outdated=include_outdated,
        limit=limit,
    )

    if as_json:
        payload = [rec.model_dump(mode="json") for rec in records]
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    if not records:
        typer.echo("No matching memories found.")
        return

    for rec in records:
        typer.echo(
            f"[{rec.memory_id}] ({rec.category.value} | {rec.verification_status.value} | "
            f"conf={rec.confidence:.2f}) {rec.title}: {rec.content}"
        )


project_app = typer.Typer(help="Track engineering projects and technical activity.")
app.add_typer(project_app, name="project")


@project_app.command("register")
def project_register_command(
    repo_path: Annotated[Path, typer.Argument(help="Local project directory to register.")],
    name: Annotated[str | None, typer.Option("--name", "-n", help="Project display name.")] = None,
    notes: Annotated[str, typer.Option("--notes", help="Optional technical notes.")] = "",
    db_path: Annotated[Path | None, typer.Option("--db", help="Optional SQLite DB path.")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Register or refresh an engineering project with AST and Git metadata."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)
    target_db = db_path or (settings.paths.data_dir / "tracking.sqlite3")
    try:
        tracker = ProjectTracker(target_db)
        project = tracker.register_project(repo_path, name=name, notes=notes)
    except (ProjectTrackerError, MemoryStoreError) as exc:
        typer.echo(f"Project tracker error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(project.model_dump(mode="json"), indent=2, ensure_ascii=False))
        return
    typer.echo(
        f"Registered {project.project_id} ({project.name}): "
        f"branch={project.active_branch or '-'}, "
        f"modules={project.module_count}, symbols={project.symbol_count}"
    )


@project_app.command("list")
def project_list_command(
    db_path: Annotated[Path | None, typer.Option("--db", help="Optional SQLite DB path.")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """List all tracked engineering projects."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)
    target_db = db_path or (settings.paths.data_dir / "tracking.sqlite3")
    tracker = ProjectTracker(target_db)
    projects = tracker.list_projects()

    if as_json:
        payload = [p.model_dump(mode="json") for p in projects]
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    if not projects:
        typer.echo("No tracked projects yet.")
        return
    for proj in projects:
        typer.echo(
            f"[{proj.project_id}] {proj.name} ({proj.status.value}) | "
            f"branch={proj.active_branch or '-'} | modules={proj.module_count} | "
            f"symbols={proj.symbol_count}"
        )


@project_app.command("status")
def project_status_command(
    project_id: Annotated[str, typer.Argument(help="Registered project ID.")],
    limit: Annotated[int, typer.Option("--limit", min=1, max=50)] = 10,
    db_path: Annotated[Path | None, typer.Option("--db", help="Optional SQLite DB path.")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Show project snapshot and recent technical activities."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)
    target_db = db_path or (settings.paths.data_dir / "tracking.sqlite3")
    tracker = ProjectTracker(target_db)
    project = tracker.get_project(project_id)
    if project is None:
        typer.echo(f"Project '{project_id}' not found.", err=True)
        raise typer.Exit(code=1)
    activities = tracker.list_activities(project_id, limit=limit)

    if as_json:
        payload = {
            "project": project.model_dump(mode="json"),
            "activities": [a.model_dump(mode="json") for a in activities],
        }
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    typer.echo(f"Project : {project.name} ({project.project_id}, {project.status.value})")
    typer.echo(f"Path    : {project.root_path}")
    typer.echo(
        f"Stats   : branch={project.active_branch or '-'}, "
        f"modules={project.module_count}, symbols={project.symbol_count}, "
        f"last_test={project.last_test_status or '-'}"
    )
    if activities:
        typer.echo("Recent Activities:")
        for act in activities:
            typer.echo(f"  - [{act.activity_type.value}] {act.summary}")


@app.command("chat")
def chat_command(
    model: Annotated[
        str | None,
        typer.Option("--model", "-m", help="Optional explicit model alias override."),
    ] = None,
    project: Annotated[
        str | None,
        typer.Option("--project", "-p", help="Optional project ID to scope memory recall."),
    ] = None,
    check_availability: Annotated[
        bool,
        typer.Option("--check-availability", help="Probe model availability before routing."),
    ] = False,
    config: Annotated[
        Path | None,
        typer.Option("--config", "-c", help="Optional path to a YAML configuration file."),
    ] = None,
    models_config: Annotated[
        Path | None,
        typer.Option("--models-config", help="Optional path to models.yaml."),
    ] = None,
) -> None:
    """Start an interactive engineering assistant CLI session."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)
    orchestrator = _build_orchestrator(
        models_config or settings.models_config_file,
        check_availability=check_availability,
    )
    memory_store = SQLiteMemoryStore(settings.paths.data_dir / "memory.sqlite3")
    project_tracker = ProjectTracker(settings.paths.data_dir / "tracking.sqlite3")
    knowledge_base = KnowledgeBase(settings.paths.data_dir / "knowledge.sqlite3")
    session = ChatSession(
        orchestrator=orchestrator,
        memory_store=memory_store,
        project_tracker=project_tracker,
        knowledge_base=knowledge_base,
        project_id=project,
        model_alias=model,
    )

    typer.echo("Personal Engineering AI interactive chat. Type /help or /exit.")
    while True:
        try:
            user_line = typer.prompt("You", prompt_suffix="> ")
        except (EOFError, KeyboardInterrupt, typer.Abort):
            typer.echo("\nGoodbye.")
            break

        outcome = session.handle_input(user_line)
        if outcome.output:
            meta = f" [{outcome.model_name}, {outcome.duration_ms}ms]" if outcome.model_name else ""
            typer.echo(f"\nAI{meta}:\n{outcome.output}\n")
        if outcome.should_exit:
            break


knowledge_app = typer.Typer(help="Ingest and search local documents, notes, and papers (FTS5).")
app.add_typer(knowledge_app, name="knowledge")


@knowledge_app.command("ingest")
def knowledge_ingest_command(
    paths: Annotated[list[Path], typer.Argument(help="File or directory path(s) to index.")],
    db_path: Annotated[Path | None, typer.Option("--db", help="Optional SQLite DB path.")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Index local Markdown, TXT, Python, or PDF files into the FTS5 knowledge base."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)
    target_db = db_path or (settings.paths.data_dir / "knowledge.sqlite3")

    try:
        kb = KnowledgeBase(target_db)
        report = kb.ingest(paths)
    except KnowledgeError as exc:
        typer.echo(f"Knowledge error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    if as_json:
        typer.echo(json.dumps(report.model_dump(mode="json"), indent=2, ensure_ascii=False))
        return
    typer.echo(
        f"Ingested: scanned={report.files_scanned}, indexed={report.files_indexed}, "
        f"unchanged={report.files_skipped_unchanged}, chunks={report.chunks_written}"
    )
    for err in report.skipped_errors:
        typer.echo(f"  skipped: {err}", err=True)


@knowledge_app.command("search")
def knowledge_search_command(
    query: Annotated[str, typer.Argument(help="Natural-language or keyword search query.")],
    top_k: Annotated[int, typer.Option("--top-k", "-k", min=1, max=20)] = 5,
    db_path: Annotated[Path | None, typer.Option("--db", help="Optional SQLite DB path.")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Search indexed local documents using SQLite FTS5 BM25 ranking."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)
    target_db = db_path or (settings.paths.data_dir / "knowledge.sqlite3")
    kb = KnowledgeBase(target_db)
    hits = kb.search(query, top_k=top_k)

    if as_json:
        payload = [h.model_dump(mode="json") for h in hits]
        typer.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    if not hits:
        typer.echo("No matching document passages found.")
        return
    for hit in hits:
        preview = hit.content[:240].replace("\n", " ")
        typer.echo(f"[{hit.title} #{hit.chunk_index}] ({hit.source_path})\n  {preview}\n")


@app.command("serve")
def serve_command(
    host: Annotated[str, typer.Option("--host", help="Loopback bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", min=1, max=65535, help="Local TCP port.")] = 8080,
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
    project: Annotated[str | None, typer.Option("--project", "-p")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    models_config: Annotated[Path | None, typer.Option("--models-config")] = None,
) -> None:
    """Start the localhost-only Personal Engineering AI web dashboard and REST API."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)
    orchestrator = _build_orchestrator(models_config or settings.models_config_file)
    memory_store = SQLiteMemoryStore(settings.paths.data_dir / "memory.sqlite3")
    project_tracker = ProjectTracker(settings.paths.data_dir / "tracking.sqlite3")
    knowledge_base = KnowledgeBase(settings.paths.data_dir / "knowledge.sqlite3")
    session = ChatSession(
        orchestrator=orchestrator,
        memory_store=memory_store,
        project_tracker=project_tracker,
        knowledge_base=knowledge_base,
        project_id=project,
        model_alias=model,
    )
    ctx = WebAppContext(
        orchestrator=orchestrator,
        memory_store=memory_store,
        project_tracker=project_tracker,
        knowledge_base=knowledge_base,
        chat_session=session,
    )
    try:
        server = create_web_server(ctx, host=host, port=port)
    except WebServerError as exc:
        typer.echo(f"Web server error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(f"Personal Engineering AI Web UI running at http://{host}:{port} (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        typer.echo("\nShutting down local server.")
    finally:
        server.server_close()


@app.command("watch")
def watch_command(
    paths: Annotated[
        list[Path],
        typer.Argument(help="Allowlisted project directory path(s) to watch."),
    ],
    interval: Annotated[
        float,
        typer.Option("--interval", min=1.0, max=3600.0, help="Polling interval in seconds."),
    ] = 10.0,
    once: Annotated[
        bool,
        typer.Option("--once", help="Run a single scan pass and exit instead of looping."),
    ] = False,
    run_tests: Annotated[
        bool,
        typer.Option("--run-tests", help="Run pytest in sandbox on modified Python projects."),
    ] = False,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    as_json: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Watch allowlisted project directories, analyze code edits, and collect experiences."""
    settings = _load_or_exit(config)
    configure_logging(settings.logging, logs_dir=settings.paths.logs_dir)
    data_dir = settings.paths.data_dir

    try:
        watcher = WorkspaceWatcher(
            watch_dirs=paths,
            memory_store=SQLiteMemoryStore(data_dir / "memory.sqlite3"),
            project_tracker=ProjectTracker(data_dir / "tracking.sqlite3"),
            knowledge_base=KnowledgeBase(data_dir / "knowledge.sqlite3"),
            experience_collector=ExperienceCollector(data_dir / "experiences.sqlite3"),
            run_tests=run_tests,
        )
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Watch error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    def _emit_summary(summary: WatchScanSummary) -> None:
        if as_json:
            typer.echo(json.dumps(summary.model_dump(mode="json"), indent=2, ensure_ascii=False))
            return
        typer.echo(
            f"[watch] scanned={summary.files_scanned} changed={summary.files_changed} "
            f"syntax_errors={summary.syntax_errors} kb_chunks={summary.kb_chunks_updated} "
            f"experiences={summary.experiences_recorded}"
        )
        for ev in summary.events:
            tag = "OK" if ev.syntax_ok else "SYNTAX_ERROR"
            typer.echo(
                f"  - ({ev.change_kind}) {ev.file_path} [{tag}, symbols={ev.symbol_count}, "
                f"exp={ev.experience_quality or 'skipped'}]"
            )

    if once:
        _emit_summary(watcher.scan_once())
        return

    baseline = watcher.seed_baseline()
    typer.echo(
        f"Watching {len(paths)} allowlisted directorie(s) "
        f"(baseline={baseline} files, interval={interval}s, run_tests={run_tests}). "
        "Press Ctrl+C to stop."
    )
    try:
        watcher.watch_loop(
            interval_seconds=interval,
            seed_existing=False,
            on_scan=_emit_summary,
        )
    except KeyboardInterrupt:
        typer.echo("\nStopped workspace watcher.")


def main() -> None:
    """Console script entry point."""
    app()
