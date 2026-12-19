"""Background Workspace Watcher analyzing code edits and collecting learning signals (A12)."""

from __future__ import annotations

import contextlib
import hashlib
import time
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from personal_ai.core.exceptions import ExecutionError, MemorySecurityError
from personal_ai.core.task_manager import TaskType
from personal_ai.knowledge import KnowledgeBase, KnowledgeError
from personal_ai.learning import ExperienceCollector, ExperienceOutcome
from personal_ai.memory import MemoryCategory, SQLiteMemoryStore, VerificationStatus
from personal_ai.repository.analyzer import is_secret_file
from personal_ai.repository.ast_parser import PythonASTParser
from personal_ai.testing import TestRunner
from personal_ai.tracking import ActivityType, ProjectTracker

_IGNORED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "node_modules",
        "build",
        "dist",
    }
)


class FileChangeEvent(BaseModel):
    """Structured analysis outcome for one created or modified workspace file."""

    model_config = ConfigDict(frozen=True)

    project_id: str
    file_path: str
    change_kind: str  # "created" | "modified"
    symbol_count: int = Field(default=0, ge=0)
    syntax_ok: bool = True
    syntax_error: str | None = None
    kb_chunks_written: int = Field(default=0, ge=0)
    tests_verified: bool = False
    experience_quality: str | None = None


class WatchScanSummary(BaseModel):
    """Aggregate report from a single polling pass across allowlisted directories."""

    model_config = ConfigDict(frozen=True)

    files_scanned: int = Field(ge=0)
    files_changed: int = Field(ge=0)
    syntax_errors: int = Field(ge=0)
    kb_chunks_updated: int = Field(ge=0)
    experiences_recorded: int = Field(ge=0)
    events: tuple[FileChangeEvent, ...] = ()


class WorkspaceWatcher:
    """Allowlisted background observer that analyzes edits, updates KB, and curates experiences.

    Strictly follows AGENTS.md Sections 7, 8, and 9:
      - Watches ONLY explicitly registered directories (zero system-wide surveillance).
      - Skips secrets (`.env`, `*.key`, `*.pem`, etc.) and hidden VCS/venv directories.
      - Never overwrites model weights automatically on file save; instead records
        structured episodes and test-gated candidate experiences for periodic training.
    """

    def __init__(
        self,
        *,
        watch_dirs: Sequence[Path | str],
        memory_store: SQLiteMemoryStore,
        project_tracker: ProjectTracker,
        knowledge_base: KnowledgeBase,
        experience_collector: ExperienceCollector,
        extensions: tuple[str, ...] = (".py", ".md", ".txt"),
        run_tests: bool = False,
        max_file_bytes: int = 512_000,
    ) -> None:
        if not watch_dirs:
            raise ValueError("WorkspaceWatcher requires at least one allowlisted directory.")

        self._roots: list[tuple[str, Path]] = []
        for raw in watch_dirs:
            resolved = Path(raw).resolve()
            if not resolved.exists() or not resolved.is_dir():
                raise FileNotFoundError(f"Watch directory does not exist: '{resolved}'")
            proj = project_tracker.register_project(resolved, analyze=False)
            self._roots.append((proj.project_id, resolved))

        self._memory = memory_store
        self._tracker = project_tracker
        self._knowledge = knowledge_base
        self._collector = experience_collector
        self._parser = PythonASTParser()
        self._ext_set = {e.lower() for e in extensions}
        self._run_tests = run_tests
        self._max_file_bytes = max_file_bytes
        self._snapshots: dict[str, str] = {}

    def _iter_watched_files(self) -> list[tuple[str, Path, Path]]:
        results: list[tuple[str, Path, Path]] = []
        for project_id, root in self._roots:
            for file_path in sorted(p for p in root.rglob("*") if p.is_file()):
                rel_parts = file_path.relative_to(root).parts
                if any(part in _IGNORED_DIRS for part in rel_parts):
                    continue
                if is_secret_file(file_path):
                    continue
                if file_path.suffix.lower() not in self._ext_set:
                    continue
                try:
                    if file_path.stat().st_size > self._max_file_bytes:
                        continue
                except OSError:
                    continue
                results.append((project_id, root, file_path))
        return results

    def seed_baseline(self) -> int:
        """Hash existing files without emitting change events so only new edits trigger."""
        files = self._iter_watched_files()
        for _, _, file_path in files:
            try:
                digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
                self._snapshots[str(file_path)] = digest
            except OSError:
                continue
        return len(self._snapshots)

    def _process_changed_file(
        self,
        *,
        project_id: str,
        root: Path,
        file_path: Path,
        change_kind: str,
    ) -> FileChangeEvent:
        rel_posix = file_path.relative_to(root).as_posix()
        symbol_count = 0
        symbol_names: list[str] = []
        syntax_ok = True
        syntax_error: str | None = None

        if file_path.suffix.lower() == ".py":
            parsed = self._parser.parse_file(file_path, rel_posix)
            symbol_count = len(parsed.symbols)
            symbol_names = [s.name for s in parsed.symbols[:8]]
            if parsed.parse_error:
                syntax_ok = False
                syntax_error = parsed.parse_error

        kb_chunks = 0
        try:
            ingest_report = self._knowledge.ingest([file_path])
            kb_chunks = ingest_report.chunks_written
        except KnowledgeError:
            kb_chunks = 0

        tests_verified = False
        if self._run_tests and syntax_ok and file_path.suffix.lower() == ".py":
            try:
                runner = TestRunner(workspace_root=root, timeout_seconds=60.0)
                test_report = runner.run_pytest()
                tests_verified = test_report.succeeded and test_report.passed > 0
            except ExecutionError:
                tests_verified = False

        summary_text = (
            f"{change_kind} {rel_posix} "
            f"(symbols={symbol_count}, syntax={'ok' if syntax_ok else 'error'}, "
            f"kb_chunks={kb_chunks})"
        )
        with contextlib.suppress(MemorySecurityError):
            self._tracker.log_activity(
                project_id=project_id,
                activity_type=ActivityType.CODE_EDIT,
                summary=summary_text,
                metadata={
                    "file": rel_posix,
                    "change_kind": change_kind,
                    "symbols": symbol_names,
                    "syntax_ok": syntax_ok,
                    "tests_verified": tests_verified,
                },
            )

        with contextlib.suppress(MemorySecurityError):
            sym_note = f" Symbols: {', '.join(symbol_names)}." if symbol_names else ""
            err_note = f" SyntaxError: {syntax_error}" if syntax_error else ""
            self._memory.add(
                category=MemoryCategory.EPISODIC,
                title=f"Code {change_kind}: {rel_posix}",
                content=f"Observed {change_kind} on {rel_posix}.{sym_note}{err_note}".strip(),
                source=f"workspace-watcher:{rel_posix}",
                confidence=0.9 if syntax_ok else 0.7,
                verification_status=(
                    VerificationStatus.VERIFIED if tests_verified else VerificationStatus.OBSERVED
                ),
                project_id=project_id,
            )

        exp_quality: str | None = None
        try:
            content_preview = file_path.read_text(encoding="utf-8")[:4000]
            if content_preview.strip():
                outcome = ExperienceOutcome.SUCCEEDED if syntax_ok else ExperienceOutcome.FAILED
                rec = self._collector.record(
                    task_type=TaskType.CODING,
                    prompt=f"Workspace {change_kind} file: {rel_posix}",
                    response=content_preview,
                    outcome=outcome,
                    verified_by_tests=tests_verified,
                    model_provider="workspace_watcher",
                    model_name="human_or_external_ai",
                    project_id=project_id,
                    diagnostic_note=syntax_error,
                )
                exp_quality = rec.quality_status.value
        except (OSError, UnicodeDecodeError, MemorySecurityError):
            exp_quality = None

        return FileChangeEvent(
            project_id=project_id,
            file_path=rel_posix,
            change_kind=change_kind,
            symbol_count=symbol_count,
            syntax_ok=syntax_ok,
            syntax_error=syntax_error,
            kb_chunks_written=kb_chunks,
            tests_verified=tests_verified,
            experience_quality=exp_quality,
        )

    def scan_once(self) -> WatchScanSummary:
        """Run one full hash-comparison pass and analyze all created/modified files."""
        files = self._iter_watched_files()
        events: list[FileChangeEvent] = []
        syntax_errors = 0
        kb_chunks_total = 0
        experiences_count = 0

        for project_id, root, file_path in files:
            key = str(file_path)
            try:
                digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
            except OSError:
                continue

            previous = self._snapshots.get(key)
            if previous == digest:
                continue

            change_kind = "created" if previous is None else "modified"
            self._snapshots[key] = digest

            event = self._process_changed_file(
                project_id=project_id,
                root=root,
                file_path=file_path,
                change_kind=change_kind,
            )
            events.append(event)
            if not event.syntax_ok:
                syntax_errors += 1
            kb_chunks_total += event.kb_chunks_written
            if event.experience_quality is not None:
                experiences_count += 1

        return WatchScanSummary(
            files_scanned=len(files),
            files_changed=len(events),
            syntax_errors=syntax_errors,
            kb_chunks_updated=kb_chunks_total,
            experiences_recorded=experiences_count,
            events=tuple(events),
        )

    def watch_loop(
        self,
        *,
        interval_seconds: float = 10.0,
        seed_existing: bool = True,
        on_scan: Callable[[WatchScanSummary], None] | None = None,
    ) -> None:
        """Poll allowlisted directories continuously until interrupted."""
        if seed_existing:
            self.seed_baseline()
        while True:
            summary = self.scan_once()
            if on_scan is not None and summary.files_changed > 0:
                on_scan(summary)
            time.sleep(max(0.5, interval_seconds))
