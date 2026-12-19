"""SQLite-backed Technical Project & Activity Tracker (Milestone A8)."""

from __future__ import annotations

import json
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from personal_ai.core.exceptions import PersonalAIError
from personal_ai.memory.store import _assert_no_secrets
from personal_ai.repository.analyzer import RepositoryAnalyzer
from personal_ai.tracking.models import (
    ActivityRecord,
    ActivityType,
    ProjectRecord,
    ProjectStatus,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS projects (
    project_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    root_path TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL,
    active_branch TEXT,
    module_count INTEGER NOT NULL DEFAULT 0,
    symbol_count INTEGER NOT NULL DEFAULT 0,
    last_test_status TEXT,
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS activities (
    activity_id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    activity_type TEXT NOT NULL,
    summary TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(project_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_activities_project_time
    ON activities (project_id, created_at DESC);
"""

_SLUG_RE = re.compile(r"[^a-z0-9_-]+")


class ProjectTrackerError(PersonalAIError):
    """Raised when a project tracking operation fails."""


def _slugify(name: str) -> str:
    slug = _SLUG_RE.sub("-", name.strip().lower()).strip("-")
    return slug or "project"


def _row_to_project(row: sqlite3.Row) -> ProjectRecord:
    return ProjectRecord(
        project_id=str(row["project_id"]),
        name=str(row["name"]),
        root_path=str(row["root_path"]),
        status=ProjectStatus(str(row["status"])),
        active_branch=str(row["active_branch"]) if row["active_branch"] is not None else None,
        module_count=int(row["module_count"]),
        symbol_count=int(row["symbol_count"]),
        last_test_status=(
            str(row["last_test_status"]) if row["last_test_status"] is not None else None
        ),
        notes=str(row["notes"]),
        created_at=datetime.fromisoformat(str(row["created_at"])),
        updated_at=datetime.fromisoformat(str(row["updated_at"])),
    )


def _row_to_activity(row: sqlite3.Row) -> ActivityRecord:
    raw_meta = json.loads(str(row["metadata_json"]))
    meta: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, dict) else {}
    return ActivityRecord(
        activity_id=str(row["activity_id"]),
        project_id=str(row["project_id"]),
        activity_type=ActivityType(str(row["activity_type"])),
        summary=str(row["summary"]),
        metadata=meta,
        created_at=datetime.fromisoformat(str(row["created_at"])),
    )


class ProjectTracker:
    """Explicit engineering project & activity tracker (zero user surveillance)."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        analyzer: RepositoryAnalyzer | None = None,
    ) -> None:
        self._db_path = Path(db_path).resolve()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._analyzer = analyzer or RepositoryAnalyzer()
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def register_project(
        self,
        root_path: Path | str,
        *,
        name: str | None = None,
        notes: str = "",
        analyze: bool = True,
    ) -> ProjectRecord:
        """Register or refresh an engineering project using real AST/Git inspection."""
        resolved = Path(root_path).resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise ProjectTrackerError(f"Project directory does not exist: '{resolved}'")

        _assert_no_secrets(notes)
        display_name = (name or resolved.name).strip()
        project_id = _slugify(display_name)

        active_branch: str | None = None
        module_count = 0
        symbol_count = 0
        if analyze:
            report = self._analyzer.analyze(resolved)
            module_count = len(report.python_modules)
            symbol_count = len(report.symbols)
            if report.git_info.is_git_repo:
                active_branch = report.git_info.current_branch

        now = datetime.now(UTC)
        with self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM projects WHERE root_path = ? OR project_id = ?",
                (str(resolved), project_id),
            ).fetchone()

            if existing is not None:
                pid = str(existing["project_id"])
                conn.execute(
                    """
                    UPDATE projects
                    SET name = ?, active_branch = ?, module_count = ?, symbol_count = ?,
                        notes = ?, updated_at = ?
                    WHERE project_id = ?
                    """,
                    (
                        display_name,
                        active_branch,
                        module_count,
                        symbol_count,
                        notes.strip() or str(existing["notes"]),
                        now.isoformat(),
                        pid,
                    ),
                )
                row = conn.execute(
                    "SELECT * FROM projects WHERE project_id = ?",
                    (pid,),
                ).fetchone()
                assert row is not None
                project = _row_to_project(row)
            else:
                project = ProjectRecord(
                    project_id=project_id,
                    name=display_name,
                    root_path=str(resolved),
                    status=ProjectStatus.ACTIVE,
                    active_branch=active_branch,
                    module_count=module_count,
                    symbol_count=symbol_count,
                    notes=notes.strip(),
                    created_at=now,
                    updated_at=now,
                )
                conn.execute(
                    """
                    INSERT INTO projects (
                        project_id, name, root_path, status, active_branch,
                        module_count, symbol_count, last_test_status, notes,
                        created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        project.project_id,
                        project.name,
                        project.root_path,
                        project.status.value,
                        project.active_branch,
                        project.module_count,
                        project.symbol_count,
                        project.last_test_status,
                        project.notes,
                        project.created_at.isoformat(),
                        project.updated_at.isoformat(),
                    ),
                )

        self.log_activity(
            project_id=project.project_id,
            activity_type=ActivityType.PROJECT_REGISTERED,
            summary=(
                f"Registered/refreshed '{project.name}' "
                f"(modules={module_count}, symbols={symbol_count})"
            ),
            metadata={"branch": active_branch, "modules": module_count, "symbols": symbol_count},
        )
        return project

    def log_activity(
        self,
        *,
        project_id: str,
        activity_type: ActivityType,
        summary: str,
        metadata: dict[str, Any] | None = None,
        last_test_status: str | None = None,
    ) -> ActivityRecord:
        """Record a technical engineering activity against a registered project."""
        clean_summary = summary.strip()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        _assert_no_secrets(clean_summary, meta_json)

        record = ActivityRecord(
            project_id=project_id,
            activity_type=activity_type,
            summary=clean_summary,
            metadata=dict(metadata or {}),
        )

        with self._connect() as conn:
            exists = conn.execute(
                "SELECT 1 FROM projects WHERE project_id = ?",
                (project_id,),
            ).fetchone()
            if exists is None:
                raise ProjectTrackerError(f"Project '{project_id}' is not registered.")

            conn.execute(
                """
                INSERT INTO activities (
                    activity_id, project_id, activity_type, summary, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    record.activity_id,
                    record.project_id,
                    record.activity_type.value,
                    record.summary,
                    meta_json,
                    record.created_at.isoformat(),
                ),
            )
            if last_test_status is not None:
                conn.execute(
                    "UPDATE projects SET last_test_status = ?, updated_at = ? WHERE project_id = ?",
                    (last_test_status, record.created_at.isoformat(), project_id),
                )

        return record

    def get_project(self, project_id: str) -> ProjectRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM projects WHERE project_id = ?",
                (project_id,),
            ).fetchone()
        return _row_to_project(row) if row is not None else None

    def list_projects(self, *, status: ProjectStatus | None = None) -> list[ProjectRecord]:
        with self._connect() as conn:
            if status is not None:
                rows = conn.execute(
                    "SELECT * FROM projects WHERE status = ? ORDER BY updated_at DESC",
                    (status.value,),
                ).fetchall()
            else:
                rows = conn.execute("SELECT * FROM projects ORDER BY updated_at DESC").fetchall()
        return [_row_to_project(row) for row in rows]

    def list_activities(self, project_id: str, *, limit: int = 20) -> list[ActivityRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM activities
                WHERE project_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (project_id, max(1, limit)),
            ).fetchall()
        return [_row_to_activity(row) for row in rows]
