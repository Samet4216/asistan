"""SQLite Experience Collector gating verified training examples (Milestone A7)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

from personal_ai.core.task_manager import TaskType
from personal_ai.learning.models import (
    DatasetExportSummary,
    ExampleQualityStatus,
    ExperienceOutcome,
    ExperienceRecord,
)
from personal_ai.memory.store import _assert_no_secrets

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS experiences (
    experience_id TEXT PRIMARY KEY,
    task_type TEXT NOT NULL,
    prompt TEXT NOT NULL,
    response TEXT NOT NULL,
    outcome TEXT NOT NULL,
    verified_by_tests INTEGER NOT NULL,
    quality_status TEXT NOT NULL,
    model_provider TEXT NOT NULL,
    model_name TEXT NOT NULL,
    project_id TEXT,
    diagnostic_note TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_experiences_quality
    ON experiences (quality_status, task_type, created_at);
"""


def _classify_quality(
    outcome: ExperienceOutcome,
    verified_by_tests: bool,
) -> ExampleQualityStatus:
    """Enforce AGENTS.md Section 8: only verified successes enter training targets."""
    if outcome in {ExperienceOutcome.FAILED, ExperienceOutcome.ROLLED_BACK}:
        return ExampleQualityStatus.DIAGNOSTIC_ONLY
    if verified_by_tests:
        return ExampleQualityStatus.ACCEPTED
    return ExampleQualityStatus.REJECTED


def _row_to_experience(row: sqlite3.Row) -> ExperienceRecord:
    return ExperienceRecord(
        experience_id=str(row["experience_id"]),
        task_type=TaskType(str(row["task_type"])),
        prompt=str(row["prompt"]),
        response=str(row["response"]),
        outcome=ExperienceOutcome(str(row["outcome"])),
        verified_by_tests=bool(row["verified_by_tests"]),
        quality_status=ExampleQualityStatus(str(row["quality_status"])),
        model_provider=str(row["model_provider"]),
        model_name=str(row["model_name"]),
        project_id=str(row["project_id"]) if row["project_id"] is not None else None,
        diagnostic_note=(
            str(row["diagnostic_note"]) if row["diagnostic_note"] is not None else None
        ),
        created_at=datetime.fromisoformat(str(row["created_at"])),
    )


class ExperienceCollector:
    """Collects verified task experiences and diagnostic failures for periodic training."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path).resolve()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def record(
        self,
        *,
        task_type: TaskType,
        prompt: str,
        response: str,
        outcome: ExperienceOutcome,
        verified_by_tests: bool,
        model_provider: str,
        model_name: str,
        project_id: str | None = None,
        diagnostic_note: str | None = None,
    ) -> ExperienceRecord:
        """Record an experience after secret scanning and strict quality gating."""
        _assert_no_secrets(prompt, response, diagnostic_note or "")
        quality = _classify_quality(outcome, verified_by_tests)
        entry = ExperienceRecord(
            task_type=task_type,
            prompt=prompt.strip(),
            response=response.strip(),
            outcome=outcome,
            verified_by_tests=verified_by_tests,
            quality_status=quality,
            model_provider=model_provider.strip(),
            model_name=model_name.strip(),
            project_id=project_id.strip() if project_id and project_id.strip() else None,
            diagnostic_note=diagnostic_note.strip() if diagnostic_note else None,
        )

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiences (
                    experience_id, task_type, prompt, response, outcome,
                    verified_by_tests, quality_status, model_provider, model_name,
                    project_id, diagnostic_note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.experience_id,
                    entry.task_type.value,
                    entry.prompt,
                    entry.response,
                    entry.outcome.value,
                    1 if entry.verified_by_tests else 0,
                    entry.quality_status.value,
                    entry.model_provider,
                    entry.model_name,
                    entry.project_id,
                    entry.diagnostic_note,
                    entry.created_at.isoformat(),
                ),
            )
        return entry

    def list_by_quality(
        self,
        quality_status: ExampleQualityStatus,
        *,
        task_type: TaskType | None = None,
        limit: int = 100,
    ) -> list[ExperienceRecord]:
        """Return recorded experiences matching ``quality_status``."""
        clauses = ["quality_status = ?"]
        params: list[object] = [quality_status.value]
        if task_type is not None:
            clauses.append("task_type = ?")
            params.append(task_type.value)
        params.append(max(1, limit))

        sql = (
            f"SELECT * FROM experiences WHERE {' AND '.join(clauses)} "
            "ORDER BY created_at DESC LIMIT ?"
        )
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_experience(row) for row in rows]

    def export_training_jsonl(
        self,
        output_path: Path | str,
        *,
        task_type: TaskType | None = None,
    ) -> DatasetExportSummary:
        """Export strictly ACCEPTED (test-verified) experiences to a JSONL training file."""
        target = Path(output_path).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)

        accepted = self.list_by_quality(
            ExampleQualityStatus.ACCEPTED,
            task_type=task_type,
            limit=100_000,
        )
        diagnostic = self.list_by_quality(
            ExampleQualityStatus.DIAGNOSTIC_ONLY,
            task_type=task_type,
            limit=100_000,
        )
        rejected = self.list_by_quality(
            ExampleQualityStatus.REJECTED,
            task_type=task_type,
            limit=100_000,
        )

        lines: list[str] = []
        for item in accepted:
            payload = {
                "experience_id": item.experience_id,
                "task_type": item.task_type.value,
                "prompt": item.prompt,
                "response": item.response,
                "text": f"USER: {item.prompt}\nASSISTANT: {item.response}\n",
            }
            lines.append(json.dumps(payload, ensure_ascii=False))

        target.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        return DatasetExportSummary(
            output_path=target,
            exported_count=len(accepted),
            skipped_diagnostic_count=len(diagnostic),
            skipped_rejected_count=len(rejected),
        )
