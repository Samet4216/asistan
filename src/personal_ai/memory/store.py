"""SQLite-backed Memory Store enforcing deduplication, contradictions, and secret safety (A6)."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from personal_ai.core.exceptions import MemorySecurityError, MemoryStoreError
from personal_ai.memory.models import (
    MemoryCategory,
    MemoryRecord,
    MemoryWriteResult,
    VerificationStatus,
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"-----BEGIN\s+[A-Z ]*PRIVATE KEY-----"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._-]{16,}\b"),
    re.compile(
        r"(?i)\b(?:api[_-]?key|secret[_-]?key|access[_-]?token|password|passwd)\s*[:=]\s*['\"]?[^\s'\"]{6,}"
    ),
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS memories (
    memory_id TEXT PRIMARY KEY,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    source TEXT NOT NULL,
    confidence REAL NOT NULL,
    verification_status TEXT NOT NULL,
    project_id TEXT,
    topic_key TEXT,
    tags_json TEXT NOT NULL DEFAULT '[]',
    is_outdated INTEGER NOT NULL DEFAULT 0,
    contradicts_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memories_category_project
    ON memories (category, project_id, is_outdated);

CREATE INDEX IF NOT EXISTS idx_memories_topic
    ON memories (category, project_id, topic_key);
"""


def _assert_no_secrets(*texts: str) -> None:
    for text in texts:
        for pattern in _SECRET_PATTERNS:
            if pattern.search(text):
                raise MemorySecurityError(
                    "Refusing to store memory: payload appears to contain credentials or secrets."
                )


def _normalize_topic(topic_key: str | None) -> str | None:
    if topic_key is None:
        return None
    cleaned = topic_key.strip().lower()
    return cleaned or None


def _row_to_record(row: sqlite3.Row) -> MemoryRecord:
    raw_tags = json.loads(str(row["tags_json"]))
    tags = tuple(str(item) for item in raw_tags) if isinstance(raw_tags, list) else ()
    return MemoryRecord(
        memory_id=str(row["memory_id"]),
        category=MemoryCategory(str(row["category"])),
        title=str(row["title"]),
        content=str(row["content"]),
        source=str(row["source"]),
        confidence=float(row["confidence"]),
        verification_status=VerificationStatus(str(row["verification_status"])),
        project_id=str(row["project_id"]) if row["project_id"] is not None else None,
        topic_key=str(row["topic_key"]) if row["topic_key"] is not None else None,
        tags=tags,
        is_outdated=bool(row["is_outdated"]),
        contradicts_id=str(row["contradicts_id"]) if row["contradicts_id"] is not None else None,
        created_at=datetime.fromisoformat(str(row["created_at"])),
        updated_at=datetime.fromisoformat(str(row["updated_at"])),
    )


class SQLiteMemoryStore:
    """Persistent SQLite memory store implementing AGENTS.md Section 7 policies."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path).resolve()
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.executescript(_SCHEMA_SQL)

    def add(
        self,
        *,
        category: MemoryCategory,
        title: str,
        content: str,
        source: str,
        confidence: float = 0.8,
        verification_status: VerificationStatus = VerificationStatus.OBSERVED,
        project_id: str | None = None,
        topic_key: str | None = None,
        tags: Sequence[str] = (),
    ) -> MemoryWriteResult:
        """Store a memory while blocking secrets, deduplicating, and preserving contradictions."""
        clean_title = title.strip()
        clean_content = content.strip()
        clean_source = source.strip()
        clean_project = project_id.strip() if project_id and project_id.strip() else None
        clean_topic = _normalize_topic(topic_key)
        clean_tags = tuple(sorted({t.strip().lower() for t in tags if t.strip()}))

        _assert_no_secrets(clean_title, clean_content, clean_source)

        with self._connect() as conn:
            # 1. Exact duplicate check (non-outdated).
            dup_row = conn.execute(
                """
                SELECT * FROM memories
                WHERE category = ?
                  AND COALESCE(project_id, '') = COALESCE(?, '')
                  AND title = ?
                  AND content = ?
                  AND is_outdated = 0
                LIMIT 1
                """,
                (category.value, clean_project, clean_title, clean_content),
            ).fetchone()
            if dup_row is not None:
                existing = _row_to_record(dup_row)
                return MemoryWriteResult(
                    record=existing,
                    created=False,
                    duplicate_of=existing.memory_id,
                    contradicts_id=existing.contradicts_id,
                )

            # 2. Contradiction detection on shared (category, project_id, topic_key).
            contradicts_id: str | None = None
            if clean_topic is not None:
                conflict_row = conn.execute(
                    """
                    SELECT memory_id, content FROM memories
                    WHERE category = ?
                      AND COALESCE(project_id, '') = COALESCE(?, '')
                      AND topic_key = ?
                      AND is_outdated = 0
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    (category.value, clean_project, clean_topic),
                ).fetchone()
                if conflict_row is not None and str(conflict_row["content"]) != clean_content:
                    contradicts_id = str(conflict_row["memory_id"])

            record = MemoryRecord(
                category=category,
                title=clean_title,
                content=clean_content,
                source=clean_source,
                confidence=confidence,
                verification_status=verification_status,
                project_id=clean_project,
                topic_key=clean_topic,
                tags=clean_tags,
                is_outdated=False,
                contradicts_id=contradicts_id,
            )

            conn.execute(
                """
                INSERT INTO memories (
                    memory_id, category, title, content, source, confidence,
                    verification_status, project_id, topic_key, tags_json,
                    is_outdated, contradicts_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.memory_id,
                    record.category.value,
                    record.title,
                    record.content,
                    record.source,
                    record.confidence,
                    record.verification_status.value,
                    record.project_id,
                    record.topic_key,
                    json.dumps(list(record.tags)),
                    0,
                    record.contradicts_id,
                    record.created_at.isoformat(),
                    record.updated_at.isoformat(),
                ),
            )

        return MemoryWriteResult(
            record=record,
            created=True,
            duplicate_of=None,
            contradicts_id=contradicts_id,
        )

    def get(self, memory_id: str) -> MemoryRecord | None:
        """Fetch a single memory record by ID."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
        return _row_to_record(row) if row is not None else None

    def mark_outdated(self, memory_id: str) -> MemoryRecord:
        """Flag an existing memory as outdated without deleting historical evidence."""
        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            cursor = conn.execute(
                "UPDATE memories SET is_outdated = 1, updated_at = ? WHERE memory_id = ?",
                (now, memory_id),
            )
            if cursor.rowcount == 0:
                raise MemoryStoreError(f"Memory '{memory_id}' not found.")
            row = conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
        assert row is not None
        return _row_to_record(row)

    def promote_verification(
        self,
        memory_id: str,
        *,
        new_status: VerificationStatus,
        evidence_source: str,
        confidence: float | None = None,
    ) -> MemoryRecord:
        """Update verification status only when explicit verification evidence is provided."""
        clean_evidence = evidence_source.strip()
        if not clean_evidence:
            raise MemoryStoreError(
                "Promoting verification status requires a non-empty evidence_source."
            )
        _assert_no_secrets(clean_evidence)

        now = datetime.now(UTC).isoformat()
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
            if row is None:
                raise MemoryStoreError(f"Memory '{memory_id}' not found.")

            updated_conf = float(row["confidence"]) if confidence is None else confidence
            if not (0.0 <= updated_conf <= 1.0):
                raise MemoryStoreError(f"confidence must be in [0, 1], got {updated_conf}.")

            conn.execute(
                """
                UPDATE memories
                SET verification_status = ?, source = ?, confidence = ?, updated_at = ?
                WHERE memory_id = ?
                """,
                (new_status.value, clean_evidence, updated_conf, now, memory_id),
            )
            updated_row = conn.execute(
                "SELECT * FROM memories WHERE memory_id = ?",
                (memory_id,),
            ).fetchone()
        assert updated_row is not None
        return _row_to_record(updated_row)

    def search(
        self,
        query: str | None = None,
        *,
        category: MemoryCategory | None = None,
        project_id: str | None = None,
        verification_status: VerificationStatus | None = None,
        include_outdated: bool = False,
        limit: int = 20,
    ) -> list[MemoryRecord]:
        """Search memories by filters and case-insensitive keyword matching."""
        clauses: list[str] = []
        params: list[object] = []

        if not include_outdated:
            clauses.append("is_outdated = 0")
        if category is not None:
            clauses.append("category = ?")
            params.append(category.value)
        if project_id is not None:
            clauses.append("project_id = ?")
            params.append(project_id)
        if verification_status is not None:
            clauses.append("verification_status = ?")
            params.append(verification_status.value)
        if query and query.strip():
            like = f"%{query.strip()}%"
            clauses.append("(title LIKE ? OR content LIKE ? OR tags_json LIKE ?)")
            params.extend([like, like, like])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = (
            f"SELECT * FROM memories {where_sql} ORDER BY confidence DESC, updated_at DESC LIMIT ?"
        )
        params.append(max(1, limit))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_record(row) for row in rows]

    def list_contradictions(self) -> list[tuple[MemoryRecord, MemoryRecord]]:
        """Return pairs of ``(newer_record, contradicted_record)`` preserved in the store."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM memories WHERE contradicts_id IS NOT NULL ORDER BY created_at DESC"
            ).fetchall()
            pairs: list[tuple[MemoryRecord, MemoryRecord]] = []
            for row in rows:
                newer = _row_to_record(row)
                if newer.contradicts_id is None:
                    continue
                older_row = conn.execute(
                    "SELECT * FROM memories WHERE memory_id = ?",
                    (newer.contradicts_id,),
                ).fetchone()
                if older_row is not None:
                    pairs.append((newer, _row_to_record(older_row)))
        return pairs
