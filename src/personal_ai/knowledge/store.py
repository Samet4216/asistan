"""SQLite FTS5 BM25 Knowledge Base for local documents and research papers (A10)."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from personal_ai.knowledge.chunker import KnowledgeError, chunk_text, extract_text_from_file
from personal_ai.knowledge.models import IngestReport, RetrievalHit
from personal_ai.repository.analyzer import is_secret_file

_IGNORED_DIRS = frozenset(
    {".git", ".venv", "__pycache__", ".mypy_cache", ".ruff_cache", "node_modules"}
)
_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    source_path TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    sha256 TEXT NOT NULL,
    chunk_count INTEGER NOT NULL,
    indexed_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    source_path TEXT NOT NULL,
    title TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    FOREIGN KEY (source_path) REFERENCES documents(source_path) ON DELETE CASCADE
);

CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    title,
    content,
    tokenize='unicode61'
);
"""


def _build_safe_fts_query(raw_query: str) -> str:
    """Convert arbitrary user text (including Turkish) into a safe FTS5 OR-query."""
    terms = [tok.lower() for tok in _TOKEN_RE.findall(raw_query) if len(tok) >= 2]
    if not terms:
        return ""
    unique_terms = list(dict.fromkeys(terms))[:16]
    return " OR ".join(f'"{term}"' for term in unique_terms)


class KnowledgeBase:
    """Incremental SQLite FTS5 knowledge base with BM25 ranking and source citations."""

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
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def ingest(
        self,
        paths: Sequence[Path | str],
        *,
        extensions: tuple[str, ...] = (".md", ".txt", ".py", ".pdf"),
        chunk_chars: int = 1200,
        overlap_chars: int = 150,
        max_file_bytes: int = 5_000_000,
    ) -> IngestReport:
        """Index real files or directories incrementally, skipping secrets and unchanged files."""
        ext_set = {ext.lower() for ext in extensions}
        candidates: list[Path] = []

        for raw in paths:
            root = Path(raw).resolve()
            if not root.exists():
                raise KnowledgeError(f"Ingestion path does not exist: '{root}'")
            if root.is_file():
                candidates.append(root)
            else:
                candidates.extend(sorted(p for p in root.rglob("*") if p.is_file()))

        files_scanned = 0
        files_indexed = 0
        files_skipped_unchanged = 0
        chunks_written = 0
        skipped_errors: list[str] = []

        with self._connect() as conn:
            for file_path in candidates:
                if any(part in _IGNORED_DIRS for part in file_path.parts):
                    continue
                if is_secret_file(file_path):
                    continue
                if file_path.suffix.lower() not in ext_set:
                    continue
                if file_path.stat().st_size > max_file_bytes:
                    skipped_errors.append(f"{file_path.name}: exceeds max_file_bytes")
                    continue

                files_scanned += 1
                source_key = str(file_path)
                digest = hashlib.sha256(file_path.read_bytes()).hexdigest()

                existing = conn.execute(
                    "SELECT sha256 FROM documents WHERE source_path = ?",
                    (source_key,),
                ).fetchone()
                if existing is not None and str(existing["sha256"]) == digest:
                    files_skipped_unchanged += 1
                    continue

                try:
                    raw_text = extract_text_from_file(file_path)
                except KnowledgeError as exc:
                    skipped_errors.append(str(exc))
                    continue

                pieces = chunk_text(
                    raw_text,
                    chunk_chars=chunk_chars,
                    overlap_chars=overlap_chars,
                )
                if not pieces:
                    continue

                # Remove any stale chunks for this document before inserting new ones.
                old_ids = [
                    str(r["chunk_id"])
                    for r in conn.execute(
                        "SELECT chunk_id FROM chunks WHERE source_path = ?",
                        (source_key,),
                    ).fetchall()
                ]
                for cid in old_ids:
                    conn.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (cid,))
                conn.execute("DELETE FROM chunks WHERE source_path = ?", (source_key,))

                now_iso = datetime.now(UTC).isoformat()
                title = file_path.name
                conn.execute(
                    """
                    INSERT INTO documents (source_path, title, sha256, chunk_count, indexed_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(source_path) DO UPDATE SET
                        title = excluded.title,
                        sha256 = excluded.sha256,
                        chunk_count = excluded.chunk_count,
                        indexed_at = excluded.indexed_at
                    """,
                    (source_key, title, digest, len(pieces), now_iso),
                )

                path_hash = hashlib.sha256(source_key.encode("utf-8")).hexdigest()[:12]
                for idx, piece in enumerate(pieces):
                    chunk_id = f"chk_{path_hash}_{idx}"
                    conn.execute(
                        """
                        INSERT INTO chunks (chunk_id, source_path, title, chunk_index, content)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (chunk_id, source_key, title, idx, piece),
                    )
                    conn.execute(
                        "INSERT INTO chunks_fts (chunk_id, title, content) VALUES (?, ?, ?)",
                        (chunk_id, title, piece),
                    )
                    chunks_written += 1

                files_indexed += 1

        return IngestReport(
            files_scanned=files_scanned,
            files_indexed=files_indexed,
            files_skipped_unchanged=files_skipped_unchanged,
            chunks_written=chunks_written,
            skipped_errors=tuple(skipped_errors),
        )

    def search(self, query: str, *, top_k: int = 5) -> list[RetrievalHit]:
        """Retrieve top-k matching document chunks ranked by SQLite FTS5 BM25."""
        fts_query = _build_safe_fts_query(query)
        if not fts_query:
            return []

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.chunk_id,
                    c.source_path,
                    c.title,
                    c.chunk_index,
                    c.content,
                    bm25(chunks_fts) AS rank_score
                FROM chunks_fts
                JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
                WHERE chunks_fts MATCH ?
                ORDER BY rank_score ASC
                LIMIT ?
                """,
                (fts_query, max(1, top_k)),
            ).fetchall()

        return [
            RetrievalHit(
                chunk_id=str(row["chunk_id"]),
                source_path=str(row["source_path"]),
                title=str(row["title"]),
                chunk_index=int(row["chunk_index"]),
                content=str(row["content"]),
                score=float(row["rank_score"]),
            )
            for row in rows
        ]

    def stats(self) -> dict[str, int]:
        """Return counts of indexed documents and chunks."""
        with self._connect() as conn:
            doc_row = conn.execute("SELECT COUNT(*) AS cnt FROM documents").fetchone()
            chk_row = conn.execute("SELECT COUNT(*) AS cnt FROM chunks").fetchone()
        return {
            "documents": int(doc_row["cnt"]) if doc_row is not None else 0,
            "chunks": int(chk_row["cnt"]) if chk_row is not None else 0,
        }
