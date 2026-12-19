"""Unit tests for Milestone A10 KnowledgeBase (SQLite FTS5 BM25 retrieval)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from personal_ai.core.orchestrator import Orchestrator
from personal_ai.core.task_manager import TaskType
from personal_ai.interface.chat import ChatSession
from personal_ai.knowledge import KnowledgeBase, chunk_text
from personal_ai.memory import SQLiteMemoryStore
from personal_ai.models.provider import ChatMessage, ModelInfo, ModelProvider, ModelResponse
from personal_ai.models.router import ModelRouter
from personal_ai.tracking import ProjectTracker


class _CaptureProvider(ModelProvider):
    def __init__(self) -> None:
        self.last_prompt: str = ""

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> ModelResponse:
        del temperature, max_tokens, timeout_seconds
        self.last_prompt = messages[-1].content
        return ModelResponse(
            content="Grounded answer.",
            provider="mock",
            model_name="mock-rag",
            input_tokens=30,
            output_tokens=4,
            duration_ms=2,
            finish_reason="stop",
        )

    def get_model_info(self) -> ModelInfo:
        return ModelInfo(
            provider="mock",
            model_name="mock-rag",
            context_length=2048,
            is_local=True,
            capabilities=("general",),
        )

    def is_available(self) -> bool:
        return True


def test_chunk_text_splits_with_overlap_and_validates_bounds() -> None:
    text = ("Birinci paragraf Kalman filtresi denklemlerini açıklar.\n\n" * 12).strip()
    chunks = chunk_text(text, chunk_chars=200, overlap_chars=40)
    assert len(chunks) >= 3
    assert all(len(c) <= 210 for c in chunks)

    with pytest.raises(ValueError, match="chunk_chars"):
        chunk_text("short", chunk_chars=50)
    with pytest.raises(ValueError, match="overlap_chars"):
        chunk_text("short", chunk_chars=200, overlap_chars=200)


def test_knowledge_base_ingests_turkish_skips_secrets_and_skips_unchanged(
    tmp_path: Path,
) -> None:
    docs_dir = tmp_path / "articles"
    docs_dir.mkdir()
    (docs_dir / "kalman.md").write_text(
        "# Kalman Filtresi\n\n"
        "Kalman filtresi durum kestirimi için kovaryans matrisini günceller.\n",
        encoding="utf-8",
    )
    (docs_dir / "rope.md").write_text(
        "# RoPE Pozisyon Kodlaması\n\n"
        "Rotary Positional Embedding sorgu ve anahtar vektörlerini döndürür.\n",
        encoding="utf-8",
    )
    # Secret file must be skipped automatically
    (docs_dir / ".env").write_text("OPENAI_API_KEY=sk-secret1234567890\n", encoding="utf-8")

    kb = KnowledgeBase(tmp_path / "knowledge.sqlite3")
    first = kb.ingest([docs_dir], extensions=(".md", ".env"))
    assert first.files_scanned == 2
    assert first.files_indexed == 2
    assert first.files_skipped_unchanged == 0
    assert first.chunks_written == 2
    assert kb.stats() == {"documents": 2, "chunks": 2}

    # Second run skips unchanged files
    second = kb.ingest([docs_dir], extensions=(".md", ".env"))
    assert second.files_indexed == 0
    assert second.files_skipped_unchanged == 2

    # Turkish BM25 search with punctuation must work safely
    hits = kb.search("Kalman filtresi kovaryans matrisi nedir?", top_k=3)
    assert len(hits) >= 1
    assert hits[0].title == "kalman.md"
    assert "kovaryans" in hits[0].content


def test_knowledge_base_reindexes_modified_file_and_integrates_with_chat(
    tmp_path: Path,
) -> None:
    note = tmp_path / "uav_notes.md"
    note.write_text("İHA uçuş kontrolünde PID katsayıları önemlidir.\n", encoding="utf-8")

    kb = KnowledgeBase(tmp_path / "knowledge.sqlite3")
    kb.ingest([note])
    assert kb.search("PID")[0].title == "uav_notes.md"

    # Modify file -> must reindex and replace old chunk
    note.write_text("İHA uçuş kontrolünde LQR ve Kalman kestirimi kullanılır.\n", encoding="utf-8")
    report = kb.ingest([note])
    assert report.files_indexed == 1
    assert kb.search("PID") == []
    assert len(kb.search("LQR")) == 1

    # ChatSession /kb and automatic excerpt injection
    provider = _CaptureProvider()
    router = ModelRouter(
        providers={"m": provider},
        default_model="m",
        routing={TaskType.GENERAL: "m"},
    )
    session = ChatSession(
        orchestrator=Orchestrator(model_router=router),
        memory_store=SQLiteMemoryStore(tmp_path / "mem.sqlite3"),
        project_tracker=ProjectTracker(tmp_path / "trk.sqlite3"),
        knowledge_base=kb,
    )

    assert "uav_notes.md" in session.handle_input("/kb LQR").output
    session.handle_input("LQR kestirimi hakkında bilgi ver")
    assert "uav_notes.md" in provider.last_prompt
    assert "Kalman kestirimi" in provider.last_prompt
