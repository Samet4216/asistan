"""Typed models for Local Document Knowledge Ingestion & Retrieval (Milestone A10)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class DocumentChunk(BaseModel):
    """Single indexed text chunk belonging to a real local document."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str = Field(min_length=1)
    source_path: str = Field(min_length=1)
    title: str = Field(min_length=1)
    chunk_index: int = Field(ge=0)
    content: str = Field(min_length=1)
    char_count: int = Field(ge=1)


class RetrievalHit(BaseModel):
    """Single BM25-ranked knowledge retrieval result with source citation."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    source_path: str
    title: str
    chunk_index: int = Field(ge=0)
    content: str
    score: float


class IngestReport(BaseModel):
    """Summary of a local document ingestion pass."""

    model_config = ConfigDict(frozen=True)

    files_scanned: int = Field(ge=0)
    files_indexed: int = Field(ge=0)
    files_skipped_unchanged: int = Field(ge=0)
    chunks_written: int = Field(ge=0)
    skipped_errors: tuple[str, ...] = ()
