"""Local FTS5 knowledge ingestion and BM25 retrieval package (Milestone A10)."""

from personal_ai.knowledge.chunker import KnowledgeError, chunk_text, extract_text_from_file
from personal_ai.knowledge.models import DocumentChunk, IngestReport, RetrievalHit
from personal_ai.knowledge.store import KnowledgeBase

__all__ = [
    "DocumentChunk",
    "IngestReport",
    "KnowledgeBase",
    "KnowledgeError",
    "RetrievalHit",
    "chunk_text",
    "extract_text_from_file",
]
