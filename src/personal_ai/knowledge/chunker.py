"""Document text extraction and overlap-preserving chunking (Milestone A10)."""

from __future__ import annotations

from pathlib import Path

from personal_ai.core.exceptions import PersonalAIError


class KnowledgeError(PersonalAIError):
    """Raised when document extraction or knowledge indexing fails."""


def extract_text_from_file(path: Path) -> str:
    """Extract UTF-8 text from Markdown/TXT/code files, or PDF when ``pypdf`` is installed."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        try:
            import pypdf  # type: ignore[import-not-found]
        except ImportError as exc:
            raise KnowledgeError(
                f"Cannot extract PDF '{path.name}': optional dependency 'pypdf' is not installed "
                "(install with `pip install pypdf`)."
            ) from exc

        reader = pypdf.PdfReader(str(path))
        pages: list[str] = []
        for page in reader.pages:
            extracted = page.extract_text() or ""
            if extracted.strip():
                pages.append(extracted.strip())
        return "\n\n".join(pages)

    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise KnowledgeError(f"File '{path}' is not valid UTF-8 text.") from exc
    except OSError as exc:
        raise KnowledgeError(f"Unable to read file '{path}': {exc}") from exc


def chunk_text(
    text: str,
    *,
    chunk_chars: int = 1200,
    overlap_chars: int = 150,
) -> list[str]:
    """Split text into overlapping chunks preferring paragraph/newline boundaries."""
    if chunk_chars < 100:
        raise ValueError(f"chunk_chars must be >= 100, got {chunk_chars}.")
    if overlap_chars < 0 or overlap_chars >= chunk_chars:
        raise ValueError(f"overlap_chars ({overlap_chars}) must be in [0, {chunk_chars}).")

    normalized = text.replace("\r\n", "\n").strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_chars:
        return [normalized]

    chunks: list[str] = []
    start = 0
    total = len(normalized)

    while start < total:
        end = min(start + chunk_chars, total)
        if end < total:
            # Try to break cleanly on a paragraph or line boundary in the last 30% of the window.
            search_from = start + int(chunk_chars * 0.7)
            split_pos = normalized.rfind("\n\n", search_from, end)
            if split_pos == -1:
                split_pos = normalized.rfind("\n", search_from, end)
            if split_pos == -1:
                split_pos = normalized.rfind(" ", search_from, end)
            if split_pos > start:
                end = split_pos

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total:
            break
        start = max(end - overlap_chars, start + 1)

    return chunks
