"""Typed data contracts for the 4-category Memory System (Milestone A6)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class MemoryCategory(StrEnum):
    """Canonical four memory categories defined in AGENTS.md Section 7."""

    IDENTITY = "identity"
    PROJECT = "project"
    EPISODIC = "episodic"
    SKILL = "skill"


class VerificationStatus(StrEnum):
    """Epistemic status distinguishing verified facts from inferences."""

    VERIFIED = "verified"
    OBSERVED = "observed"
    INFERRED = "inferred"
    UNTESTED = "untested"


class MemoryRecord(BaseModel):
    """Single structured long-term memory entry with provenance and verification metadata."""

    model_config = ConfigDict(frozen=True)

    memory_id: str = Field(default_factory=lambda: f"mem_{uuid.uuid4().hex[:12]}")
    category: MemoryCategory
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1)
    source: str = Field(min_length=1)
    confidence: float = Field(default=0.8, ge=0.0, le=1.0)
    verification_status: VerificationStatus = VerificationStatus.OBSERVED
    project_id: str | None = None
    topic_key: str | None = None
    tags: tuple[str, ...] = ()
    is_outdated: bool = False
    contradicts_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class MemoryWriteResult(BaseModel):
    """Outcome of a memory write indicating deduplication or contradiction detection."""

    model_config = ConfigDict(frozen=True)

    record: MemoryRecord
    created: bool
    duplicate_of: str | None = None
    contradicts_id: str | None = None
