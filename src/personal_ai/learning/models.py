"""Data contracts for Experience Collection and Learning Pipeline (Milestone A7)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from personal_ai.core.task_manager import TaskType


class ExperienceOutcome(StrEnum):
    """Execution outcome of a recorded agent task or debugging attempt."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"
    ROLLED_BACK = "rolled_back"


class ExampleQualityStatus(StrEnum):
    """Training dataset eligibility status enforced by AGENTS.md Section 8."""

    ACCEPTED = "accepted"
    DIAGNOSTIC_ONLY = "diagnostic_only"
    REJECTED = "rejected"


class ExperienceRecord(BaseModel):
    """Single task experience stored for diagnostics or curated periodic training."""

    model_config = ConfigDict(frozen=True)

    experience_id: str = Field(default_factory=lambda: f"exp_{uuid.uuid4().hex[:12]}")
    task_type: TaskType
    prompt: str = Field(min_length=1)
    response: str = Field(min_length=1)
    outcome: ExperienceOutcome
    verified_by_tests: bool = False
    quality_status: ExampleQualityStatus
    model_provider: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    project_id: str | None = None
    diagnostic_note: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class DatasetExportSummary(BaseModel):
    """Summary of an exported JSONL candidate training dataset."""

    model_config = ConfigDict(frozen=True)

    output_path: Path
    exported_count: int = Field(ge=0)
    skipped_diagnostic_count: int = Field(ge=0)
    skipped_rejected_count: int = Field(ge=0)
