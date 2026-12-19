"""Typed models for Technical Project & Activity Tracking (Milestone A8)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ProjectStatus(StrEnum):
    """Lifecycle status of a tracked engineering project."""

    ACTIVE = "active"
    PAUSED = "paused"
    ARCHIVED = "archived"


class ActivityType(StrEnum):
    """Explicit engineering activity categories (zero surveillance)."""

    PROJECT_REGISTERED = "project_registered"
    REPOSITORY_ANALYSIS = "repository_analysis"
    CODE_EDIT = "code_edit"
    TEST_RUN = "test_run"
    DEBUG_SESSION = "debug_session"
    TRAINING_RUN = "training_run"
    MEMORY_UPDATE = "memory_update"


class ProjectRecord(BaseModel):
    """Tracked engineering project snapshot."""

    model_config = ConfigDict(frozen=True)

    project_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    root_path: str = Field(min_length=1)
    status: ProjectStatus = ProjectStatus.ACTIVE
    active_branch: str | None = None
    module_count: int = Field(default=0, ge=0)
    symbol_count: int = Field(default=0, ge=0)
    last_test_status: str | None = None
    notes: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class ActivityRecord(BaseModel):
    """Chronological record of a technical engineering event."""

    model_config = ConfigDict(frozen=True)

    activity_id: str = Field(default_factory=lambda: f"act_{uuid.uuid4().hex[:12]}")
    project_id: str = Field(min_length=1)
    activity_type: ActivityType
    summary: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
