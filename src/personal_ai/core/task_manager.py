"""Task lifecycle state machine, event history, and run telemetry."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from personal_ai.core.exceptions import InvalidTaskTransitionError, TaskNotFoundError


class TaskStatus(StrEnum):
    """Canonical task lifecycle states defined in TECHNICAL_SPECIFICATION.md."""

    PENDING = "PENDING"
    ANALYZING = "ANALYZING"
    PLANNING = "PLANNING"
    EXECUTING = "EXECUTING"
    TESTING = "TESTING"
    REVISING = "REVISING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"


class TaskType(StrEnum):
    """Supported high-level engineering task categories for routing."""

    GENERAL = "general"
    CODING = "coding"
    REPOSITORY_ANALYSIS = "repository_analysis"
    MATHEMATICAL_REASONING = "mathematical_reasoning"
    DEBUGGING = "debugging"


TERMINAL_STATUSES: frozenset[TaskStatus] = frozenset(
    {
        TaskStatus.COMPLETED,
        TaskStatus.FAILED,
        TaskStatus.CANCELLED,
    }
)

VALID_TRANSITIONS: dict[TaskStatus, frozenset[TaskStatus]] = {
    TaskStatus.PENDING: frozenset({TaskStatus.ANALYZING, TaskStatus.CANCELLED, TaskStatus.FAILED}),
    TaskStatus.ANALYZING: frozenset(
        {
            TaskStatus.PLANNING,
            TaskStatus.EXECUTING,
            TaskStatus.AWAITING_APPROVAL,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        }
    ),
    TaskStatus.PLANNING: frozenset(
        {
            TaskStatus.EXECUTING,
            TaskStatus.AWAITING_APPROVAL,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        }
    ),
    TaskStatus.AWAITING_APPROVAL: frozenset(
        {
            TaskStatus.PLANNING,
            TaskStatus.EXECUTING,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        }
    ),
    TaskStatus.EXECUTING: frozenset(
        {
            TaskStatus.TESTING,
            TaskStatus.COMPLETED,
            TaskStatus.AWAITING_APPROVAL,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        }
    ),
    TaskStatus.TESTING: frozenset(
        {
            TaskStatus.REVISING,
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        }
    ),
    TaskStatus.REVISING: frozenset(
        {
            TaskStatus.EXECUTING,
            TaskStatus.TESTING,
            TaskStatus.AWAITING_APPROVAL,
            TaskStatus.FAILED,
            TaskStatus.CANCELLED,
        }
    ),
    TaskStatus.COMPLETED: frozenset(),
    TaskStatus.FAILED: frozenset(),
    TaskStatus.CANCELLED: frozenset(),
}


class TaskEvent(BaseModel):
    """Single chronological event recorded against a task."""

    event_id: str = Field(default_factory=lambda: f"tevt_{uuid.uuid4().hex[:12]}")
    task_id: str
    event_type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AgentRunRecord(BaseModel):
    """Execution telemetry recorded for each model/agent invocation."""

    run_id: str = Field(default_factory=lambda: f"run_{uuid.uuid4().hex[:12]}")
    task_id: str
    model_provider: str
    model_name: str
    model_version: str | None = None
    prompt_version: str
    status: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    duration_ms: int
    result_summary: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class TaskRecord(BaseModel):
    """Complete state and history of a managed task."""

    task_id: str = Field(default_factory=lambda: f"task_{uuid.uuid4().hex[:12]}")
    title: str
    description: str
    task_type: TaskType = TaskType.GENERAL
    status: TaskStatus = TaskStatus.PENDING
    priority: int = 0
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None
    result: str | None = None
    error: str | None = None
    events: list[TaskEvent] = Field(default_factory=list)
    runs: list[AgentRunRecord] = Field(default_factory=list)


class TaskManager:
    """In-memory manager enforcing valid task transitions and audit history."""

    def __init__(self) -> None:
        self._tasks: dict[str, TaskRecord] = {}

    def _get_mutable(self, task_id: str) -> TaskRecord:
        task = self._tasks.get(task_id)
        if task is None:
            raise TaskNotFoundError(f"Task '{task_id}' does not exist.")
        return task

    def create_task(
        self,
        description: str,
        *,
        title: str | None = None,
        task_type: TaskType = TaskType.GENERAL,
        priority: int = 0,
    ) -> TaskRecord:
        """Create a new task in PENDING state with an initial creation event."""
        cleaned_description = description.strip()
        if not cleaned_description:
            raise ValueError("Task description must not be empty.")

        resolved_title = (title or cleaned_description.splitlines()[0][:80]).strip()
        task = TaskRecord(
            title=resolved_title,
            description=cleaned_description,
            task_type=task_type,
            status=TaskStatus.PENDING,
            priority=priority,
        )
        task.events.append(
            TaskEvent(
                task_id=task.task_id,
                event_type="task_created",
                payload={"task_type": task_type.value, "priority": priority},
            )
        )
        self._tasks[task.task_id] = task
        return task.model_copy(deep=True)

    def get_task(self, task_id: str) -> TaskRecord:
        """Return a defensive copy of a task record."""
        return self._get_mutable(task_id).model_copy(deep=True)

    def list_tasks(self, *, status: TaskStatus | None = None) -> list[TaskRecord]:
        """List tasks optionally filtered by status."""
        tasks = list(self._tasks.values())
        if status is not None:
            tasks = [task for task in tasks if task.status == status]
        return [task.model_copy(deep=True) for task in tasks]

    def set_task_type(self, task_id: str, task_type: TaskType) -> TaskRecord:
        """Update the classified task type and record an event."""
        task = self._get_mutable(task_id)
        previous = task.task_type
        task.task_type = task_type
        task.events.append(
            TaskEvent(
                task_id=task.task_id,
                event_type="task_classified",
                payload={"previous": previous.value, "task_type": task_type.value},
            )
        )
        return task.model_copy(deep=True)

    def transition_task(
        self,
        task_id: str,
        new_status: TaskStatus,
        *,
        reason: str | None = None,
        payload: dict[str, Any] | None = None,
    ) -> TaskRecord:
        """Transition a task to ``new_status`` if allowed by the state machine."""
        task = self._get_mutable(task_id)
        allowed = VALID_TRANSITIONS[task.status]
        if new_status not in allowed:
            raise InvalidTaskTransitionError(
                f"Cannot transition task '{task_id}' "
                f"from {task.status.value} to {new_status.value}."
            )

        previous = task.status
        task.status = new_status
        if new_status in TERMINAL_STATUSES:
            task.completed_at = datetime.now(UTC)

        event_payload: dict[str, Any] = {
            "from_status": previous.value,
            "to_status": new_status.value,
        }
        if reason:
            event_payload["reason"] = reason
        if payload:
            event_payload.update(payload)

        task.events.append(
            TaskEvent(
                task_id=task.task_id,
                event_type="status_changed",
                payload=event_payload,
            )
        )
        return task.model_copy(deep=True)

    def record_event(
        self,
        task_id: str,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> TaskEvent:
        """Attach a custom chronological event to a task."""
        task = self._get_mutable(task_id)
        event = TaskEvent(
            task_id=task.task_id,
            event_type=event_type,
            payload=payload or {},
        )
        task.events.append(event)
        return event.model_copy(deep=True)

    def record_run(self, task_id: str, run: AgentRunRecord) -> AgentRunRecord:
        """Record model/agent execution metrics for a task."""
        task = self._get_mutable(task_id)
        if run.task_id != task_id:
            raise ValueError(
                f"AgentRunRecord.task_id '{run.task_id}' does not match target task '{task_id}'."
            )
        task.runs.append(run)
        task.events.append(
            TaskEvent(
                task_id=task.task_id,
                event_type="agent_run_recorded",
                payload={
                    "run_id": run.run_id,
                    "model_provider": run.model_provider,
                    "model_name": run.model_name,
                    "prompt_version": run.prompt_version,
                    "status": run.status,
                    "duration_ms": run.duration_ms,
                },
            )
        )
        return run.model_copy(deep=True)

    def complete_task(self, task_id: str, result: str) -> TaskRecord:
        """Mark a task as COMPLETED with its final output."""
        task = self._get_mutable(task_id)
        self.transition_task(task_id, TaskStatus.COMPLETED, reason="Task succeeded")
        task.result = result
        return task.model_copy(deep=True)

    def fail_task(self, task_id: str, error: str) -> TaskRecord:
        """Mark a task as FAILED with an explicit error description."""
        task = self._get_mutable(task_id)
        self.transition_task(task_id, TaskStatus.FAILED, reason=error)
        task.error = error
        return task.model_copy(deep=True)

    def cancel_task(self, task_id: str, reason: str | None = None) -> TaskRecord:
        """Mark a task as CANCELLED."""
        return self.transition_task(
            task_id,
            TaskStatus.CANCELLED,
            reason=reason or "Cancelled by caller",
        )
