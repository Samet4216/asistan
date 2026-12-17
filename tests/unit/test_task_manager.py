"""Unit tests for TaskManager lifecycle state machine and telemetry."""

from __future__ import annotations

import pytest

from personal_ai.core.exceptions import InvalidTaskTransitionError, TaskNotFoundError
from personal_ai.core.task_manager import (
    AgentRunRecord,
    TaskManager,
    TaskStatus,
    TaskType,
)


def test_create_task_initializes_pending_state_and_unique_ids() -> None:
    """Verify newly created tasks start PENDING with unique IDs and creation events."""
    manager = TaskManager()
    first = manager.create_task(
        "Analyze repository structure",
        task_type=TaskType.REPOSITORY_ANALYSIS,
    )
    second = manager.create_task("Write unit tests", task_type=TaskType.CODING)

    assert first.task_id != second.task_id
    assert first.status == TaskStatus.PENDING
    assert first.completed_at is None
    assert len(first.events) == 1
    assert first.events[0].event_type == "task_created"


def test_create_task_rejects_empty_description() -> None:
    """Verify blank task descriptions are rejected."""
    manager = TaskManager()
    with pytest.raises(ValueError, match="must not be empty"):
        manager.create_task("   ")


def test_full_valid_engineering_lifecycle_transitions() -> None:
    """Verify full specification lifecycle PENDING -> ... -> COMPLETED."""
    manager = TaskManager()
    task = manager.create_task("Add gradient clipping to Adam")

    manager.transition_task(task.task_id, TaskStatus.ANALYZING)
    manager.transition_task(task.task_id, TaskStatus.PLANNING)
    manager.transition_task(task.task_id, TaskStatus.AWAITING_APPROVAL)
    manager.transition_task(task.task_id, TaskStatus.EXECUTING)
    manager.transition_task(task.task_id, TaskStatus.TESTING)
    manager.transition_task(task.task_id, TaskStatus.REVISING)
    manager.transition_task(task.task_id, TaskStatus.EXECUTING)
    manager.transition_task(task.task_id, TaskStatus.TESTING)
    completed = manager.complete_task(task.task_id, result="Gradient clipping implemented.")

    assert completed.status == TaskStatus.COMPLETED
    assert completed.result == "Gradient clipping implemented."
    assert completed.completed_at is not None


def test_invalid_transition_and_terminal_state_guard() -> None:
    """Verify illegal transitions and mutations after terminal states fail loudly."""
    manager = TaskManager()
    task = manager.create_task("Check state machine")

    with pytest.raises(InvalidTaskTransitionError):
        manager.transition_task(task.task_id, TaskStatus.COMPLETED)

    manager.transition_task(task.task_id, TaskStatus.ANALYZING)
    manager.transition_task(task.task_id, TaskStatus.EXECUTING)
    manager.complete_task(task.task_id, result="Done")

    with pytest.raises(InvalidTaskTransitionError):
        manager.fail_task(task.task_id, error="Cannot fail after completion")


def test_unknown_task_id_raises_not_found() -> None:
    """Verify accessing a missing task raises TaskNotFoundError."""
    manager = TaskManager()
    with pytest.raises(TaskNotFoundError):
        manager.get_task("task_nonexistent")


def test_record_run_and_filter_tasks_by_status() -> None:
    """Verify agent run telemetry recording and status filtering."""
    manager = TaskManager()
    t1 = manager.create_task("Task one")
    t2 = manager.create_task("Task two")

    manager.transition_task(t1.task_id, TaskStatus.ANALYZING)
    manager.transition_task(t1.task_id, TaskStatus.EXECUTING)
    run = AgentRunRecord(
        task_id=t1.task_id,
        model_provider="ollama",
        model_name="qwen2.5:7b-instruct-q4_K_M",
        prompt_version="a1-v1",
        status="COMPLETED",
        input_tokens=42,
        output_tokens=18,
        duration_ms=250,
        result_summary="ok",
    )
    manager.record_run(t1.task_id, run)
    manager.complete_task(t1.task_id, result="done")
    manager.cancel_task(t2.task_id, reason="no longer needed")

    fetched = manager.get_task(t1.task_id)
    assert len(fetched.runs) == 1
    assert fetched.runs[0].input_tokens == 42

    assert [t.task_id for t in manager.list_tasks(status=TaskStatus.COMPLETED)] == [t1.task_id]
    assert [t.task_id for t in manager.list_tasks(status=TaskStatus.CANCELLED)] == [t2.task_id]


def test_get_task_returns_defensive_copy() -> None:
    """Verify mutating a returned TaskRecord does not corrupt internal state."""
    manager = TaskManager()
    task = manager.create_task("Immutable internal state")
    task.status = TaskStatus.COMPLETED

    refetched = manager.get_task(task.task_id)
    assert refetched.status == TaskStatus.PENDING
