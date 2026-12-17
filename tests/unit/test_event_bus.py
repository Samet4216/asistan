"""Unit tests for the synchronous in-process EventBus."""

from __future__ import annotations

import pytest

from personal_ai.core.event_bus import WILDCARD_EVENT, DomainEvent, EventBus


def test_event_bus_delivers_to_matching_and_wildcard_subscribers() -> None:
    """Verify specific and wildcard subscribers both receive emitted events."""
    bus = EventBus()
    specific: list[DomainEvent] = []
    wildcard: list[DomainEvent] = []

    bus.subscribe("task.created", specific.append)
    bus.subscribe(WILDCARD_EVENT, wildcard.append)

    emitted = bus.emit("task.created", {"task_id": "task_1"})
    bus.emit("task.completed", {"task_id": "task_1"})

    assert len(specific) == 1
    assert specific[0].event_id == emitted.event_id
    assert len(wildcard) == 2


def test_event_bus_unsubscribe_stops_delivery() -> None:
    """Verify unsubscribed handlers no longer receive events."""
    bus = EventBus()
    received: list[DomainEvent] = []

    bus.subscribe("task.started", received.append)
    bus.emit("task.started")
    bus.unsubscribe("task.started", received.append)
    bus.emit("task.started")

    assert len(received) == 1


def test_event_bus_isolates_handler_errors_by_default() -> None:
    """Verify a failing handler does not prevent subsequent handlers from running."""
    bus = EventBus(raise_on_handler_error=False)
    delivered: list[str] = []

    def broken_handler(_event: DomainEvent) -> None:
        raise RuntimeError("boom")

    def healthy_handler(event: DomainEvent) -> None:
        delivered.append(event.event_type)

    bus.subscribe("task.failed", broken_handler)
    bus.subscribe("task.failed", healthy_handler)

    bus.emit("task.failed")
    assert delivered == ["task.failed"]


def test_event_bus_can_propagate_handler_errors() -> None:
    """Verify raise_on_handler_error=True re-raises subscriber exceptions."""
    bus = EventBus(raise_on_handler_error=True)

    def broken_handler(_event: DomainEvent) -> None:
        raise ValueError("strict handler failure")

    bus.subscribe("task.test", broken_handler)

    with pytest.raises(ValueError, match="strict handler failure"):
        bus.emit("task.test")
