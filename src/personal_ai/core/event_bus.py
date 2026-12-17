"""In-process typed event bus for core lifecycle events."""

from __future__ import annotations

import uuid
from collections import defaultdict
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from personal_ai.logging import get_logger

WILDCARD_EVENT = "*"


class DomainEvent(BaseModel):
    """Immutable domain event emitted by core subsystems."""

    model_config = ConfigDict(frozen=True)

    event_id: str = Field(default_factory=lambda: f"evt_{uuid.uuid4().hex[:12]}")
    event_type: str = Field(min_length=1)
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


EventHandler = Callable[[DomainEvent], None]


class EventBus:
    """Synchronous publish-subscribe bus with optional wildcard listeners."""

    def __init__(self, *, raise_on_handler_error: bool = False) -> None:
        self._subscribers: dict[str, list[EventHandler]] = defaultdict(list)
        self._raise_on_handler_error = raise_on_handler_error
        self._logger = get_logger("core.event_bus")

    def subscribe(self, event_type: str, handler: EventHandler) -> None:
        """Register ``handler`` for ``event_type`` (or ``*`` for all events)."""
        handlers = self._subscribers[event_type]
        if handler not in handlers:
            handlers.append(handler)

    def unsubscribe(self, event_type: str, handler: EventHandler) -> None:
        """Remove ``handler`` from ``event_type`` if subscribed."""
        handlers = self._subscribers.get(event_type)
        if handlers and handler in handlers:
            handlers.remove(handler)

    def publish(self, event: DomainEvent) -> None:
        """Deliver ``event`` to matching subscribers and wildcard listeners."""
        targets: list[EventHandler] = [
            *self._subscribers.get(event.event_type, ()),
            *self._subscribers.get(WILDCARD_EVENT, ()),
        ]
        for handler in targets:
            try:
                handler(event)
            except Exception:
                self._logger.exception(
                    "Event handler raised an exception",
                    extra={
                        "context": {
                            "event_id": event.event_id,
                            "event_type": event.event_type,
                        }
                    },
                )
                if self._raise_on_handler_error:
                    raise

    def emit(
        self,
        event_type: str,
        payload: dict[str, Any] | None = None,
    ) -> DomainEvent:
        """Construct and publish a ``DomainEvent``."""
        event = DomainEvent(event_type=event_type, payload=payload or {})
        self.publish(event)
        return event
