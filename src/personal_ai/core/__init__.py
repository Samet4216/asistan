"""Core domain primitives, task management, event bus, and orchestrator."""

from personal_ai.core.event_bus import WILDCARD_EVENT, DomainEvent, EventBus
from personal_ai.core.exceptions import (
    ConfigurationError,
    GitOperationError,
    InvalidTaskTransitionError,
    ModelConnectionError,
    ModelProviderError,
    ModelRoutingError,
    ModelTimeoutError,
    PersonalAIError,
    RepositoryError,
    RepositoryImportError,
    TaskError,
    TaskNotFoundError,
)
from personal_ai.core.orchestrator import (
    DEFAULT_PROMPT_VERSION,
    Orchestrator,
    classify_task_type,
)
from personal_ai.core.task_manager import (
    TERMINAL_STATUSES,
    VALID_TRANSITIONS,
    AgentRunRecord,
    TaskEvent,
    TaskManager,
    TaskRecord,
    TaskStatus,
    TaskType,
)

__all__ = [
    "DEFAULT_PROMPT_VERSION",
    "TERMINAL_STATUSES",
    "VALID_TRANSITIONS",
    "WILDCARD_EVENT",
    "AgentRunRecord",
    "ConfigurationError",
    "DomainEvent",
    "EventBus",
    "GitOperationError",
    "InvalidTaskTransitionError",
    "ModelConnectionError",
    "ModelProviderError",
    "ModelRoutingError",
    "ModelTimeoutError",
    "Orchestrator",
    "PersonalAIError",
    "RepositoryError",
    "RepositoryImportError",
    "TaskError",
    "TaskEvent",
    "TaskManager",
    "TaskNotFoundError",
    "TaskRecord",
    "TaskStatus",
    "TaskType",
    "classify_task_type",
]
