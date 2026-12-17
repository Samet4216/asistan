"""Base exception hierarchy for Personal Engineering AI."""

from __future__ import annotations


class PersonalAIError(Exception):
    """Base exception for all Personal Engineering AI domain errors."""


class ConfigurationError(PersonalAIError):
    """Raised when application or model configuration cannot be loaded or validated."""


class TaskError(PersonalAIError):
    """Base exception for task lifecycle and management errors."""


class TaskNotFoundError(TaskError):
    """Raised when a requested task ID does not exist."""


class InvalidTaskTransitionError(TaskError):
    """Raised when a task state transition violates the lifecycle state machine."""


class ModelProviderError(PersonalAIError):
    """Base exception for model provider execution errors."""


class ModelConnectionError(ModelProviderError):
    """Raised when a model provider endpoint cannot be reached."""


class ModelTimeoutError(ModelProviderError):
    """Raised when a model provider request exceeds its timeout."""


class ModelRoutingError(ModelProviderError):
    """Raised when the model router cannot select a usable provider."""
