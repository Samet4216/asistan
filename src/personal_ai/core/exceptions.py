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


class RepositoryError(PersonalAIError):
    """Base exception for repository import, parsing, and analysis errors."""


class RepositoryImportError(RepositoryError):
    """Raised when a local or remote repository cannot be imported safely."""


class GitOperationError(RepositoryError):
    """Raised when a Git command fails or violates safety rules."""


class FileAccessError(PersonalAIError):
    """Raised when a workspace file operation violates access policy or fails."""


class PatchApplyError(PersonalAIError):
    """Raised when model-generated edits cannot be applied deterministically."""


class ExecutionError(PersonalAIError):
    """Raised when sandboxed command execution fails."""


class CommandPolicyViolationError(ExecutionError):
    """Raised when a command violates sandbox allowlist or workspace confinement rules."""


class ExecutionTimeoutError(ExecutionError):
    """Raised when a sandboxed command exceeds its configured timeout."""


class MemoryStoreError(PersonalAIError):
    """Raised when a persistent memory operation fails or violates memory policy."""


class MemorySecurityError(MemoryStoreError):
    """Raised when a memory payload appears to contain secrets or credentials."""
