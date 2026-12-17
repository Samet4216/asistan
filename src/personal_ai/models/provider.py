"""Abstract model provider interface and data contracts."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

MessageRole = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    """Single message in a model conversation."""

    model_config = ConfigDict(frozen=True)

    role: MessageRole
    content: str


class ModelInfo(BaseModel):
    """Descriptive metadata for a configured model backend."""

    model_config = ConfigDict(frozen=True)

    provider: str
    model_name: str
    model_version: str | None = None
    context_length: int = Field(ge=1)
    is_local: bool
    capabilities: tuple[str, ...] = ()


class ModelResponse(BaseModel):
    """Normalized response and telemetry returned by a ModelProvider."""

    model_config = ConfigDict(frozen=True)

    content: str
    provider: str
    model_name: str
    model_version: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    duration_ms: int = Field(ge=0)
    finish_reason: str | None = None


class ModelProvider(ABC):
    """Model-independent interface implemented by all inference backends."""

    @abstractmethod
    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> ModelResponse:
        """Generate a completion for ``messages``."""
        raise NotImplementedError

    @abstractmethod
    def get_model_info(self) -> ModelInfo:
        """Return static metadata describing this provider and model."""
        raise NotImplementedError

    @abstractmethod
    def is_available(self) -> bool:
        """Return True if the backing model endpoint or credentials are ready."""
        raise NotImplementedError
