"""Model provider interfaces, implementations, and router."""

from personal_ai.models.custom_provider import CustomTransformerProvider
from personal_ai.models.external_provider import OpenAICompatibleProvider
from personal_ai.models.local_provider import OllamaProvider
from personal_ai.models.provider import ChatMessage, ModelInfo, ModelProvider, ModelResponse
from personal_ai.models.router import (
    ModelProfileConfig,
    ModelRouter,
    ModelsConfig,
    load_models_config,
)

__all__ = [
    "ChatMessage",
    "CustomTransformerProvider",
    "ModelInfo",
    "ModelProfileConfig",
    "ModelProvider",
    "ModelResponse",
    "ModelRouter",
    "ModelsConfig",
    "OllamaProvider",
    "OpenAICompatibleProvider",
    "load_models_config",
]
