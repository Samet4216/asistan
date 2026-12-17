"""External model provider for OpenAI-compatible HTTP chat completion APIs."""

from __future__ import annotations

import os
import time
from collections.abc import Sequence
from typing import Any

import httpx

from personal_ai.core.exceptions import (
    ModelConnectionError,
    ModelProviderError,
    ModelTimeoutError,
)
from personal_ai.models.provider import ChatMessage, ModelInfo, ModelProvider, ModelResponse


class OpenAICompatibleProvider(ModelProvider):
    """ModelProvider for external OpenAI-compatible ``/chat/completions`` endpoints.

    API credentials are read strictly from the configured environment variable
    at runtime and are never stored in configuration files or exposed in logs.
    """

    def __init__(
        self,
        *,
        model_name: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        context_length: int = 8192,
        timeout_seconds: float = 60.0,
        default_temperature: float = 0.2,
        capabilities: Sequence[str] = (),
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._api_key_env = api_key_env
        self._context_length = context_length
        self._timeout_seconds = timeout_seconds
        self._default_temperature = default_temperature
        self._capabilities = tuple(capabilities)
        self._transport = transport

    def __repr__(self) -> str:
        return (
            f"OpenAICompatibleProvider(model_name={self._model_name!r}, "
            f"base_url={self._base_url!r}, api_key_env={self._api_key_env!r})"
        )

    def _get_api_key(self) -> str | None:
        value = os.environ.get(self._api_key_env)
        if value is None:
            return None
        stripped = value.strip()
        return stripped or None

    def get_model_info(self) -> ModelInfo:
        """Return static metadata for this external API model."""
        return ModelInfo(
            provider="openai_compatible",
            model_name=self._model_name,
            model_version=self._model_name,
            context_length=self._context_length,
            is_local=False,
            capabilities=self._capabilities,
        )

    def is_available(self) -> bool:
        """Return True if the configured API key environment variable is populated."""
        return self._get_api_key() is not None

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> ModelResponse:
        """Execute a chat completion request against an OpenAI-compatible endpoint."""
        if not messages:
            raise ModelProviderError("At least one ChatMessage is required for generation.")

        api_key = self._get_api_key()
        if api_key is None:
            raise ModelProviderError(
                f"External provider requires environment variable '{self._api_key_env}' to be set."
            )

        effective_timeout = (
            timeout_seconds if timeout_seconds is not None else self._timeout_seconds
        )
        effective_temp = temperature if temperature is not None else self._default_temperature

        request_body: dict[str, Any] = {
            "model": self._model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": effective_temp,
        }
        if max_tokens is not None:
            request_body["max_tokens"] = max_tokens

        timeout = httpx.Timeout(
            connect=min(10.0, effective_timeout),
            read=effective_timeout,
            write=min(10.0, effective_timeout),
            pool=min(10.0, effective_timeout),
        )
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        started = time.perf_counter()
        try:
            with httpx.Client(
                base_url=self._base_url,
                timeout=timeout,
                transport=self._transport,
            ) as client:
                response = client.post("/chat/completions", json=request_body, headers=headers)
        except httpx.TimeoutException as exc:
            raise ModelTimeoutError(
                f"External API request for '{self._model_name}' timed out after "
                f"{effective_timeout}s."
            ) from exc
        except httpx.HTTPError as exc:
            raise ModelConnectionError(
                f"Failed to reach external API at '{self._base_url}': {exc}"
            ) from exc

        duration_ms = int((time.perf_counter() - started) * 1000)

        if response.status_code != 200:
            raise ModelProviderError(
                f"External API returned HTTP {response.status_code} for '{self._model_name}'."
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ModelProviderError(f"External API returned invalid JSON: {exc}") from exc

        if not isinstance(payload, dict):
            raise ModelProviderError("External API returned a non-object JSON payload.")

        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ModelProviderError("External API response is missing 'choices[0]'.")

        first_choice = choices[0]
        message_obj = first_choice.get("message")
        if not isinstance(message_obj, dict) or not isinstance(message_obj.get("content"), str):
            raise ModelProviderError(
                "External API response is missing 'choices[0].message.content'."
            )

        usage = payload.get("usage")
        input_tokens: int | None = None
        output_tokens: int | None = None
        if isinstance(usage, dict):
            raw_prompt = usage.get("prompt_tokens")
            raw_completion = usage.get("completion_tokens")
            if isinstance(raw_prompt, int):
                input_tokens = raw_prompt
            if isinstance(raw_completion, int):
                output_tokens = raw_completion

        returned_model = payload.get("model")
        finish_reason = first_choice.get("finish_reason")

        return ModelResponse(
            content=message_obj["content"],
            provider="openai_compatible",
            model_name=self._model_name,
            model_version=returned_model if isinstance(returned_model, str) else self._model_name,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            duration_ms=duration_ms,
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
        )
