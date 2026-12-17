"""Local model provider backed by Ollama HTTP API."""

from __future__ import annotations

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


class OllamaProvider(ModelProvider):
    """ModelProvider implementation communicating with a local Ollama server."""

    def __init__(
        self,
        *,
        model_name: str,
        base_url: str = "http://127.0.0.1:11434",
        context_length: int = 2048,
        timeout_seconds: float = 120.0,
        default_temperature: float = 0.2,
        capabilities: Sequence[str] = (),
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._model_name = model_name
        self._base_url = base_url.rstrip("/")
        self._context_length = context_length
        self._timeout_seconds = timeout_seconds
        self._default_temperature = default_temperature
        self._capabilities = tuple(capabilities)
        self._transport = transport

    def get_model_info(self) -> ModelInfo:
        """Return static metadata for this local Ollama model."""
        return ModelInfo(
            provider="ollama",
            model_name=self._model_name,
            model_version=self._model_name,
            context_length=self._context_length,
            is_local=True,
            capabilities=self._capabilities,
        )

    def _build_client(self, timeout_seconds: float) -> httpx.Client:
        timeout = httpx.Timeout(
            connect=min(10.0, timeout_seconds),
            read=timeout_seconds,
            write=min(10.0, timeout_seconds),
            pool=min(10.0, timeout_seconds),
        )
        return httpx.Client(
            base_url=self._base_url,
            timeout=timeout,
            transport=self._transport,
        )

    def is_available(self) -> bool:
        """Return True if Ollama responds on ``/api/tags`` and has this model installed."""
        try:
            with self._build_client(timeout_seconds=3.0) as client:
                response = client.get("/api/tags")
                if response.status_code != 200:
                    return False
                data = response.json()
        except (httpx.HTTPError, ValueError):
            return False

        if not isinstance(data, dict):
            return False

        raw_models = data.get("models")
        if not isinstance(raw_models, list):
            return False

        installed_names: set[str] = set()
        for entry in raw_models:
            if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                installed_names.add(entry["name"])

        return self._model_name in installed_names or (
            ":" not in self._model_name and f"{self._model_name}:latest" in installed_names
        )

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> ModelResponse:
        """Execute a non-streaming ``/api/chat`` request against Ollama."""
        if not messages:
            raise ModelProviderError("At least one ChatMessage is required for generation.")

        effective_timeout = (
            timeout_seconds if timeout_seconds is not None else self._timeout_seconds
        )
        effective_temp = temperature if temperature is not None else self._default_temperature

        options: dict[str, Any] = {
            "temperature": effective_temp,
            "num_ctx": self._context_length,
        }
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        request_body: dict[str, Any] = {
            "model": self._model_name,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "options": options,
        }

        started = time.perf_counter()
        try:
            with self._build_client(timeout_seconds=effective_timeout) as client:
                response = client.post("/api/chat", json=request_body)
        except httpx.TimeoutException as exc:
            raise ModelTimeoutError(
                f"Ollama request for '{self._model_name}' timed out after {effective_timeout}s."
            ) from exc
        except httpx.HTTPError as exc:
            raise ModelConnectionError(
                f"Failed to connect to Ollama at '{self._base_url}': {exc}"
            ) from exc

        duration_ms = int((time.perf_counter() - started) * 1000)

        if response.status_code != 200:
            raise ModelProviderError(
                f"Ollama returned HTTP {response.status_code} for '{self._model_name}': "
                f"{response.text[:300]}"
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise ModelProviderError(f"Ollama returned invalid JSON: {exc}") from exc

        if not isinstance(payload, dict):
            raise ModelProviderError("Ollama returned a non-object JSON payload.")

        message_obj = payload.get("message")
        if not isinstance(message_obj, dict) or not isinstance(message_obj.get("content"), str):
            raise ModelProviderError("Ollama response is missing 'message.content'.")

        input_tokens = payload.get("prompt_eval_count")
        output_tokens = payload.get("eval_count")
        finish_reason = payload.get("done_reason")
        returned_model = payload.get("model")

        return ModelResponse(
            content=message_obj["content"],
            provider="ollama",
            model_name=self._model_name,
            model_version=returned_model if isinstance(returned_model, str) else self._model_name,
            input_tokens=input_tokens if isinstance(input_tokens, int) else None,
            output_tokens=output_tokens if isinstance(output_tokens, int) else None,
            duration_ms=duration_ms,
            finish_reason=finish_reason if isinstance(finish_reason, str) else None,
        )
