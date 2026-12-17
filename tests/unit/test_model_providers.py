"""Unit tests for OllamaProvider and OpenAICompatibleProvider."""

from __future__ import annotations

import json

import httpx
import pytest

from personal_ai.core.exceptions import (
    ModelConnectionError,
    ModelProviderError,
    ModelTimeoutError,
)
from personal_ai.models.external_provider import OpenAICompatibleProvider
from personal_ai.models.local_provider import OllamaProvider
from personal_ai.models.provider import ChatMessage


def test_ollama_provider_generate_success() -> None:
    """Verify OllamaProvider sends expected /api/chat payload and parses telemetry."""
    captured_payload: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert request.url.path == "/api/chat"
        captured_payload.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:7b-instruct-q4_K_M",
                "message": {"role": "assistant", "content": "Gradient clipping caps norm."},
                "prompt_eval_count": 30,
                "eval_count": 12,
                "done_reason": "stop",
            },
        )

    provider = OllamaProvider(
        model_name="qwen2.5:7b-instruct-q4_K_M",
        context_length=2048,
        capabilities=("coding",),
        transport=httpx.MockTransport(handler),
    )

    response = provider.generate(
        [
            ChatMessage(role="system", content="Be concise."),
            ChatMessage(role="user", content="Explain gradient clipping."),
        ],
        temperature=0.1,
        max_tokens=128,
    )

    assert captured_payload["model"] == "qwen2.5:7b-instruct-q4_K_M"
    assert captured_payload["stream"] is False
    assert captured_payload["options"] == {
        "temperature": 0.1,
        "num_ctx": 2048,
        "num_predict": 128,
    }
    assert response.content == "Gradient clipping caps norm."
    assert response.provider == "ollama"
    assert response.input_tokens == 30
    assert response.output_tokens == 12
    assert response.finish_reason == "stop"
    assert response.duration_ms >= 0


def test_ollama_provider_availability_check() -> None:
    """Verify OllamaProvider checks installed models via /api/tags."""

    def tags_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(
            200,
            json={"models": [{"name": "qwen2.5:7b-instruct-q4_K_M"}, {"name": "llama3:latest"}]},
        )

    transport = httpx.MockTransport(tags_handler)
    installed = OllamaProvider(model_name="qwen2.5:7b-instruct-q4_K_M", transport=transport)
    untagged = OllamaProvider(model_name="llama3", transport=transport)
    missing = OllamaProvider(model_name="nonexistent:7b", transport=transport)

    assert installed.is_available() is True
    assert untagged.is_available() is True
    assert missing.is_available() is False


def test_ollama_provider_maps_timeout_and_connection_errors() -> None:
    """Verify timeout, connection, and HTTP failures map to domain exceptions."""

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    def connect_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    def server_error_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal server error")

    msg = [ChatMessage(role="user", content="hello")]

    with pytest.raises(ModelTimeoutError):
        OllamaProvider(
            model_name="qwen2.5:7b",
            transport=httpx.MockTransport(timeout_handler),
        ).generate(msg)

    with pytest.raises(ModelConnectionError):
        OllamaProvider(
            model_name="qwen2.5:7b",
            transport=httpx.MockTransport(connect_handler),
        ).generate(msg)

    with pytest.raises(ModelProviderError, match="HTTP 500"):
        OllamaProvider(
            model_name="qwen2.5:7b",
            transport=httpx.MockTransport(server_error_handler),
        ).generate(msg)


def test_openai_compatible_provider_generate_and_secret_safety(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify OpenAICompatibleProvider uses env API key and never leaks it in repr/info."""
    secret_key = "sk-test-secret-key-987654321"
    monkeypatch.setenv("TEST_EXTERNAL_API_KEY", secret_key)
    captured_auth = ""

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_auth
        captured_auth = request.headers.get("authorization", "")
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o-mini-2026",
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "External answer"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 15, "completion_tokens": 6},
            },
        )

    provider = OpenAICompatibleProvider(
        model_name="gpt-4o-mini",
        base_url="https://api.example.com/v1",
        api_key_env="TEST_EXTERNAL_API_KEY",
        transport=httpx.MockTransport(handler),
    )

    assert provider.is_available() is True
    assert secret_key not in repr(provider)
    assert secret_key not in provider.get_model_info().model_dump_json()

    response = provider.generate([ChatMessage(role="user", content="Ping")])

    assert captured_auth == f"Bearer {secret_key}"
    assert response.content == "External answer"
    assert response.model_version == "gpt-4o-mini-2026"
    assert response.input_tokens == 15
    assert response.output_tokens == 6


def test_openai_compatible_provider_requires_env_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify missing API key marks provider unavailable and fails clearly on generate."""
    monkeypatch.delenv("MISSING_PROVIDER_KEY", raising=False)
    provider = OpenAICompatibleProvider(
        model_name="gpt-4o-mini",
        api_key_env="MISSING_PROVIDER_KEY",
    )

    assert provider.is_available() is False
    with pytest.raises(ModelProviderError, match="MISSING_PROVIDER_KEY"):
        provider.generate([ChatMessage(role="user", content="Hello")])
