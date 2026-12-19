"""Experimental ModelProvider wrapping our from-scratch Transformer (Milestone B6)."""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from personal_ai.core.exceptions import ModelProviderError
from personal_ai.models.provider import ChatMessage, ModelInfo, ModelProvider, ModelResponse


def format_chat_prompt(messages: Sequence[ChatMessage]) -> str:
    """Serialize structured chat messages into a deterministic role-tagged prompt."""
    lines: list[str] = []
    for msg in messages:
        role_tag = msg.role.upper()
        lines.append(f"{role_tag}: {msg.content.strip()}")
    lines.append("ASSISTANT:")
    return "\n".join(lines)


class CustomTransformerProvider(ModelProvider):
    """Local inference provider backed by ``neural_network.inference.TextGenerator``.

    PyTorch and checkpoint weights are loaded lazily so Track A can run without
    requiring ``torch`` in environments where the custom Transformer is unused.
    """

    def __init__(
        self,
        *,
        model_name: str,
        checkpoint_path: Path | str | None = None,
        tokenizer_path: Path | str | None = None,
        context_length: int = 256,
        default_temperature: float = 0.2,
        default_max_tokens: int = 64,
        top_k: int | None = 40,
        top_p: float | None = 0.9,
        repetition_penalty: float = 1.0,
        device: str = "auto",
        model_version: str | None = "experimental-v1",
        capabilities: tuple[str, ...] = ("experimental", "routing"),
        generator: Any | None = None,
    ) -> None:
        if generator is None and (checkpoint_path is None or tokenizer_path is None):
            raise ValueError(
                "CustomTransformerProvider requires either an injected 'generator' "
                "or both 'checkpoint_path' and 'tokenizer_path'."
            )

        self._model_name = model_name
        self._checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else None
        self._tokenizer_path = Path(tokenizer_path) if tokenizer_path is not None else None
        self._context_length = context_length
        self._default_temperature = default_temperature
        self._default_max_tokens = default_max_tokens
        self._top_k = top_k
        self._top_p = top_p
        self._repetition_penalty = repetition_penalty
        self._device = device
        self._model_version = model_version
        self._capabilities = capabilities
        self._generator: Any | None = generator

    def _torch_installed(self) -> bool:
        return importlib.util.find_spec("torch") is not None

    def _ensure_generator(self) -> Any:
        if self._generator is not None:
            return self._generator

        if not self._torch_installed():
            raise ModelProviderError(
                "CustomTransformerProvider requires PyTorch ('torch'), "
                "which is not installed in the current Python environment."
            )

        assert self._checkpoint_path is not None
        assert self._tokenizer_path is not None
        if not self._checkpoint_path.exists():
            raise ModelProviderError(
                f"Custom Transformer checkpoint not found: '{self._checkpoint_path}'"
            )
        if not self._tokenizer_path.exists():
            raise ModelProviderError(
                f"Custom Transformer tokenizer not found: '{self._tokenizer_path}'"
            )

        try:
            from neural_network.inference.generator import TextGenerator

            self._generator = TextGenerator.from_checkpoint(
                self._checkpoint_path,
                self._tokenizer_path,
                device=self._device,
            )
        except Exception as exc:
            raise ModelProviderError(
                f"Failed to load custom Transformer checkpoint '{self._checkpoint_path}': {exc}"
            ) from exc

        return self._generator

    def get_model_info(self) -> ModelInfo:
        return ModelInfo(
            provider="custom_transformer",
            model_name=self._model_name,
            model_version=self._model_version,
            context_length=self._context_length,
            is_local=True,
            capabilities=self._capabilities,
        )

    def is_available(self) -> bool:
        if self._generator is not None:
            return True
        if not self._torch_installed():
            return False
        if self._checkpoint_path is None or self._tokenizer_path is None:
            return False
        return self._checkpoint_path.exists() and self._tokenizer_path.exists()

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> ModelResponse:
        del timeout_seconds  # Local in-process generation; bounded by max_new_tokens.
        if not messages:
            raise ModelProviderError("CustomTransformerProvider requires at least one message.")

        generator = self._ensure_generator()
        prompt = format_chat_prompt(messages)
        effective_temp = self._default_temperature if temperature is None else temperature
        effective_max_tokens = self._default_max_tokens if max_tokens is None else max_tokens

        try:
            from neural_network.inference.sampler import SamplingConfig

            sampling = SamplingConfig(
                max_new_tokens=effective_max_tokens,
                temperature=effective_temp,
                top_k=self._top_k,
                top_p=self._top_p,
                repetition_penalty=self._repetition_penalty,
                stop_on_eos=True,
            )
            result = generator.generate(prompt, cfg=sampling)
        except Exception as exc:
            raise ModelProviderError(
                f"CustomTransformerProvider generation failed for '{self._model_name}': {exc}"
            ) from exc

        return ModelResponse(
            content=str(result.text),
            provider="custom_transformer",
            model_name=self._model_name,
            model_version=self._model_version,
            input_tokens=int(result.prompt_tokens),
            output_tokens=int(result.generated_tokens),
            duration_ms=max(0, round(float(result.latency_ms))),
            finish_reason=str(result.stopped_by),
        )
