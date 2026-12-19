"""Sampling configuration and token sampling strategies (Milestone B5)."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class SamplingConfig:
    """Autoregressive decoding parameters."""

    max_new_tokens: int = 64
    temperature: float = 0.8
    top_k: int | None = 40
    top_p: float | None = 0.9
    repetition_penalty: float = 1.0
    stop_on_eos: bool = True
    stop_sequences: tuple[str, ...] = ()
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {self.max_new_tokens}.")
        if self.temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {self.temperature}.")
        if self.top_k is not None and self.top_k < 1:
            raise ValueError(f"top_k must be >= 1 when set, got {self.top_k}.")
        if self.top_p is not None and not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0, 1] when set, got {self.top_p}.")
        if self.repetition_penalty < 1.0:
            raise ValueError(f"repetition_penalty must be >= 1.0, got {self.repetition_penalty}.")


def apply_repetition_penalty(
    logits: Any,
    seen_token_ids: Iterable[int],
    penalty: float,
) -> Any:
    """Penalize logits for previously seen token IDs (CTRL / HuggingFace convention)."""
    if penalty == 1.0:
        return logits
    unique_ids = set(seen_token_ids)
    if not unique_ids:
        return logits

    adjusted = logits.clone()
    vocab_size = int(adjusted.shape[-1])
    for token_id in unique_ids:
        if 0 <= token_id < vocab_size:
            val = adjusted[token_id]
            adjusted[token_id] = val / penalty if float(val.item()) > 0.0 else val * penalty
    return adjusted


def apply_top_k_top_p(
    logits: Any,
    *,
    top_k: int | None = None,
    top_p: float | None = None,
) -> Any:
    """Filter a 1D logit vector ``[V]`` via top-k and/or nucleus (top-p) sampling."""
    import torch

    filtered = logits.clone()
    vocab_size = int(filtered.shape[-1])

    if top_k is not None and top_k < vocab_size:
        top_vals, _ = torch.topk(filtered, k=top_k)
        threshold = top_vals[-1]
        filtered = filtered.masked_fill(filtered < threshold, float("-inf"))

    if top_p is not None and top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(filtered, descending=True)
        sorted_probs = torch.nn.functional.softmax(sorted_logits, dim=-1)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        # Keep tokens up to and including the first token that crosses top_p.
        remove_mask = cumulative_probs > top_p
        remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False

        indices_to_remove = sorted_indices[remove_mask]
        filtered[indices_to_remove] = float("-inf")

    return filtered


def sample_next_token(
    logits: Any,
    cfg: SamplingConfig,
    *,
    seen_token_ids: Iterable[int] | None = None,
    generator: Any = None,
) -> int:
    """Select the next token ID from a 1D logit tensor ``[V]``."""
    import torch

    if logits.ndim != 1:
        raise ValueError(f"Expected 1D logits [V], got shape {tuple(logits.shape)}.")

    adjusted = logits.float()
    if seen_token_ids is not None and cfg.repetition_penalty > 1.0:
        adjusted = apply_repetition_penalty(adjusted, seen_token_ids, cfg.repetition_penalty)

    if cfg.temperature == 0.0:
        return int(torch.argmax(adjusted, dim=-1).item())

    scaled = adjusted / cfg.temperature
    filtered = apply_top_k_top_p(scaled, top_k=cfg.top_k, top_p=cfg.top_p)
    probs = torch.nn.functional.softmax(filtered, dim=-1)
    sampled = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(sampled.item())
