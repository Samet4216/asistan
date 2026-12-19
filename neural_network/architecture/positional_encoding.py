"""Positional encodings: Rotary Positional Embeddings (RoPE) and Sinusoidal PE (B2)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate the second half of the last dimension: ``[-x2, x1]``."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q_or_k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply precomputed RoPE ``cos``/``sin`` to ``q_or_k``.

    Shapes:
        q_or_k: ``[B, H, T, Dh]``
        cos, sin: ``[T, Dh]`` -> broadcast as ``[1, 1, T, Dh]``
    """
    cos_b = cos.unsqueeze(0).unsqueeze(1)
    sin_b = sin.unsqueeze(0).unsqueeze(1)
    return (q_or_k * cos_b) + (rotate_half(q_or_k) * sin_b)


class RotaryPositionalEmbedding(nn.Module):
    """Precomputed Rotary Positional Embeddings (Su et al., 2021)."""

    cos_cached: torch.Tensor
    sin_cached: torch.Tensor

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        if head_dim % 2 != 0:
            raise ValueError(f"RoPE requires an even head_dim, got {head_dim}.")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len

        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # [T, Dh/2]
        emb = torch.cat((freqs, freqs), dim=-1)  # [T, Dh]

        self.register_buffer("cos_cached", emb.cos(), persistent=False)
        self.register_buffer("sin_cached", emb.sin(), persistent=False)

    def forward(self, seq_len: int, *, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(cos, sin)`` slices of shape ``[seq_len, head_dim]``."""
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds configured max_seq_len {self.max_seq_len}."
            )
        return (
            self.cos_cached[:seq_len].to(dtype=dtype),
            self.sin_cached[:seq_len].to(dtype=dtype),
        )


class SinusoidalPositionalEncoding(nn.Module):
    """Classic fixed sinusoidal positional encoding ``[1, max_seq_len, D]``."""

    pe: torch.Tensor

    def __init__(self, hidden_dim: int, max_seq_len: int) -> None:
        super().__init__()
        positions = torch.arange(max_seq_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / hidden_dim)
        )
        pe = torch.zeros(max_seq_len, hidden_dim, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(positions * div_term)
        pe[:, 1::2] = torch.cos(positions * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add sinusoidal positional encoding to ``x`` of shape ``[B, T, D]``."""
        seq_len = x.shape[1]
        if seq_len > self.pe.shape[1]:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len {self.pe.shape[1]}.")
        return x + self.pe[:, :seq_len, :].to(dtype=x.dtype)
