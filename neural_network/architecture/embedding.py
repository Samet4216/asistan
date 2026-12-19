"""Token embeddings and RMSNorm normalization layer (Milestone B2)."""

from __future__ import annotations

import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """Maps token IDs ``[B, T]`` to dense representations ``[B, T, D]``."""

    def __init__(self, vocab_size: int, hidden_dim: int) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.weight = nn.Parameter(torch.empty(vocab_size, hidden_dim))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Look up embeddings for integer token IDs of shape ``[B, T]``."""
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D [B, T], got shape {tuple(input_ids.shape)}.")
        return nn.functional.embedding(input_ids, self.weight)


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization over the final dimension ``D``.

    Shapes:
        x: ``(..., D)``
        out: ``(..., D)``
    """

    def __init__(self, hidden_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize ``x`` by its root-mean-square in float32 for numerical stability."""
        if x.shape[-1] != self.hidden_dim:
            raise ValueError(f"RMSNorm expected last dim {self.hidden_dim}, got {x.shape[-1]}.")
        orig_dtype = x.dtype
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms).to(orig_dtype) * self.weight
