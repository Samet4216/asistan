"""Pre-LN Transformer Decoder Block combining RMSNorm, Causal Attention, and SwiGLU (B2)."""

from __future__ import annotations

import torch
import torch.nn as nn

from neural_network.architecture.attention import MultiHeadCausalSelfAttention
from neural_network.architecture.config import TransformerConfig
from neural_network.architecture.embedding import RMSNorm
from neural_network.architecture.feed_forward import SwiGLUFFN


class TransformerBlock(nn.Module):
    """Single Pre-LN decoder block with residual connections.

    Shapes:
        Input ``x``:  ``[B, T, D]``
        Output:       ``[B, T, D]``
    """

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_dim, eps=cfg.norm_eps)
        self.attn = MultiHeadCausalSelfAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.hidden_dim, eps=cfg.norm_eps)
        self.ffn = SwiGLUFFN(cfg)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_attention_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Execute Pre-LN causal attention + residual, then Pre-LN SwiGLU + residual."""
        attn_out, attn_weights = self.attn(
            self.attn_norm(x),
            return_attention_weights=return_attention_weights,
        )
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, attn_weights
