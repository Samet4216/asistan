"""Multi-Head Causal Self-Attention with RoPE and explicit masking (Milestone B2)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from neural_network.architecture.config import TransformerConfig
from neural_network.architecture.positional_encoding import RotaryPositionalEmbedding, apply_rope


class MultiHeadCausalSelfAttention(nn.Module):
    """Explicit scaled dot-product multi-head causal self-attention.

    Tensor dimensions:
        Input ``x``:        ``[B, T, D]``
        ``Q, K, V``:        ``[B, H, T, Dh]``  where ``D = H * Dh``
        Attention scores:   ``[B, H, T, T]``  masked strictly for ``j > i``
        Context output:     ``[B, T, D]``
    """

    causal_mask: torch.Tensor

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.hidden_dim = cfg.hidden_dim
        self.num_heads = cfg.num_heads
        self.head_dim = cfg.head_dim
        self.max_seq_len = cfg.max_seq_len
        self.dropout_p = cfg.dropout

        self.q_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)
        self.o_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim, bias=False)

        self.rope = RotaryPositionalEmbedding(
            head_dim=self.head_dim,
            max_seq_len=cfg.max_seq_len,
            base=cfg.rope_base,
        )

        # True on strictly upper-triangular positions (future tokens j > i).
        upper_tri = torch.triu(
            torch.ones(cfg.max_seq_len, cfg.max_seq_len, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", upper_tri, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        *,
        return_attention_weights: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run causal multi-head attention on ``x`` of shape ``[B, T, D]``."""
        if x.ndim != 3 or x.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"Expected input shape [B, T, {self.hidden_dim}], got {tuple(x.shape)}."
            )
        batch_size, seq_len, _ = x.shape
        if seq_len > self.max_seq_len:
            raise ValueError(f"Sequence length {seq_len} exceeds max_seq_len {self.max_seq_len}.")

        q = self.q_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        cos, sin = self.rope(seq_len, dtype=q.dtype)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # Scaled dot-product attention scores: [B, H, T, T]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask_slice = self.causal_mask[:seq_len, :seq_len]
        scores = scores.masked_fill(mask_slice.unsqueeze(0).unsqueeze(1), float("-inf"))

        attn_weights = nn.functional.softmax(scores, dim=-1)
        if self.dropout_p > 0.0 and self.training:
            attn_weights = nn.functional.dropout(attn_weights, p=self.dropout_p)

        # Weighted value aggregation: [B, H, T, Dh] -> [B, T, D]
        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_dim)
        out = self.o_proj(context)

        return out, (attn_weights if return_attention_weights else None)
