"""SwiGLU Feed-Forward Network block (Milestone B2)."""

from __future__ import annotations

import torch
import torch.nn as nn

from neural_network.architecture.config import TransformerConfig


class SwiGLUFFN(nn.Module):
    """SwiGLU feed-forward network: ``W_down(SiLU(W_gate(x)) * W_up(x))``.

    Shapes:
        Input ``x``:  ``[B, T, D]``
        Hidden:       ``[B, T, FFN]``
        Output:       ``[B, T, D]``
    """

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.hidden_dim = cfg.hidden_dim
        self.w_gate = nn.Linear(cfg.hidden_dim, cfg.ffn_dim, bias=False)
        self.w_up = nn.Linear(cfg.hidden_dim, cfg.ffn_dim, bias=False)
        self.w_down = nn.Linear(cfg.ffn_dim, cfg.hidden_dim, bias=False)
        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Transform ``x`` of shape ``[B, T, D]`` -> ``[B, T, D]``."""
        gated = nn.functional.silu(self.w_gate(x)) * self.w_up(x)
        return self.w_down(self.dropout(gated))
