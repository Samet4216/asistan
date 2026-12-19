"""Configuration and parameter/memory estimation for Decoder-Only Transformer (B2/B3)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TransformerConfig:
    """Hyperparameters for our from-scratch causal decoder-only Transformer.

    Default sizing (~1.8M parameters) is intentionally small for rapid local
    verification on RTX 4050 (6 GB VRAM) before scaling up.
    """

    vocab_size: int = 1024
    hidden_dim: int = 256
    num_layers: int = 4
    num_heads: int = 4
    ffn_dim: int = 684  # ~8/3 * hidden_dim for SwiGLU
    max_seq_len: int = 256
    dropout: float = 0.0
    norm_eps: float = 1e-6
    rope_base: float = 10000.0
    tie_word_embeddings: bool = True
    pad_token_id: int = 0

    def __post_init__(self) -> None:
        if self.vocab_size < 2:
            raise ValueError(f"vocab_size must be >= 2, got {self.vocab_size}.")
        if self.hidden_dim < 4:
            raise ValueError(f"hidden_dim must be >= 4, got {self.hidden_dim}.")
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}.")
        if self.num_heads < 1 or self.hidden_dim % self.num_heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by num_heads ({self.num_heads})."
            )
        if (self.hidden_dim // self.num_heads) % 2 != 0:
            raise ValueError(
                f"head_dim ({self.hidden_dim // self.num_heads}) must be even for RoPE."
            )
        if self.ffn_dim < 1:
            raise ValueError(f"ffn_dim must be >= 1, got {self.ffn_dim}.")
        if self.max_seq_len < 2:
            raise ValueError(f"max_seq_len must be >= 2, got {self.max_seq_len}.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}.")

    @property
    def head_dim(self) -> int:
        """Per-head projection dimension ``D / H``."""
        return self.hidden_dim // self.num_heads

    def estimate_parameter_count(self) -> int:
        """Calculate exact analytical parameter count for this configuration."""
        embed_params = self.vocab_size * self.hidden_dim
        attn_params = 4 * self.hidden_dim * self.hidden_dim
        ffn_params = 3 * self.hidden_dim * self.ffn_dim
        norm_params = 2 * self.hidden_dim
        per_layer = attn_params + ffn_params + norm_params
        total = embed_params + (self.num_layers * per_layer) + self.hidden_dim
        if not self.tie_word_embeddings:
            total += embed_params
        return total

    def estimate_training_vram_mb(self, *, bytes_per_param: int = 16) -> float:
        """Rough lower-bound VRAM estimate (weights + grads + AdamW states)."""
        return (self.estimate_parameter_count() * bytes_per_param) / (1024.0**2)
