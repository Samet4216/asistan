"""From-scratch Decoder-Only Transformer architecture package (Milestones B2 & B3)."""

from neural_network.architecture.attention import MultiHeadCausalSelfAttention
from neural_network.architecture.config import TransformerConfig
from neural_network.architecture.decoder import DecoderOnlyTransformer
from neural_network.architecture.embedding import RMSNorm, TokenEmbedding
from neural_network.architecture.feed_forward import SwiGLUFFN
from neural_network.architecture.positional_encoding import (
    RotaryPositionalEmbedding,
    SinusoidalPositionalEncoding,
    apply_rope,
    rotate_half,
)
from neural_network.architecture.transformer_block import TransformerBlock

__all__ = [
    "DecoderOnlyTransformer",
    "MultiHeadCausalSelfAttention",
    "RMSNorm",
    "RotaryPositionalEmbedding",
    "SinusoidalPositionalEncoding",
    "SwiGLUFFN",
    "TokenEmbedding",
    "TransformerBlock",
    "TransformerConfig",
    "apply_rope",
    "rotate_half",
]
