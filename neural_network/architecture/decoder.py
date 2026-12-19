"""From-scratch Decoder-Only Causal Transformer (Milestone B3)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from neural_network.architecture.config import TransformerConfig
from neural_network.architecture.embedding import RMSNorm, TokenEmbedding
from neural_network.architecture.transformer_block import TransformerBlock


class DecoderOnlyTransformer(nn.Module):
    """Causal autoregressive Decoder-Only Transformer language model.

    Tensor dimensions:
        ``input_ids``:  ``[B, T]`` integer token IDs
        ``logits``:     ``[B, T, V]`` unnormalized next-token scores
        ``loss``:       scalar mean cross-entropy over shifted next-token targets (optional)
    """

    def __init__(self, cfg: TransformerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.token_embedding = TokenEmbedding(cfg.vocab_size, cfg.hidden_dim)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = RMSNorm(cfg.hidden_dim, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_dim, cfg.vocab_size, bias=False)

        self._init_weights()

        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.token_embedding.weight

    def _init_weights(self) -> None:
        """Initialize linear/embedding weights with GPT-2 style residual scaling."""
        residual_std = 0.02 / math.sqrt(2.0 * self.cfg.num_layers)
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                std = residual_std if name.endswith(("o_proj", "w_down")) else 0.02
                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def count_parameters(self, *, trainable_only: bool = True) -> int:
        """Return exact unique parameter count (respecting weight tying)."""
        params = (p for p in self.parameters() if (p.requires_grad or not trainable_only))
        return sum(p.numel() for p in params)

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        targets: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute next-token logits ``[B, T, V]`` and optional cross-entropy loss."""
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids must be 2D [B, T], got shape {tuple(input_ids.shape)}.")
        if input_ids.shape[1] > self.cfg.max_seq_len:
            raise ValueError(
                f"Sequence length {input_ids.shape[1]} exceeds max_seq_len {self.cfg.max_seq_len}."
            )

        x = self.token_embedding(input_ids)  # [B, T, D]
        for block in self.blocks:
            x, _ = block(x)
        x = self.final_norm(x)
        logits: torch.Tensor = self.lm_head(x)  # [B, T, V]

        loss: torch.Tensor | None = None
        if targets is not None:
            if targets.shape != input_ids.shape:
                raise ValueError(
                    f"targets shape {tuple(targets.shape)} must match "
                    f"input_ids shape {tuple(input_ids.shape)}."
                )
            loss = nn.functional.cross_entropy(
                logits.reshape(-1, self.cfg.vocab_size),
                targets.reshape(-1),
                ignore_index=ignore_index,
            )

        return logits, loss

    def generate(
        self,
        input_ids: torch.Tensor,
        *,
        max_new_tokens: int = 32,
        temperature: float = 1.0,
        top_k: int | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively generate up to ``max_new_tokens`` token IDs."""
        if max_new_tokens < 0:
            raise ValueError(f"max_new_tokens must be >= 0, got {max_new_tokens}.")
        if temperature < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temperature}.")

        was_training = self.training
        self.eval()
        generated = input_ids
        try:
            with torch.no_grad():
                for _ in range(max_new_tokens):
                    ctx = generated[:, -self.cfg.max_seq_len :]
                    logits, _ = self.forward(ctx)
                    next_logits = logits[:, -1, :]  # [B, V]

                    if temperature == 0.0:
                        next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                    else:
                        scaled = next_logits / temperature
                        if top_k is not None and top_k > 0:
                            k = min(top_k, scaled.shape[-1])
                            top_vals, _ = torch.topk(scaled, k=k, dim=-1)
                            threshold = top_vals[:, -1].unsqueeze(-1)
                            scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
                        probs = nn.functional.softmax(scaled, dim=-1)
                        next_token = torch.multinomial(probs, num_samples=1)

                    generated = torch.cat((generated, next_token), dim=1)
                    if eos_token_id is not None and bool((next_token == eos_token_id).all()):
                        break
        finally:
            if was_training:
                self.train()
        return generated
