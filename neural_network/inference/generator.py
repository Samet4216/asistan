"""Checkpoint-backed text generation engine for DecoderOnlyTransformer (Milestone B5)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import torch

from neural_network.architecture.config import TransformerConfig
from neural_network.architecture.decoder import DecoderOnlyTransformer
from neural_network.inference.sampler import SamplingConfig, sample_next_token
from neural_network.tokenizer import BPETokenizer
from neural_network.training.checkpoint import load_checkpoint


@dataclass(frozen=True)
class GenerationResult:
    """Structured output and latency telemetry from local Transformer generation."""

    prompt: str
    text: str
    prompt_tokens: int
    generated_tokens: int
    total_tokens: int
    stopped_by: str
    latency_ms: float
    tokens_per_second: float
    device: str


def _resolve_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for inference, but CUDA is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class TextGenerator:
    """Autoregressive text generator wrapping a ``DecoderOnlyTransformer`` and ``BPETokenizer``."""

    def __init__(
        self,
        model: DecoderOnlyTransformer,
        tokenizer: BPETokenizer,
        *,
        device: str = "auto",
    ) -> None:
        self.device = _resolve_device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.tokenizer = tokenizer

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Path,
        tokenizer_path: Path,
        *,
        device: str = "auto",
    ) -> TextGenerator:
        """Load model weights, architecture config, and BPE tokenizer from disk."""
        resolved_device = _resolve_device(device)
        payload = load_checkpoint(checkpoint_path, map_location=resolved_device)
        model_cfg = TransformerConfig(**payload.model_config)
        model = DecoderOnlyTransformer(model_cfg)
        model.load_state_dict(payload.model_state_dict)
        tokenizer = BPETokenizer.load(tokenizer_path)
        return cls(model=model, tokenizer=tokenizer, device=str(resolved_device))

    def generate(
        self,
        prompt: str,
        *,
        cfg: SamplingConfig | None = None,
    ) -> GenerationResult:
        """Generate completion text for ``prompt`` using ``SamplingConfig``."""
        sampling = cfg if cfg is not None else SamplingConfig()
        start_time = time.perf_counter()

        prompt_ids = self.tokenizer.encode(prompt, add_bos=True, add_eos=False)
        if not prompt_ids:
            prompt_ids = [self.tokenizer.vocab.bos_id]

        generated_ids: list[int] = []
        sequence = list(prompt_ids)
        stopped_by = "max_new_tokens"

        rng: torch.Generator | None = None
        if sampling.seed is not None:
            rng = torch.Generator(device=self.device)
            rng.manual_seed(sampling.seed)

        self.model.eval()
        with torch.no_grad():
            for _ in range(sampling.max_new_tokens):
                ctx_ids = sequence[-self.model.cfg.max_seq_len :]
                ctx_tensor = torch.tensor([ctx_ids], dtype=torch.long, device=self.device)
                logits, _ = self.model(ctx_tensor)
                next_logits = logits[0, -1, :]

                next_token = sample_next_token(
                    next_logits,
                    sampling,
                    seen_token_ids=sequence,
                    generator=rng,
                )

                if sampling.stop_on_eos and next_token == self.tokenizer.vocab.eos_id:
                    stopped_by = "eos"
                    break

                sequence.append(next_token)
                generated_ids.append(next_token)

                if sampling.stop_sequences:
                    decoded_so_far = self.tokenizer.decode(
                        generated_ids,
                        skip_special_tokens=True,
                    )
                    hit = next(
                        (seq for seq in sampling.stop_sequences if seq in decoded_so_far),
                        None,
                    )
                    if hit is not None:
                        stopped_by = "stop_sequence"
                        break

        decoded_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        if sampling.stop_sequences:
            for stop_seq in sampling.stop_sequences:
                idx = decoded_text.find(stop_seq)
                if idx != -1:
                    decoded_text = decoded_text[:idx]
                    break

        elapsed_s = max(time.perf_counter() - start_time, 1e-9)
        latency_ms = elapsed_s * 1000.0
        tok_per_sec = float(len(generated_ids)) / elapsed_s if generated_ids else 0.0

        return GenerationResult(
            prompt=prompt,
            text=decoded_text,
            prompt_tokens=len(prompt_ids),
            generated_tokens=len(generated_ids),
            total_tokens=len(prompt_ids) + len(generated_ids),
            stopped_by=stopped_by,
            latency_ms=latency_ms,
            tokens_per_second=tok_per_sec,
            device=str(self.device),
        )
