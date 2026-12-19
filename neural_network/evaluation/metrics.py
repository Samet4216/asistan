"""Language modeling perplexity evaluation (Milestone B5)."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any

from neural_network.data.dataset import TokenBlockDataset


@dataclass(frozen=True)
class PerplexityReport:
    """Verified cross-entropy loss and perplexity over a validation dataset."""

    mean_loss: float
    perplexity: float
    total_tokens: int
    batches_evaluated: int
    latency_ms: float
    device: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_perplexity(
    model: Any,
    dataset: TokenBlockDataset,
    *,
    batch_size: int = 4,
    max_batches: int | None = None,
    device: str = "auto",
) -> PerplexityReport:
    """Compute token-weighted mean cross-entropy loss and perplexity."""
    import torch

    if len(dataset) == 0:
        raise ValueError("Cannot compute perplexity on an empty dataset.")

    if device == "cpu":
        resolved = torch.device("cpu")
    elif device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for perplexity evaluation, but unavailable.")
        resolved = torch.device("cuda")
    else:
        resolved = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(resolved)
    was_training = bool(model.training)
    model.eval()

    total_nll = 0.0
    total_tokens = 0
    batches_evaluated = 0
    start_time = time.perf_counter()

    try:
        with torch.no_grad():
            for x_list, y_list in dataset.iter_batches(
                batch_size=batch_size,
                shuffle=False,
                drop_last=False,
            ):
                x = torch.tensor(x_list, dtype=torch.long, device=resolved)
                y = torch.tensor(y_list, dtype=torch.long, device=resolved)
                _, loss = model(x, targets=y)
                if loss is None:
                    raise RuntimeError("Model returned None loss during perplexity evaluation.")
                token_count = int(y.numel())
                total_nll += float(loss.item()) * float(token_count)
                total_tokens += token_count
                batches_evaluated += 1
                if max_batches is not None and batches_evaluated >= max_batches:
                    break
    finally:
        if was_training:
            model.train()

    mean_loss = total_nll / float(max(total_tokens, 1))
    perplexity = math.exp(min(mean_loss, 20.0))
    latency_ms = (time.perf_counter() - start_time) * 1000.0

    return PerplexityReport(
        mean_loss=mean_loss,
        perplexity=perplexity,
        total_tokens=total_tokens,
        batches_evaluated=batches_evaluated,
        latency_ms=latency_ms,
        device=str(resolved),
    )
