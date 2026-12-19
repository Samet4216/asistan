"""Learning rate schedules for Transformer training (Milestone B4)."""

from __future__ import annotations

import math


class CosineWarmupScheduler:
    """Linear warmup followed by cosine annealing down to ``min_lr``."""

    def __init__(
        self,
        *,
        max_lr: float,
        min_lr: float,
        warmup_steps: int,
        max_steps: int,
    ) -> None:
        if max_lr <= 0.0:
            raise ValueError(f"max_lr must be > 0, got {max_lr}.")
        if min_lr < 0.0 or min_lr > max_lr:
            raise ValueError(f"min_lr ({min_lr}) must be in [0, max_lr ({max_lr})].")
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}.")
        if max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {max_steps}.")

        self.max_lr = max_lr
        self.min_lr = min_lr
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps

    def lr_at(self, step: int) -> float:
        """Return the learning rate for 0-based optimizer step ``step``."""
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}.")

        if self.warmup_steps > 0 and step < self.warmup_steps:
            return self.max_lr * float(step + 1) / float(self.warmup_steps)

        if step >= self.max_steps:
            return self.min_lr

        decay_steps = max(1, self.max_steps - self.warmup_steps)
        progress = float(step - self.warmup_steps) / float(decay_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + cosine_factor * (self.max_lr - self.min_lr)
