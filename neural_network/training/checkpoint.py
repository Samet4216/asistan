"""Atomic checkpoint persistence for from-scratch Transformer models (Milestone B4)."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch


@dataclass(frozen=True)
class CheckpointPayload:
    """Serializable checkpoint snapshot containing weights, optimizer state, and metadata."""

    step: int
    best_val_loss: float
    model_config: dict[str, Any]
    training_config: dict[str, Any]
    model_state_dict: dict[str, Any]
    optimizer_state_dict: dict[str, Any]
    metrics_history: list[dict[str, Any]]


def save_checkpoint(path: Path, payload: CheckpointPayload) -> Path:
    """Atomically write a PyTorch checkpoint file to ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    raw: dict[str, Any] = {
        "step": payload.step,
        "best_val_loss": payload.best_val_loss,
        "model_config": payload.model_config,
        "training_config": payload.training_config,
        "model_state_dict": payload.model_state_dict,
        "optimizer_state_dict": payload.optimizer_state_dict,
        "metrics_history": payload.metrics_history,
    }
    torch.save(raw, tmp_path)
    for attempt in range(5):
        try:
            os.replace(tmp_path, path)
            break
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.05 * (attempt + 1))
    return path


def load_checkpoint(path: Path, *, map_location: str | torch.device = "cpu") -> CheckpointPayload:
    """Load a checkpoint saved by ``save_checkpoint``."""
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint file does not exist: {path}")

    raw = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError(f"Corrupt checkpoint format in {path}: expected dict.")

    return CheckpointPayload(
        step=int(raw["step"]),
        best_val_loss=float(raw["best_val_loss"]),
        model_config=dict(raw["model_config"]),
        training_config=dict(raw["training_config"]),
        model_state_dict=dict(raw["model_state_dict"]),
        optimizer_state_dict=dict(raw["optimizer_state_dict"]),
        metrics_history=list(raw.get("metrics_history", [])),
    )
