"""From-scratch Transformer training loop with VRAM tracking & checkpointing (Milestone B4)."""

from __future__ import annotations

import json
import math
import time
from collections.abc import Iterator
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from neural_network.architecture.decoder import DecoderOnlyTransformer
from neural_network.data.dataset import TokenBlockDataset
from neural_network.training.checkpoint import CheckpointPayload, load_checkpoint, save_checkpoint
from neural_network.training.config import TrainingConfig
from neural_network.training.scheduler import CosineWarmupScheduler


@dataclass(frozen=True)
class EvalMetrics:
    """Metrics recorded at an evaluation checkpoint."""

    step: int
    train_loss: float
    val_loss: float
    val_perplexity: float
    learning_rate: float
    peak_vram_mb: float
    overfitting_detected: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TrainingResult:
    """Summary of a completed training run."""

    steps_completed: int
    final_train_loss: float
    best_val_loss: float
    final_val_loss: float
    final_val_perplexity: float
    overfitting_detected: bool
    peak_vram_mb: float
    device: str
    dtype: str
    elapsed_seconds: float
    history: tuple[EvalMetrics, ...]
    best_checkpoint_path: Path | None
    last_checkpoint_path: Path | None


def _resolve_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested, but torch.cuda.is_available() is False.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _select_amp_dtype(device: torch.device, use_amp: bool) -> tuple[torch.dtype, bool]:
    """Return ``(amp_dtype, use_grad_scaler)`` appropriate for the target device."""
    if not use_amp or device.type != "cuda":
        return torch.float32, False
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def _build_adamw(model: DecoderOnlyTransformer, cfg: TrainingConfig) -> torch.optim.AdamW:
    """Build AdamW with decoupled weight decay (no decay on 1D norm/bias parameters)."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    seen_ids: set[int] = set()

    for param in model.parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))
        if param.ndim >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": cfg.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        param_groups,
        lr=cfg.learning_rate,
        betas=(cfg.beta1, cfg.beta2),
    )


def _infinite_batches(
    dataset: TokenBlockDataset,
    *,
    batch_size: int,
    base_seed: int,
) -> Iterator[tuple[list[list[int]], list[list[int]]]]:
    epoch = 0
    while True:
        yielded = False
        for batch in dataset.iter_batches(
            batch_size=batch_size,
            shuffle=True,
            seed=base_seed + epoch,
            drop_last=False,
        ):
            yielded = True
            yield batch
        if not yielded:
            raise ValueError("Training dataset yielded zero batches.")
        epoch += 1


class Trainer:
    """Controlled training loop for ``DecoderOnlyTransformer`` with validation and checkpoints."""

    def __init__(
        self,
        model: DecoderOnlyTransformer,
        train_dataset: TokenBlockDataset,
        val_dataset: TokenBlockDataset,
        cfg: TrainingConfig,
        *,
        checkpoint_dir: Path | None = None,
    ) -> None:
        if len(train_dataset) == 0:
            raise ValueError("train_dataset must contain at least one sequence block.")
        if len(val_dataset) == 0:
            raise ValueError("val_dataset must contain at least one sequence block.")

        self.cfg = cfg
        self.device = _resolve_device(cfg.device)
        self.amp_dtype, self.use_scaler = _select_amp_dtype(self.device, cfg.use_amp)

        torch.manual_seed(cfg.seed)
        if self.device.type == "cuda":
            torch.cuda.manual_seed_all(cfg.seed)

        self.model = model.to(self.device)
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.checkpoint_dir = checkpoint_dir

        self.optimizer = _build_adamw(self.model, cfg)
        self.scheduler = CosineWarmupScheduler(
            max_lr=cfg.learning_rate,
            min_lr=cfg.min_learning_rate,
            warmup_steps=cfg.warmup_steps,
            max_steps=cfg.max_steps,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_scaler)

        self.step = 0
        self.best_val_loss = float("inf")
        self._history: list[EvalMetrics] = []
        self._overfit_streak = 0
        self._overfitting_detected = False
        self._prev_train_loss: float | None = None
        self._prev_val_loss: float | None = None

    def _autocast_context(self) -> Any:
        if self.device.type == "cuda" and self.amp_dtype != torch.float32:
            return torch.amp.autocast(device_type="cuda", dtype=self.amp_dtype)
        return nullcontext()

    def _peak_vram_mb(self) -> float:
        if self.device.type != "cuda":
            return 0.0
        return float(torch.cuda.max_memory_allocated(self.device)) / float(1024 * 1024)

    def _set_learning_rate(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def evaluate(self, dataset: TokenBlockDataset, *, max_batches: int) -> float:
        """Compute mean cross-entropy loss over up to ``max_batches`` deterministic batches."""
        was_training = self.model.training
        self.model.eval()
        total_loss = 0.0
        batch_count = 0

        try:
            with torch.no_grad():
                for x_list, y_list in dataset.iter_batches(
                    batch_size=self.cfg.batch_size,
                    shuffle=False,
                    drop_last=False,
                ):
                    x = torch.tensor(x_list, dtype=torch.long, device=self.device)
                    y = torch.tensor(y_list, dtype=torch.long, device=self.device)
                    with self._autocast_context():
                        _, loss = self.model(x, targets=y)
                    if loss is None:
                        raise RuntimeError("Model returned None loss during evaluation.")
                    total_loss += float(loss.item())
                    batch_count += 1
                    if batch_count >= max_batches:
                        break
        finally:
            if was_training:
                self.model.train()

        if batch_count == 0:
            raise ValueError("Evaluation dataset yielded zero batches.")
        return total_loss / float(batch_count)

    def _update_overfitting_state(self, train_loss: float, val_loss: float) -> bool:
        if self._prev_train_loss is not None and self._prev_val_loss is not None:
            train_improved = train_loss < self._prev_train_loss
            val_worsened = val_loss > (self._prev_val_loss + self.cfg.overfit_delta)
            if train_improved and val_worsened:
                self._overfit_streak += 1
            else:
                self._overfit_streak = 0
            if self._overfit_streak >= self.cfg.overfit_patience:
                self._overfitting_detected = True

        self._prev_train_loss = train_loss
        self._prev_val_loss = val_loss
        return self._overfitting_detected

    def _save_state(self, filename: str) -> Path | None:
        if self.checkpoint_dir is None:
            return None
        payload = CheckpointPayload(
            step=self.step,
            best_val_loss=self.best_val_loss,
            model_config=asdict(self.model.cfg),
            training_config=self.cfg.to_dict(),
            model_state_dict=self.model.state_dict(),
            optimizer_state_dict=self.optimizer.state_dict(),
            metrics_history=[m.to_dict() for m in self._history],
        )
        return save_checkpoint(self.checkpoint_dir / filename, payload)

    def resume_from(self, checkpoint_path: Path) -> int:
        """Restore model, optimizer, step counter, and history from a saved checkpoint."""
        payload = load_checkpoint(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(payload.model_state_dict)
        self.optimizer.load_state_dict(payload.optimizer_state_dict)
        self.step = payload.step
        self.best_val_loss = payload.best_val_loss
        self._history = [EvalMetrics(**item) for item in payload.metrics_history]
        if self._history:
            self._prev_train_loss = self._history[-1].train_loss
            self._prev_val_loss = self._history[-1].val_loss
            self._overfitting_detected = self._history[-1].overfitting_detected
        return self.step

    def train(self) -> TrainingResult:
        """Execute optimization up to ``cfg.max_steps`` with periodic evaluation & checkpoints."""
        start_time = time.perf_counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        batch_iter = _infinite_batches(
            self.train_dataset,
            batch_size=self.cfg.batch_size,
            base_seed=self.cfg.seed + self.step,
        )

        best_ckpt_path: Path | None = None
        last_ckpt_path: Path | None = None
        self.model.train()

        while self.step < self.cfg.max_steps:
            lr = self.scheduler.lr_at(self.step)
            self._set_learning_rate(lr)
            self.optimizer.zero_grad(set_to_none=True)

            for _ in range(self.cfg.grad_accum_steps):
                x_list, y_list = next(batch_iter)
                x = torch.tensor(x_list, dtype=torch.long, device=self.device)
                y = torch.tensor(y_list, dtype=torch.long, device=self.device)

                with self._autocast_context():
                    _, loss = self.model(x, targets=y)
                if loss is None:
                    raise RuntimeError("Model returned None loss during training.")
                scaled_loss = loss / float(self.cfg.grad_accum_steps)

                if self.use_scaler:
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

            if self.use_scaler:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                self.optimizer.step()

            self.step += 1

            is_eval_step = (self.step % self.cfg.eval_interval == 0) or (
                self.step == self.cfg.max_steps
            )
            if is_eval_step:
                train_loss = self.evaluate(self.train_dataset, max_batches=self.cfg.eval_batches)
                val_loss = self.evaluate(self.val_dataset, max_batches=self.cfg.eval_batches)
                val_ppl = math.exp(min(val_loss, 20.0))
                overfitting = self._update_overfitting_state(train_loss, val_loss)
                metrics = EvalMetrics(
                    step=self.step,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    val_perplexity=val_ppl,
                    learning_rate=lr,
                    peak_vram_mb=self._peak_vram_mb(),
                    overfitting_detected=overfitting,
                )
                self._history.append(metrics)

                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    best_ckpt_path = self._save_state("best.pt")

            if (self.step % self.cfg.checkpoint_interval == 0) or (self.step == self.cfg.max_steps):
                last_ckpt_path = self._save_state("last.pt")

        if not self._history:
            train_loss = self.evaluate(self.train_dataset, max_batches=self.cfg.eval_batches)
            val_loss = self.evaluate(self.val_dataset, max_batches=self.cfg.eval_batches)
            self._history.append(
                EvalMetrics(
                    step=self.step,
                    train_loss=train_loss,
                    val_loss=val_loss,
                    val_perplexity=math.exp(min(val_loss, 20.0)),
                    learning_rate=self.scheduler.lr_at(max(0, self.step - 1)),
                    peak_vram_mb=self._peak_vram_mb(),
                    overfitting_detected=self._overfitting_detected,
                )
            )
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                best_ckpt_path = self._save_state("best.pt")

        elapsed = time.perf_counter() - start_time
        final = self._history[-1]

        if self.checkpoint_dir is not None:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            metadata = {
                "steps_completed": self.step,
                "device": str(self.device),
                "dtype": str(self.amp_dtype),
                "model_parameters": self.model.count_parameters(),
                "model_config": asdict(self.model.cfg),
                "training_config": self.cfg.to_dict(),
                "final_train_loss": final.train_loss,
                "best_val_loss": self.best_val_loss,
                "final_val_loss": final.val_loss,
                "final_val_perplexity": final.val_perplexity,
                "overfitting_detected": self._overfitting_detected,
                "peak_vram_mb": self._peak_vram_mb(),
                "elapsed_seconds": elapsed,
                "history": [m.to_dict() for m in self._history],
            }
            (self.checkpoint_dir / "run_metadata.json").write_text(
                json.dumps(metadata, indent=2),
                encoding="utf-8",
            )

        return TrainingResult(
            steps_completed=self.step,
            final_train_loss=final.train_loss,
            best_val_loss=self.best_val_loss,
            final_val_loss=final.val_loss,
            final_val_perplexity=final.val_perplexity,
            overfitting_detected=self._overfitting_detected,
            peak_vram_mb=self._peak_vram_mb(),
            device=str(self.device),
            dtype=str(self.amp_dtype),
            elapsed_seconds=elapsed,
            history=tuple(self._history),
            best_checkpoint_path=best_ckpt_path,
            last_checkpoint_path=last_ckpt_path,
        )
