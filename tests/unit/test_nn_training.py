"""Unit and CUDA tests for Milestone B4 Trainer & checkpointing."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from neural_network.architecture import DecoderOnlyTransformer, TransformerConfig  # noqa: E402
from neural_network.data import TokenBlockDataset, prepare_token_splits  # noqa: E402
from neural_network.tokenizer import BPETokenizer  # noqa: E402
from neural_network.training import TrainingConfig  # noqa: E402
from neural_network.training.trainer import Trainer  # noqa: E402


def _build_synthetic_datasets(
    seq_len: int = 24,
) -> tuple[BPETokenizer, TokenBlockDataset, TokenBlockDataset]:
    docs = [
        (
            f"def add_{i}(a: int, b: int) -> int:\n"
            f"    # Türkçe toplama örneği {i}\n"
            f"    return a + b + {i % 3}\n"
        )
        * 4
        for i in range(12)
    ]
    tokenizer = BPETokenizer.train(docs, vocab_size=320)
    split = prepare_token_splits(docs, tokenizer, val_ratio=0.2, seed=7)
    train_ds = TokenBlockDataset(split.train_tokens, seq_len=seq_len, stride=seq_len // 2)
    val_ds = TokenBlockDataset(split.val_tokens, seq_len=seq_len, stride=seq_len // 2)
    return tokenizer, train_ds, val_ds


def test_trainer_reduces_loss_on_synthetic_corpus_and_saves_checkpoints(tmp_path: Path) -> None:
    tokenizer, train_ds, val_ds = _build_synthetic_datasets(seq_len=24)
    model_cfg = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        ffn_dim=128,
        max_seq_len=32,
        dropout=0.0,
    )
    model = DecoderOnlyTransformer(model_cfg)
    train_cfg = TrainingConfig(
        batch_size=4,
        max_steps=30,
        learning_rate=3e-3,
        min_learning_rate=3e-4,
        warmup_steps=5,
        eval_interval=10,
        eval_batches=4,
        checkpoint_interval=15,
        use_amp=False,
        device="cpu",
        seed=42,
    )
    trainer = Trainer(model, train_ds, val_ds, train_cfg, checkpoint_dir=tmp_path)
    initial_loss = trainer.evaluate(train_ds, max_batches=4)

    result = trainer.train()

    assert result.steps_completed == 30
    assert result.final_train_loss < initial_loss * 0.7
    assert result.best_checkpoint_path is not None and result.best_checkpoint_path.exists()
    assert result.last_checkpoint_path is not None and result.last_checkpoint_path.exists()

    metadata_path = tmp_path / "run_metadata.json"
    assert metadata_path.exists()
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["steps_completed"] == 30
    assert metadata["training_config"]["learning_rate"] == 3e-3
    assert metadata["model_config"]["hidden_dim"] == 64


def test_trainer_checkpoint_resume_continues_step_counter_and_history(tmp_path: Path) -> None:
    tokenizer, train_ds, val_ds = _build_synthetic_datasets(seq_len=24)
    model_cfg = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=48,
        num_layers=2,
        num_heads=4,
        ffn_dim=96,
        max_seq_len=32,
        dropout=0.0,
    )

    first_cfg = TrainingConfig(
        batch_size=4,
        max_steps=10,
        learning_rate=2e-3,
        min_learning_rate=2e-4,
        warmup_steps=2,
        eval_interval=5,
        eval_batches=2,
        checkpoint_interval=10,
        use_amp=False,
        device="cpu",
        seed=11,
    )
    first_trainer = Trainer(
        DecoderOnlyTransformer(model_cfg),
        train_ds,
        val_ds,
        first_cfg,
        checkpoint_dir=tmp_path,
    )
    first_result = first_trainer.train()
    assert first_result.last_checkpoint_path is not None

    resumed_cfg = TrainingConfig(
        batch_size=4,
        max_steps=20,
        learning_rate=2e-3,
        min_learning_rate=2e-4,
        warmup_steps=2,
        eval_interval=5,
        eval_batches=2,
        checkpoint_interval=10,
        use_amp=False,
        device="cpu",
        seed=11,
    )
    resumed_trainer = Trainer(
        DecoderOnlyTransformer(model_cfg),
        train_ds,
        val_ds,
        resumed_cfg,
        checkpoint_dir=tmp_path,
    )
    resumed_step = resumed_trainer.resume_from(first_result.last_checkpoint_path)
    assert resumed_step == 10

    second_result = resumed_trainer.train()
    assert second_result.steps_completed == 20
    assert len(second_result.history) == 4  # steps 5, 10, 15, 20


def test_trainer_detects_overfitting_when_val_loss_diverges() -> None:
    tokenizer, train_ds, val_ds = _build_synthetic_datasets(seq_len=16)
    model_cfg = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=32,
        num_layers=1,
        num_heads=2,
        ffn_dim=64,
        max_seq_len=24,
    )
    train_cfg = TrainingConfig(
        overfit_patience=2,
        overfit_delta=0.05,
        use_amp=False,
        device="cpu",
    )
    trainer = Trainer(DecoderOnlyTransformer(model_cfg), train_ds, val_ds, train_cfg)

    assert trainer._update_overfitting_state(train_loss=4.0, val_loss=4.0) is False
    assert trainer._update_overfitting_state(train_loss=3.0, val_loss=4.2) is False
    assert trainer._update_overfitting_state(train_loss=2.0, val_loss=4.5) is True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_trainer_cuda_rtx4050_mixed_precision_and_vram_tracking(tmp_path: Path) -> None:
    tokenizer, train_ds, val_ds = _build_synthetic_datasets(seq_len=24)
    model_cfg = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=128,
        num_layers=2,
        num_heads=4,
        ffn_dim=256,
        max_seq_len=32,
        dropout=0.0,
    )
    train_cfg = TrainingConfig(
        batch_size=4,
        grad_accum_steps=2,
        max_steps=20,
        learning_rate=3e-3,
        min_learning_rate=3e-4,
        warmup_steps=4,
        eval_interval=10,
        eval_batches=4,
        checkpoint_interval=20,
        use_amp=True,
        device="cuda",
        seed=42,
    )
    trainer = Trainer(
        DecoderOnlyTransformer(model_cfg),
        train_ds,
        val_ds,
        train_cfg,
        checkpoint_dir=tmp_path,
    )
    initial_loss = trainer.evaluate(train_ds, max_batches=4)
    result = trainer.train()

    assert result.device == "cuda"
    assert result.final_train_loss < initial_loss * 0.8
    assert result.peak_vram_mb > 0.0
    assert result.peak_vram_mb < 1024.0
