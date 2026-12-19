"""Unit tests for Milestone B4 dataset preparation and LR scheduler (pure Python)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from neural_network.data import (
    TokenBlockDataset,
    build_held_out_benchmark_cases,
    build_turkish_conductor_corpus,
    load_text_corpus,
    prepare_token_splits,
)
from neural_network.tokenizer import BPETokenizer
from neural_network.training import CosineWarmupScheduler, TrainingConfig


def test_prepare_token_splits_keeps_train_and_val_disjoint_and_deterministic() -> None:
    docs = [
        f"document_{idx} def func_{idx}(x: int) -> int: return x + {idx}\n" for idx in range(10)
    ]
    tokenizer = BPETokenizer.train(docs, vocab_size=320)

    split_a = prepare_token_splits(docs, tokenizer, val_ratio=0.2, seed=123)
    split_b = prepare_token_splits(docs, tokenizer, val_ratio=0.2, seed=123)

    assert split_a == split_b
    assert split_a.train_doc_count == 8
    assert split_a.val_doc_count == 2
    assert len(split_a.train_tokens) > 0
    assert len(split_a.val_tokens) > 0
    assert split_a.total_tokens == len(split_a.train_tokens) + len(split_a.val_tokens)


def test_token_block_dataset_next_token_shift_and_batch_iteration() -> None:
    tokens = list(range(25))
    ds = TokenBlockDataset(tokens, seq_len=8, stride=8)

    assert len(ds) == 3  # starts at 0, 8, 16 (16 + 8 = 24 < 25)
    x0, y0 = ds[0]
    assert x0 == [0, 1, 2, 3, 4, 5, 6, 7]
    assert y0 == [1, 2, 3, 4, 5, 6, 7, 8]

    batches = list(ds.iter_batches(batch_size=2, shuffle=False))
    assert len(batches) == 2
    assert len(batches[0][0]) == 2
    assert len(batches[1][0]) == 1

    dropped = list(ds.iter_batches(batch_size=2, shuffle=False, drop_last=True))
    assert len(dropped) == 1


def test_load_text_corpus_skips_secrets_and_ignored_dirs(tmp_path: Path) -> None:
    (tmp_path / "good.py").write_text(
        "def hello() -> str:\n    return 'merhaba'\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("API_KEY=super_secret_12345\n", encoding="utf-8")
    (tmp_path / "private.key").write_text("SECRET_KEY_MATERIAL\n", encoding="utf-8")
    hidden_dir = tmp_path / ".git"
    hidden_dir.mkdir()
    (hidden_dir / "ignored.py").write_text("x = 1\n", encoding="utf-8")

    docs = load_text_corpus([tmp_path], extensions=(".py", ".env", ".key"))
    assert len(docs) == 1
    assert "merhaba" in docs[0]


def test_cosine_warmup_scheduler_warmup_peak_decay_and_floor() -> None:
    sched = CosineWarmupScheduler(max_lr=1e-3, min_lr=1e-4, warmup_steps=5, max_steps=25)

    # Linear warmup: step 0 -> 1/5, step 4 -> 5/5 (peak)
    assert math.isclose(sched.lr_at(0), 2e-4, rel_tol=1e-9)
    assert math.isclose(sched.lr_at(4), 1e-3, rel_tol=1e-9)
    # Cosine midpoint at step = 5 + 10 = 15 -> 0.5 * (max + min)
    assert math.isclose(sched.lr_at(15), 5.5e-4, rel_tol=1e-9)
    # Floor at and beyond max_steps
    assert math.isclose(sched.lr_at(25), 1e-4, rel_tol=1e-9)
    assert math.isclose(sched.lr_at(100), 1e-4, rel_tol=1e-9)


def test_training_config_validation_and_roundtrip() -> None:
    cfg = TrainingConfig(batch_size=4, grad_accum_steps=2, max_steps=50)
    assert cfg.effective_batch_size == 8
    restored = TrainingConfig.from_dict(cfg.to_dict())
    assert restored == cfg

    with pytest.raises(ValueError, match="min_learning_rate"):
        TrainingConfig(learning_rate=1e-4, min_learning_rate=2e-4)


def test_turkish_conductor_corpus_is_balanced_and_disjoint_from_held_out_benchmark() -> None:
    docs = build_turkish_conductor_corpus(seed=42)
    cases = build_held_out_benchmark_cases()

    assert len(docs) >= 500
    assert len(cases) == 15

    # Ensure no held-out benchmark prompt appears verbatim in the training corpus.
    train_blob = "\n".join(docs)
    for case in cases:
        prompt_only = case.prompt.replace("\nASSISTANT:", "").strip()
        assert prompt_only not in train_blob
