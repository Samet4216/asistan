"""End-to-end training and held-out benchmarking script for Turkish Conductor v1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from neural_network.architecture import DecoderOnlyTransformer, TransformerConfig
from neural_network.data import (
    TokenBlockDataset,
    build_held_out_benchmark_cases,
    build_turkish_conductor_corpus,
    prepare_token_splits,
)
from neural_network.evaluation import run_benchmark
from neural_network.inference.generator import TextGenerator
from neural_network.inference.sampler import SamplingConfig
from neural_network.tokenizer import BPETokenizer
from neural_network.training import TrainingConfig
from neural_network.training.trainer import Trainer


def train_and_benchmark_conductor(
    *,
    output_dir: Path,
    vocab_size: int = 768,
    max_steps: int = 240,
    batch_size: int = 16,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, object]:
    """Train Turkish Conductor v1, save checkpoints, and run held-out benchmark."""
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    docs = build_turkish_conductor_corpus(seed=seed)
    tokenizer = BPETokenizer.train(docs, vocab_size=vocab_size, min_frequency=2)
    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer.save(tokenizer_path)

    split = prepare_token_splits(docs, tokenizer, val_ratio=0.15, seed=seed, add_eos=True)
    seq_len = 64
    train_ds = TokenBlockDataset(split.train_tokens, seq_len=seq_len, stride=seq_len // 2)
    val_ds = TokenBlockDataset(split.val_tokens, seq_len=seq_len, stride=seq_len // 2)

    model_cfg = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=192,
        num_layers=4,
        num_heads=4,
        ffn_dim=512,
        max_seq_len=128,
        dropout=0.1,
    )
    train_cfg = TrainingConfig(
        batch_size=batch_size,
        grad_accum_steps=1,
        max_steps=max_steps,
        learning_rate=2e-3,
        min_learning_rate=2e-4,
        warmup_steps=max(10, max_steps // 10),
        weight_decay=0.01,
        eval_interval=max(20, max_steps // 6),
        eval_batches=8,
        checkpoint_interval=max_steps,
        use_amp=True,
        device=device,
        seed=seed,
    )

    model = DecoderOnlyTransformer(model_cfg)
    trainer = Trainer(
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds,
        cfg=train_cfg,
        checkpoint_dir=output_dir,
    )
    train_res = trainer.train()
    ckpt_path = train_res.best_checkpoint_path or train_res.last_checkpoint_path
    if ckpt_path is None:
        raise RuntimeError("Training completed without writing a checkpoint file.")

    generator = TextGenerator.from_checkpoint(
        ckpt_path,
        tokenizer_path,
        device=train_res.device,
    )
    cases = build_held_out_benchmark_cases()
    bench = run_benchmark(
        generator,
        cases,
        val_dataset=val_ds,
        sampling_cfg=SamplingConfig(
            max_new_tokens=16,
            temperature=0.0,
            stop_on_eos=True,
            stop_sequences=("\n",),
        ),
        model_name="turkish-conductor-v1",
        batch_size=batch_size,
    )

    summary: dict[str, object] = {
        "corpus_docs": len(docs),
        "train_tokens": len(split.train_tokens),
        "val_tokens": len(split.val_tokens),
        "vocab_size": tokenizer.vocab_size,
        "parameters": model.count_parameters(),
        "device": train_res.device,
        "dtype": train_res.dtype,
        "steps_completed": train_res.steps_completed,
        "final_train_loss": round(train_res.final_train_loss, 4),
        "best_val_loss": round(train_res.best_val_loss, 4),
        "final_val_perplexity": round(train_res.final_val_perplexity, 4),
        "overfitting_detected": train_res.overfitting_detected,
        "peak_vram_mb": round(train_res.peak_vram_mb, 2),
        "elapsed_seconds": round(train_res.elapsed_seconds, 2),
        "checkpoint_path": str(ckpt_path),
        "tokenizer_path": str(tokenizer_path),
        "benchmark_pass_rate": round(bench.pass_rate, 4),
        "benchmark_passed": bench.passed_cases,
        "benchmark_total": bench.total_cases,
        "avg_tokens_per_second": round(bench.avg_tokens_per_second, 2),
        "benchmark_cases": [
            {
                "name": c.name,
                "prompt": c.prompt,
                "output": c.output,
                "passed": c.passed,
            }
            for c in bench.cases
        ],
    }

    (output_dir / "benchmark_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Turkish Conductor v1 on local GPU/CPU.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/checkpoints/conductor_v1"),
    )
    parser.add_argument("--vocab-size", type=int, default=768)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = train_and_benchmark_conductor(
        output_dir=args.output_dir,
        vocab_size=args.vocab_size,
        max_steps=args.steps,
        batch_size=args.batch_size,
        device=args.device,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
