"""Real-data training & held-out perplexity verification script (zero synthetic data)."""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Sequence
from pathlib import Path

from neural_network.architecture import DecoderOnlyTransformer, TransformerConfig
from neural_network.data import (
    TokenBlockDataset,
    load_jsonl_corpus,
    load_text_corpus,
)
from neural_network.evaluation import compute_perplexity
from neural_network.inference.generator import TextGenerator
from neural_network.inference.sampler import SamplingConfig
from neural_network.tokenizer import BPETokenizer
from neural_network.training import TrainingConfig
from neural_network.training.trainer import Trainer


def _collect_real_documents(
    *,
    data_dirs: Sequence[Path],
    jsonl_files: Sequence[Path],
    extensions: tuple[str, ...],
) -> list[str]:
    docs: list[str] = []
    if data_dirs:
        docs.extend(load_text_corpus(data_dirs, extensions=extensions))
    for jsonl_path in jsonl_files:
        docs.extend(load_jsonl_corpus(jsonl_path))
    return [d for d in docs if d.strip()]


def train_on_real_corpus(
    *,
    data_dirs: Sequence[Path],
    jsonl_files: Sequence[Path],
    output_dir: Path,
    extensions: tuple[str, ...] = (".md", ".txt", ".py"),
    val_ratio: float = 0.15,
    vocab_size: int = 1024,
    seq_len: int = 128,
    max_steps: int = 200,
    batch_size: int = 8,
    grad_accum_steps: int = 2,
    learning_rate: float = 1e-3,
    device: str = "auto",
    seed: int = 42,
) -> dict[str, object]:
    """Train DecoderOnlyTransformer strictly on real files/JSONL with zero leakage."""
    docs = _collect_real_documents(
        data_dirs=data_dirs,
        jsonl_files=jsonl_files,
        extensions=extensions,
    )
    if len(docs) < 2:
        raise ValueError(f"Need at least 2 real non-empty documents, found {len(docs)}.")

    # Split documents BEFORE training BPE so the tokenizer never sees validation text.
    indices = list(range(len(docs)))
    random.Random(seed).shuffle(indices)
    val_count = max(1, round(len(docs) * val_ratio))
    if val_count >= len(docs):
        val_count = len(docs) - 1
    val_idx_set = set(indices[:val_count])
    train_docs = [docs[i] for i in indices[val_count:]]
    val_docs = [docs[i] for i in indices if i in val_idx_set]

    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = BPETokenizer.train(train_docs, vocab_size=vocab_size, min_frequency=2)
    tokenizer_path = output_dir / "tokenizer.json"
    tokenizer.save(tokenizer_path)

    train_tokens: list[int] = []
    for doc in train_docs:
        train_tokens.extend(tokenizer.encode(doc, add_eos=True))

    val_tokens: list[int] = []
    for doc in val_docs:
        val_tokens.extend(tokenizer.encode(doc, add_eos=True))

    train_ds = TokenBlockDataset(train_tokens, seq_len=seq_len, stride=seq_len // 2)
    val_ds = TokenBlockDataset(val_tokens, seq_len=seq_len, stride=seq_len)

    model_cfg = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=256,
        num_layers=4,
        num_heads=4,
        ffn_dim=768,
        max_seq_len=max(seq_len, 128),
        dropout=0.1,
    )
    train_cfg = TrainingConfig(
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        max_steps=max_steps,
        learning_rate=learning_rate,
        min_learning_rate=learning_rate * 0.1,
        warmup_steps=max(10, max_steps // 10),
        weight_decay=0.01,
        eval_interval=max(20, max_steps // 5),
        eval_batches=16,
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

    initial_val_ppl = compute_perplexity(
        trainer.model,
        val_ds,
        batch_size=batch_size,
        device=str(trainer.device),
    )

    train_res = trainer.train()
    ckpt_path = train_res.best_checkpoint_path or train_res.last_checkpoint_path
    if ckpt_path is None:
        raise RuntimeError("Training finished without saving a checkpoint.")

    generator = TextGenerator.from_checkpoint(
        ckpt_path,
        tokenizer_path,
        device=train_res.device,
    )
    final_val_ppl = compute_perplexity(
        generator.model,
        val_ds,
        batch_size=batch_size,
        device=train_res.device,
    )

    # Probe greedy completion on the first 80 chars of up to 2 unseen validation docs.
    sample_probes: list[dict[str, object]] = []
    for sample_doc in val_docs[:2]:
        prefix = sample_doc.strip()[:80]
        if not prefix:
            continue
        gen = generator.generate(
            prefix,
            cfg=SamplingConfig(max_new_tokens=32, temperature=0.0, stop_on_eos=True),
        )
        sample_probes.append(
            {
                "unseen_prefix": prefix,
                "generated_continuation": gen.text,
                "tokens_per_second": round(gen.tokens_per_second, 2),
            }
        )

    summary: dict[str, object] = {
        "train_docs": len(train_docs),
        "val_docs": len(val_docs),
        "train_tokens": len(train_tokens),
        "val_tokens": len(val_tokens),
        "vocab_size": tokenizer.vocab_size,
        "parameters": model.count_parameters(),
        "device": train_res.device,
        "dtype": train_res.dtype,
        "steps_completed": train_res.steps_completed,
        "initial_val_loss": round(initial_val_ppl.mean_loss, 4),
        "initial_val_perplexity": round(initial_val_ppl.perplexity, 2),
        "final_train_loss": round(train_res.final_train_loss, 4),
        "best_val_loss": round(final_val_ppl.mean_loss, 4),
        "best_val_perplexity": round(final_val_ppl.perplexity, 2),
        "overfitting_detected": train_res.overfitting_detected,
        "peak_vram_mb": round(train_res.peak_vram_mb, 2),
        "elapsed_seconds": round(train_res.elapsed_seconds, 2),
        "checkpoint_path": str(ckpt_path),
        "tokenizer_path": str(tokenizer_path),
        "unseen_val_probes": sample_probes,
    }

    (output_dir / "evaluation_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train DecoderOnlyTransformer on real files and/or JSONL datasets."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        action="append",
        default=[],
        help="Directory or file containing real .md/.txt/.py documents (repeatable).",
    )
    parser.add_argument(
        "--jsonl",
        type=Path,
        action="append",
        default=[],
        help="Real JSONL dataset file (repeatable).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/checkpoints/real_corpus_v1"),
    )
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = train_on_real_corpus(
        data_dirs=args.data_dir,
        jsonl_files=args.jsonl,
        output_dir=args.output_dir,
        vocab_size=args.vocab_size,
        seq_len=args.seq_len,
        max_steps=args.steps,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        learning_rate=args.lr,
        device=args.device,
        seed=args.seed,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
