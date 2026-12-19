"""Unit and CUDA tests for Milestone B5 inference and evaluation."""

from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from neural_network.architecture import DecoderOnlyTransformer, TransformerConfig  # noqa: E402
from neural_network.data import TokenBlockDataset, prepare_token_splits  # noqa: E402
from neural_network.evaluation import (  # noqa: E402
    BenchmarkCase,
    compute_perplexity,
    run_benchmark,
)
from neural_network.inference.generator import TextGenerator  # noqa: E402
from neural_network.inference.sampler import (  # noqa: E402
    SamplingConfig,
    apply_repetition_penalty,
    apply_top_k_top_p,
    sample_next_token,
)
from neural_network.tokenizer import BPETokenizer  # noqa: E402
from neural_network.training import TrainingConfig  # noqa: E402
from neural_network.training.trainer import Trainer  # noqa: E402


def test_sampling_config_validation() -> None:
    cfg = SamplingConfig(max_new_tokens=16, temperature=0.7, top_k=20, top_p=0.9)
    assert cfg.max_new_tokens == 16

    with pytest.raises(ValueError, match="repetition_penalty"):
        SamplingConfig(repetition_penalty=0.5)
    with pytest.raises(ValueError, match="top_p"):
        SamplingConfig(top_p=1.5)


def test_repetition_penalty_and_top_k_top_p_filtering() -> None:
    logits = torch.tensor([4.0, 2.0, -2.0, 0.5, 0.1])
    penalized = apply_repetition_penalty(logits, seen_token_ids=[0, 2], penalty=2.0)
    assert pytest.approx(float(penalized[0].item())) == 2.0
    assert pytest.approx(float(penalized[2].item())) == -4.0
    assert pytest.approx(float(penalized[1].item())) == 2.0

    filtered_k = apply_top_k_top_p(logits, top_k=2, top_p=None)
    finite_k = int(torch.isfinite(filtered_k).sum().item())
    assert finite_k == 2

    filtered_p = apply_top_k_top_p(torch.tensor([10.0, 0.0, 0.0, 0.0]), top_k=None, top_p=0.5)
    # At least the highest probability token must remain finite
    assert int(torch.isfinite(filtered_p).sum().item()) >= 1
    assert torch.isfinite(filtered_p[0])

    greedy_cfg = SamplingConfig(temperature=0.0)
    assert sample_next_token(logits, greedy_cfg) == 0


def test_checkpoint_reload_text_generator_perplexity_and_benchmark(tmp_path: Path) -> None:
    # Small routing-style corpus so the tiny model learns exact route tags quickly.
    docs = [
        "TASK: fix python bug -> ROUTE: coding\n" * 6,
        "TASK: explain dependency graph -> ROUTE: repository_analysis\n" * 6,
        "TASK: fix python bug -> ROUTE: coding\n" * 6,
        "TASK: explain dependency graph -> ROUTE: repository_analysis\n" * 6,
        "TASK: fix python bug -> ROUTE: coding\n" * 6,
        "TASK: explain dependency graph -> ROUTE: repository_analysis\n" * 6,
    ]
    tokenizer = BPETokenizer.train(docs, vocab_size=300)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(tokenizer_path)

    split = prepare_token_splits(docs, tokenizer, val_ratio=0.2, seed=42)
    train_ds = TokenBlockDataset(split.train_tokens, seq_len=24, stride=12)
    val_ds = TokenBlockDataset(split.val_tokens, seq_len=24, stride=12)

    model_cfg = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        ffn_dim=128,
        max_seq_len=32,
        dropout=0.0,
    )
    train_cfg = TrainingConfig(
        batch_size=4,
        max_steps=45,
        learning_rate=4e-3,
        min_learning_rate=4e-4,
        warmup_steps=5,
        eval_interval=15,
        eval_batches=4,
        checkpoint_interval=45,
        use_amp=False,
        device="cpu",
        seed=42,
    )
    model = DecoderOnlyTransformer(model_cfg)
    trainer = Trainer(model, train_ds, val_ds, train_cfg, checkpoint_dir=tmp_path)
    result = trainer.train()
    assert result.best_checkpoint_path is not None

    generator = TextGenerator.from_checkpoint(
        result.best_checkpoint_path,
        tokenizer_path,
        device="cpu",
    )
    gen_out = generator.generate(
        "TASK: fix python bug ->",
        cfg=SamplingConfig(
            max_new_tokens=16,
            temperature=0.0,
            stop_sequences=("\n",),
        ),
    )
    assert gen_out.generated_tokens > 0
    assert gen_out.latency_ms > 0.0
    assert "ROUTE" in gen_out.text

    ppl = compute_perplexity(generator.model, val_ds, batch_size=4, device="cpu")
    assert ppl.perplexity >= 1.0
    assert ppl.total_tokens > 0

    cases = [
        BenchmarkCase(
            name="route_coding",
            prompt="TASK: fix python bug ->",
            expected_substrings=("ROUTE:",),
            max_new_tokens=16,
        ),
    ]
    report = run_benchmark(
        generator,
        cases,
        val_dataset=val_ds,
        sampling_cfg=SamplingConfig(temperature=0.0, stop_sequences=("\n",)),
        model_name="tiny-conductor-test",
    )
    assert report.total_cases == 1
    assert report.passed_cases == 1
    assert report.pass_rate == 1.0
    assert report.perplexity is not None
    assert report.to_dict()["model_name"] == "tiny-conductor-test"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_cuda_text_generator_and_perplexity() -> None:
    docs = [
        "def square(x: int) -> int:\n    return x * x\n" * 6,
        "def cube(x: int) -> int:\n    return x * x * x\n" * 6,
        "def double(x: int) -> int:\n    return x * 2\n" * 6,
        "def triple(x: int) -> int:\n    return x * 3\n" * 6,
    ]
    tokenizer = BPETokenizer.train(docs, vocab_size=280)
    split = prepare_token_splits(docs, tokenizer, val_ratio=0.25, seed=7)
    val_ds = TokenBlockDataset(split.val_tokens, seq_len=16, stride=8)

    cfg = TransformerConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        ffn_dim=128,
        max_seq_len=32,
    )
    model = DecoderOnlyTransformer(cfg)
    generator = TextGenerator(model, tokenizer, device="cuda")

    gen = generator.generate(
        "def square(",
        cfg=SamplingConfig(max_new_tokens=12, temperature=0.8, top_k=20, top_p=0.9, seed=42),
    )
    assert gen.device == "cuda"
    assert gen.generated_tokens <= 12
    assert gen.latency_ms > 0.0

    ppl = compute_perplexity(generator.model, val_ds, batch_size=2, device="cuda")
    assert ppl.device == "cuda"
    assert ppl.perplexity >= 1.0
