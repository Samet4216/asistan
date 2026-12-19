"""Unit tests for Milestones B2 & B3: Decoder-Only Transformer, causal masking, and CUDA."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from neural_network.architecture import (  # noqa: E402
    DecoderOnlyTransformer,
    MultiHeadCausalSelfAttention,
    SinusoidalPositionalEncoding,
    TransformerConfig,
)


def test_transformer_config_validation_and_exact_parameter_count() -> None:
    """Verify analytical parameter count matches actual model parameters (tied & untied)."""
    for tied in (True, False):
        cfg = TransformerConfig(
            vocab_size=320,
            hidden_dim=64,
            num_layers=2,
            num_heads=4,
            ffn_dim=172,
            max_seq_len=32,
            tie_word_embeddings=tied,
        )
        model = DecoderOnlyTransformer(cfg)
        assert model.count_parameters() == cfg.estimate_parameter_count()

    with pytest.raises(ValueError, match="divisible by num_heads"):
        TransformerConfig(hidden_dim=65, num_heads=4)
    with pytest.raises(ValueError, match="even for RoPE"):
        TransformerConfig(hidden_dim=12, num_heads=4)


def test_causal_attention_mask_strictly_zeros_future_weights() -> None:
    """Verify attention weights strictly vanish on upper-triangular future positions."""
    cfg = TransformerConfig(
        vocab_size=64,
        hidden_dim=32,
        num_layers=1,
        num_heads=4,
        ffn_dim=64,
        max_seq_len=16,
    )
    attn = MultiHeadCausalSelfAttention(cfg)
    attn.eval()

    x = torch.randn(2, 10, cfg.hidden_dim)
    out, weights = attn(x, return_attention_weights=True)

    assert out.shape == (2, 10, cfg.hidden_dim)
    assert weights is not None
    assert weights.shape == (2, 4, 10, 10)

    # Every row sums to 1.0
    row_sums = weights.sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5)

    # Every future entry (j > i) is strictly 0.0
    upper_mask = torch.triu(torch.ones(10, 10, dtype=torch.bool), diagonal=1)
    future_weights = weights[:, :, upper_mask]
    assert torch.all(future_weights == 0.0)


def test_decoder_strict_causal_invariance_to_future_tokens() -> None:
    """Perturbing future tokens must have zero effect on earlier position logits."""
    torch.manual_seed(0)
    cfg = TransformerConfig(
        vocab_size=128,
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        ffn_dim=128,
        max_seq_len=32,
    )
    model = DecoderOnlyTransformer(cfg)
    model.eval()

    seq_a = torch.randint(0, cfg.vocab_size, (2, 12))
    seq_b = seq_a.clone()
    seq_b[:, 6:] = (seq_b[:, 6:] + 17) % cfg.vocab_size  # perturb positions 6..11

    with torch.no_grad():
        logits_a, _ = model(seq_a)
        logits_b, _ = model(seq_b)

    # Positions 0..5 must be completely unaffected by changes at positions 6..11.
    assert torch.allclose(logits_a[:, :6, :], logits_b[:, :6, :], atol=1e-5)
    # Later positions must differ.
    assert not torch.allclose(logits_a[:, 6:, :], logits_b[:, 6:, :], atol=1e-4)


def test_decoder_loss_gradients_and_autoregressive_generation() -> None:
    """Verify initial loss scale, finite gradients on all params, and generation shape."""
    torch.manual_seed(42)
    cfg = TransformerConfig(
        vocab_size=128,
        hidden_dim=64,
        num_layers=2,
        num_heads=4,
        ffn_dim=128,
        max_seq_len=16,
    )
    model = DecoderOnlyTransformer(cfg)

    input_ids = torch.randint(0, cfg.vocab_size, (2, 12))
    targets = torch.randint(0, cfg.vocab_size, (2, 12))

    logits, loss = model(input_ids, targets=targets)
    assert logits.shape == (2, 12, cfg.vocab_size)
    assert loss is not None
    # Random init loss should be near ln(vocab_size) ~= 4.85
    expected_ln_v = math.log(cfg.vocab_size)
    assert abs(float(loss.item()) - expected_ln_v) < 1.5

    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient in {name}"

    # Generation respects sliding context window even past max_seq_len.
    prompt = torch.randint(0, cfg.vocab_size, (1, 14))
    generated = model.generate(prompt, max_new_tokens=6, temperature=0.0)
    assert generated.shape == (1, 20)


def test_sinusoidal_positional_encoding_shape() -> None:
    """Verify SinusoidalPositionalEncoding preserves input shape and dtype."""
    pe = SinusoidalPositionalEncoding(hidden_dim=32, max_seq_len=16)
    x = torch.zeros(2, 10, 32)
    out = pe(x)
    assert out.shape == (2, 10, 32)
    assert not torch.allclose(out[:, 0, :], out[:, 1, :])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU not available")
def test_decoder_cuda_forward_backward_and_vram_budget() -> None:
    """Verify forward/backward pass runs on RTX 4050 CUDA well within 6 GB VRAM."""
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)

    cfg = TransformerConfig(
        vocab_size=512,
        hidden_dim=256,
        num_layers=4,
        num_heads=4,
        ffn_dim=684,
        max_seq_len=128,
    )
    model = DecoderOnlyTransformer(cfg).to(device)
    input_ids = torch.randint(0, cfg.vocab_size, (2, 64), device=device)
    targets = torch.randint(0, cfg.vocab_size, (2, 64), device=device)

    logits, loss = model(input_ids, targets=targets)
    assert logits.is_cuda
    assert loss is not None
    loss.backward()
    torch.cuda.synchronize(device)

    peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0**2)
    assert peak_vram_mb < 512.0, f"Unexpectedly high VRAM: {peak_vram_mb:.1f} MB"
