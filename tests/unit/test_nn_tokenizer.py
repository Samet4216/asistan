"""Unit tests for Milestone B1: Vocabulary and from-scratch Byte-Level BPE Tokenizer."""

from __future__ import annotations

from pathlib import Path

import pytest

from neural_network.tokenizer import BPETokenizer, Vocabulary


def test_vocabulary_special_tokens_and_serialization(tmp_path: Path) -> None:
    """Verify fixed special token IDs, unknown fallback, and JSON save/load."""
    vocab = Vocabulary(tokens=["alpha", "beta", "alpha"])

    assert vocab.pad_id == 0
    assert vocab.unk_id == 1
    assert vocab.bos_id == 2
    assert vocab.eos_id == 3
    assert vocab.sep_id == 4
    assert len(vocab) == 7  # 5 special + 2 unique tokens
    assert vocab.token_to_id("missing") == vocab.unk_id

    vocab_path = tmp_path / "vocab.json"
    vocab.save(vocab_path)
    loaded = Vocabulary.load(vocab_path)
    assert len(loaded) == len(vocab)
    assert loaded.token_to_id("beta") == vocab.token_to_id("beta")

    with pytest.raises(ValueError, match="out of range"):
        loaded.id_to_token(999)


def test_bpe_tokenizer_trains_compresses_and_roundtrips_turkish_and_code(tmp_path: Path) -> None:
    """Verify Byte-Level BPE learns merges and losslessly roundtrips Turkish + Python code."""
    corpus = [
        "def train_step(model, optimizer, loss_fn):\n    loss.backward()\n    optimizer.step()\n",
        "def train_step(model, optimizer, loss_fn):\n    optimizer.zero_grad()\n",
        "Derin öğrenme ve yapay sinir ağları için gradyan kontrolü çok önemlidir.\n",  # noqa: RUF001
        "Derin öğrenme modelleri için tokenizer ve Transformer eğitimi yapıyoruz.\n",  # noqa: RUF001
        "class Orchestrator:\n"
        "    def route(self, task_type: str) -> str:\n"
        "        return task_type\n",
    ] * 4

    tokenizer = BPETokenizer.train(corpus, vocab_size=340, min_frequency=2)

    assert tokenizer.vocab_size <= 340
    assert tokenizer.num_merges > 20

    # Compression check: trained BPE must use fewer tokens than raw UTF-8 bytes on corpus text.
    sample_code = "def train_step(model, optimizer):\n    optimizer.step()\n"
    encoded_code = tokenizer.encode(sample_code)
    assert len(encoded_code) < len(sample_code.encode("utf-8"))
    assert tokenizer.decode(encoded_code) == sample_code

    # Lossless Turkish + unseen characters roundtrip (zero <unk> tokens).
    unseen_turkish = "Öğrenme hızı (lr=3e-4): ğüşıöçĞÜŞİÖÇ — beklenmeyen karakter!"  # noqa: RUF001
    encoded_tr = tokenizer.encode(unseen_turkish)
    assert tokenizer.unk_id not in encoded_tr
    assert tokenizer.decode(encoded_tr) == unseen_turkish

    # Save & reload must reproduce exact token IDs.
    tok_path = tmp_path / "bpe_tokenizer.json"
    tokenizer.save(tok_path)
    reloaded = BPETokenizer.load(tok_path)
    assert reloaded.encode(sample_code) == encoded_code
    assert reloaded.decode(reloaded.encode(unseen_turkish)) == unseen_turkish


def test_bpe_tokenizer_special_tokens_and_batch_padding() -> None:
    """Verify BOS/EOS insertion, special-token skipping, truncation, and right-padding."""
    tokenizer = BPETokenizer.train(["routing coding math debugging"] * 3, vocab_size=280)

    ids = tokenizer.encode("coding", add_bos=True, add_eos=True)
    assert ids[0] == tokenizer.bos_id
    assert ids[-1] == tokenizer.eos_id
    assert tokenizer.decode(ids, skip_special_tokens=True) == "coding"
    assert "<bos>" in tokenizer.decode(ids, skip_special_tokens=False)
    assert "<eos>" in tokenizer.decode(ids, skip_special_tokens=False)

    batch = tokenizer.encode_batch(
        ["coding", "routing coding math debugging"],
        add_bos=True,
        pad=True,
        max_length=8,
    )
    assert len(batch) == 2
    assert len(batch[0]) == 8
    assert len(batch[1]) == 8
    assert batch[0][-1] == tokenizer.pad_id


def test_bpe_tokenizer_rejects_too_small_vocab_size() -> None:
    """Verify vocab_size smaller than special + 256 byte tokens raises ValueError."""
    with pytest.raises(ValueError, match="at least 261"):
        BPETokenizer.train(["hello"], vocab_size=100)
