"""High-level Tokenizer facade supporting normalization, batching, and persistence."""

from __future__ import annotations

import unicodedata
from collections.abc import Sequence
from pathlib import Path

from neural_network.tokenizer.bpe import ByteLevelBPE
from neural_network.tokenizer.vocabulary import SpecialTokens, Vocabulary


def normalize_text(text: str) -> str:
    """Apply lossless Unicode NFC normalization and unify CRLF to LF."""
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n"))


class BPETokenizer:
    """User-facing BPE tokenizer for Track B training and inference pipelines."""

    def __init__(self, bpe: ByteLevelBPE, *, normalize: bool = True) -> None:
        self._bpe = bpe
        self._normalize = normalize

    @classmethod
    def train(
        cls,
        texts: Sequence[str],
        *,
        vocab_size: int = 512,
        min_frequency: int = 2,
        normalize: bool = True,
        special_tokens: SpecialTokens | None = None,
    ) -> BPETokenizer:
        """Train a new ``BPETokenizer`` from scratch on ``texts``."""
        prepared = [normalize_text(t) for t in texts] if normalize else list(texts)
        bpe = ByteLevelBPE.train(
            prepared,
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=special_tokens,
        )
        return cls(bpe, normalize=normalize)

    @property
    def vocab(self) -> Vocabulary:
        return self._bpe.vocab

    @property
    def vocab_size(self) -> int:
        return len(self._bpe.vocab)

    @property
    def num_merges(self) -> int:
        return len(self._bpe.merges)

    @property
    def pad_id(self) -> int:
        return self._bpe.vocab.pad_id

    @property
    def unk_id(self) -> int:
        return self._bpe.vocab.unk_id

    @property
    def bos_id(self) -> int:
        return self._bpe.vocab.bos_id

    @property
    def eos_id(self) -> int:
        return self._bpe.vocab.eos_id

    @property
    def sep_id(self) -> int:
        return self._bpe.vocab.sep_id

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> list[int]:
        """Encode ``text`` into integer token IDs with optional BOS/EOS markers."""
        prepared = normalize_text(text) if self._normalize else text
        ids = self._bpe.encode_text(prepared)
        if add_bos:
            ids = [self.bos_id, *ids]
        if add_eos:
            ids = [*ids, self.eos_id]
        return ids

    def decode(
        self,
        token_ids: Sequence[int],
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode integer token IDs back into a string."""
        return self._bpe.decode_ids(token_ids, skip_special_tokens=skip_special_tokens)

    def encode_batch(
        self,
        texts: Sequence[str],
        *,
        add_bos: bool = False,
        add_eos: bool = False,
        pad: bool = False,
        max_length: int | None = None,
    ) -> list[list[int]]:
        """Encode multiple texts with optional truncation and right-padding."""
        encoded = [self.encode(text, add_bos=add_bos, add_eos=add_eos) for text in texts]
        if max_length is not None:
            if max_length < 1:
                raise ValueError(f"max_length must be >= 1, got {max_length}.")
            encoded = [seq[:max_length] for seq in encoded]

        if not pad or not encoded:
            return encoded

        target_len = max_length if max_length is not None else max(len(seq) for seq in encoded)
        return [seq + [self.pad_id] * max(0, target_len - len(seq)) for seq in encoded]

    def save(self, path: Path) -> None:
        """Save tokenizer model JSON to ``path``."""
        self._bpe.save(path)

    @classmethod
    def load(cls, path: Path, *, normalize: bool = True) -> BPETokenizer:
        """Load a saved ``BPETokenizer`` from JSON."""
        return cls(ByteLevelBPE.load(path), normalize=normalize)
