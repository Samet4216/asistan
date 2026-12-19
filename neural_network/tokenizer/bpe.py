"""From-scratch Byte-Level Byte Pair Encoding (BPE) algorithm.

Operates on raw UTF-8 byte sequences (256 base byte tokens) so arbitrary English,
Turkish, and source code text encodes and decodes 100% losslessly with zero <unk>
tokens on valid UTF-8 input.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from neural_network.tokenizer.vocabulary import SpecialTokens, Vocabulary

# Splits text into word/number/punctuation/whitespace chunks before byte-level BPE
# so merges stay meaningful without crossing unrelated word boundaries.
_PRETOKENIZE_PATTERN = re.compile(r"\s+|\w+|[^\w\s]+", re.UNICODE)


def _byte_token(byte_val: int) -> str:
    """Represent a single raw byte (0..255) as a canonical hex token."""
    return f"{byte_val:02x}"


def _token_to_bytes(token: str) -> bytes:
    """Convert a concatenated hex byte token back into raw bytes."""
    return bytes.fromhex(token)


def _merge_sequence(seq: tuple[str, ...], pair: tuple[str, str], merged: str) -> tuple[str, ...]:
    """Replace all non-overlapping occurrences of ``pair`` in ``seq`` with ``merged``."""
    out: list[str] = []
    idx = 0
    length = len(seq)
    left, right = pair
    while idx < length:
        if idx + 1 < length and seq[idx] == left and seq[idx + 1] == right:
            out.append(merged)
            idx += 2
        else:
            out.append(seq[idx])
            idx += 1
    return tuple(out)


class ByteLevelBPE:
    """Byte-Level BPE model holding a Vocabulary and ordered merge rules."""

    def __init__(
        self,
        *,
        vocab: Vocabulary,
        merges: Sequence[tuple[str, str]] = (),
    ) -> None:
        self._vocab = vocab
        self._merges: tuple[tuple[str, str], ...] = tuple(merges)
        self._merge_ranks: dict[tuple[str, str], int] = {
            pair: rank for rank, pair in enumerate(self._merges)
        }

    @property
    def vocab(self) -> Vocabulary:
        """Return the underlying Vocabulary."""
        return self._vocab

    @property
    def merges(self) -> tuple[tuple[str, str], ...]:
        """Return ordered BPE merge pairs."""
        return self._merges

    @classmethod
    def train(
        cls,
        texts: Sequence[str],
        *,
        vocab_size: int = 512,
        min_frequency: int = 2,
        special_tokens: SpecialTokens | None = None,
    ) -> ByteLevelBPE:
        """Train a Byte-Level BPE model from scratch on ``texts``."""
        special = special_tokens or SpecialTokens()
        base_tokens = [_byte_token(b) for b in range(256)]
        vocab = Vocabulary(tokens=base_tokens, special_tokens=special)

        min_valid_size = len(vocab)
        if vocab_size < min_valid_size:
            raise ValueError(
                f"vocab_size must be at least {min_valid_size} "
                f"(5 special + 256 base byte tokens), got {vocab_size}."
            )
        if min_frequency < 1:
            raise ValueError(f"min_frequency must be >= 1, got {min_frequency}.")

        # Build frequency table of pre-tokenized byte-token tuples.
        word_freqs: Counter[tuple[str, ...]] = Counter()
        for text in texts:
            for chunk in _PRETOKENIZE_PATTERN.findall(text):
                raw_bytes = chunk.encode("utf-8")
                if raw_bytes:
                    word_freqs[tuple(_byte_token(b) for b in raw_bytes)] += 1

        merges: list[tuple[str, str]] = []
        max_merges = vocab_size - len(vocab)

        for _ in range(max_merges):
            pair_counts: Counter[tuple[str, str]] = Counter()
            for seq, freq in word_freqs.items():
                if len(seq) < 2:
                    continue
                for i in range(len(seq) - 1):
                    pair_counts[(seq[i], seq[i + 1])] += freq

            if not pair_counts:
                break

            # Deterministic tie-breaking: highest frequency, then lexicographically smallest pair.
            best_pair, best_count = min(
                pair_counts.items(),
                key=lambda item: (-item[1], item[0]),
            )
            if best_count < min_frequency:
                break

            merged_token = best_pair[0] + best_pair[1]
            vocab.add_token(merged_token)
            merges.append(best_pair)

            updated: Counter[tuple[str, ...]] = Counter()
            for seq, freq in word_freqs.items():
                updated[_merge_sequence(seq, best_pair, merged_token)] += freq
            word_freqs = updated

        return cls(vocab=vocab, merges=merges)

    def _encode_chunk_bytes(self, raw_bytes: bytes) -> list[int]:
        if not raw_bytes:
            return []
        tokens = tuple(_byte_token(b) for b in raw_bytes)

        while len(tokens) >= 2:
            best_rank: int | None = None
            best_pair: tuple[str, str] | None = None
            for i in range(len(tokens) - 1):
                pair = (tokens[i], tokens[i + 1])
                rank = self._merge_ranks.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            tokens = _merge_sequence(tokens, best_pair, best_pair[0] + best_pair[1])

        return [self._vocab.token_to_id(tok) for tok in tokens]

    def encode_text(self, text: str) -> list[int]:
        """Encode a UTF-8 string into BPE token IDs."""
        ids: list[int] = []
        for chunk in _PRETOKENIZE_PATTERN.findall(text):
            ids.extend(self._encode_chunk_bytes(chunk.encode("utf-8")))
        return ids

    def decode_ids(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        """Decode token IDs back into a UTF-8 string."""
        special_ids = self._vocab.special_ids
        byte_buffer = bytearray()
        parts: list[str] = []

        def _flush_bytes() -> None:
            if byte_buffer:
                parts.append(byte_buffer.decode("utf-8", errors="replace"))
                byte_buffer.clear()

        for token_id in token_ids:
            if token_id in special_ids:
                if not skip_special_tokens:
                    _flush_bytes()
                    parts.append(self._vocab.id_to_token(token_id))
                continue
            token_str = self._vocab.id_to_token(token_id)
            byte_buffer.extend(_token_to_bytes(token_str))

        _flush_bytes()
        return "".join(parts)

    def to_dict(self) -> dict[str, Any]:
        """Serialize BPE vocabulary and merges to a dictionary."""
        return {
            "type": "byte_level_bpe",
            "version": 1,
            "vocabulary": self._vocab.to_dict(),
            "merges": [[left, right] for left, right in self._merges],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ByteLevelBPE:
        """Reconstruct a ``ByteLevelBPE`` model from a serialized dictionary."""
        vocab = Vocabulary.from_dict(data["vocabulary"])
        merges = [(str(pair[0]), str(pair[1])) for pair in data.get("merges", [])]
        return cls(vocab=vocab, merges=merges)

    def save(self, path: Path) -> None:
        """Persist trained BPE model to JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ByteLevelBPE:
        """Load a trained BPE model from JSON."""
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"BPE file '{path}' must contain a JSON object.")
        return cls.from_dict(data)
