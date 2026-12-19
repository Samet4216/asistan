"""Bidirectional token vocabulary with deterministic special token IDs."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SpecialTokens:
    """Canonical special token strings reserved at fixed low IDs."""

    pad: str = "<pad>"
    unk: str = "<unk>"
    bos: str = "<bos>"
    eos: str = "<eos>"
    sep: str = "<sep>"

    def as_tuple(self) -> tuple[str, ...]:
        """Return special tokens in deterministic ID order."""
        return (self.pad, self.unk, self.bos, self.eos, self.sep)


class Vocabulary:
    """Bidirectional mapping between token strings and integer IDs."""

    def __init__(
        self,
        tokens: Iterable[str] = (),
        *,
        special_tokens: SpecialTokens | None = None,
    ) -> None:
        self._special = special_tokens or SpecialTokens()
        self._id_to_token: list[str] = []
        self._token_to_id: dict[str, int] = {}

        for sp_tok in self._special.as_tuple():
            self.add_token(sp_tok)
        for tok in tokens:
            self.add_token(tok)

    @property
    def special_tokens(self) -> SpecialTokens:
        """Return the special token registry."""
        return self._special

    @property
    def pad_id(self) -> int:
        return self._token_to_id[self._special.pad]

    @property
    def unk_id(self) -> int:
        return self._token_to_id[self._special.unk]

    @property
    def bos_id(self) -> int:
        return self._token_to_id[self._special.bos]

    @property
    def eos_id(self) -> int:
        return self._token_to_id[self._special.eos]

    @property
    def sep_id(self) -> int:
        return self._token_to_id[self._special.sep]

    @property
    def special_ids(self) -> frozenset[int]:
        """Return set of all reserved special token IDs."""
        return frozenset(self._token_to_id[tok] for tok in self._special.as_tuple())

    def __len__(self) -> int:
        return len(self._id_to_token)

    def __contains__(self, token: str) -> bool:
        return token in self._token_to_id

    def add_token(self, token: str) -> int:
        """Add ``token`` if absent and return its integer ID."""
        existing = self._token_to_id.get(token)
        if existing is not None:
            return existing
        new_id = len(self._id_to_token)
        self._id_to_token.append(token)
        self._token_to_id[token] = new_id
        return new_id

    def token_to_id(self, token: str) -> int:
        """Look up integer ID for ``token``, falling back to ``unk_id``."""
        return self._token_to_id.get(token, self.unk_id)

    def id_to_token(self, token_id: int) -> str:
        """Look up token string for ``token_id`` or raise ``ValueError``."""
        if token_id < 0 or token_id >= len(self._id_to_token):
            raise ValueError(f"Token ID {token_id} out of range [0, {len(self._id_to_token) - 1}].")
        return self._id_to_token[token_id]

    def to_dict(self) -> dict[str, Any]:
        """Serialize vocabulary to a JSON-compatible dictionary."""
        return {
            "special_tokens": {
                "pad": self._special.pad,
                "unk": self._special.unk,
                "bos": self._special.bos,
                "eos": self._special.eos,
                "sep": self._special.sep,
            },
            "tokens": list(self._id_to_token),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Vocabulary:
        """Reconstruct a ``Vocabulary`` from a serialized dictionary."""
        raw_special = data.get("special_tokens", {})
        special = SpecialTokens(
            pad=str(raw_special.get("pad", "<pad>")),
            unk=str(raw_special.get("unk", "<unk>")),
            bos=str(raw_special.get("bos", "<bos>")),
            eos=str(raw_special.get("eos", "<eos>")),
            sep=str(raw_special.get("sep", "<sep>")),
        )
        tokens = [str(tok) for tok in data.get("tokens", [])]
        return cls(tokens=tokens, special_tokens=special)

    def save(self, path: Path) -> None:
        """Write vocabulary JSON to ``path``."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Vocabulary:
        """Load a vocabulary JSON file from ``path``."""
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Vocabulary file '{path}' must contain a JSON object.")
        return cls.from_dict(data)
