"""Dataset loading, train/validation splitting, and packed token blocks (Milestone B4)."""

from __future__ import annotations

import json
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from neural_network.tokenizer import BPETokenizer

_IGNORED_DIRS = frozenset(
    {".git", ".venv", "__pycache__", ".mypy_cache", ".ruff_cache", "node_modules"}
)
_SECRET_FILENAMES = frozenset({".env", "credentials.json", "secrets.yaml", "secrets.yml"})
_SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx")


def _is_secret_or_ignored_file(path: Path) -> bool:
    name_lower = path.name.lower()
    if name_lower in _SECRET_FILENAMES:
        return True
    if name_lower.startswith(".env.") and name_lower not in {".env.example", ".env.template"}:
        return True
    return name_lower.endswith(_SECRET_SUFFIXES)


def load_text_corpus(
    paths: Sequence[Path],
    *,
    extensions: tuple[str, ...] = (".py", ".md", ".txt"),
    max_file_bytes: int = 512_000,
) -> list[str]:
    """Load UTF-8 text documents from files or directories while skipping secrets and caches."""
    ext_set = {ext.lower() for ext in extensions}
    documents: list[str] = []

    for root in paths:
        if not root.exists():
            raise FileNotFoundError(f"Corpus path does not exist: {root}")
        candidates = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())

        for file_path in candidates:
            if any(part in _IGNORED_DIRS for part in file_path.parts):
                continue
            if _is_secret_or_ignored_file(file_path):
                continue
            if file_path.suffix.lower() not in ext_set:
                continue
            if file_path.stat().st_size > max_file_bytes:
                continue
            try:
                text = file_path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            if text.strip():
                documents.append(text)

    return documents


def load_jsonl_corpus(path: Path) -> list[str]:
    """Load real training documents from a UTF-8 JSONL file.

    Supported record schemas per line:
      - ``{"text": "..."}``
      - ``{"prompt": "...", "response": "..."}``
      - ``{"instruction": "...", "output": "..."}``
      - ``{"question": "...", "answer": "..."}``
    """
    if not path.exists():
        raise FileNotFoundError(f"JSONL corpus file does not exist: {path}")

    documents: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
            if not isinstance(obj, dict):
                continue

            text_val = obj.get("text")
            if isinstance(text_val, str) and text_val.strip():
                documents.append(text_val.strip())
                continue

            for user_key, asst_key in (
                ("prompt", "response"),
                ("instruction", "output"),
                ("question", "answer"),
            ):
                u = obj.get(user_key)
                a = obj.get(asst_key)
                if isinstance(u, str) and isinstance(a, str) and u.strip() and a.strip():
                    documents.append(f"USER: {u.strip()}\nASSISTANT: {a.strip()}\n")
                    break

    return documents


@dataclass(frozen=True)
class DatasetSplit:
    """Strictly separated training and validation token streams."""

    train_tokens: tuple[int, ...]
    val_tokens: tuple[int, ...]
    train_doc_count: int
    val_doc_count: int

    @property
    def total_tokens(self) -> int:
        return len(self.train_tokens) + len(self.val_tokens)


def prepare_token_splits(
    documents: Sequence[str],
    tokenizer: BPETokenizer,
    *,
    val_ratio: float = 0.1,
    seed: int = 42,
    add_eos: bool = True,
) -> DatasetSplit:
    """Split documents deterministically into disjoint train/val streams before tokenization."""
    if not (0.0 < val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}.")

    non_empty = [doc for doc in documents if doc.strip()]
    if len(non_empty) < 2:
        raise ValueError(f"At least 2 non-empty documents are required, got {len(non_empty)}.")

    indices = list(range(len(non_empty)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    val_count = max(1, round(len(non_empty) * val_ratio))
    if val_count >= len(non_empty):
        val_count = len(non_empty) - 1

    val_indices = set(indices[:val_count])
    train_docs = [non_empty[i] for i in indices[val_count:]]
    val_docs = [non_empty[i] for i in indices if i in val_indices]

    train_stream: list[int] = []
    for doc in train_docs:
        train_stream.extend(tokenizer.encode(doc, add_eos=add_eos))

    val_stream: list[int] = []
    for doc in val_docs:
        val_stream.extend(tokenizer.encode(doc, add_eos=add_eos))

    return DatasetSplit(
        train_tokens=tuple(train_stream),
        val_tokens=tuple(val_stream),
        train_doc_count=len(train_docs),
        val_doc_count=len(val_docs),
    )


class TokenBlockDataset:
    """Next-token language modeling dataset over a flat token stream.

    Each item ``i`` yields ``(input_ids, target_ids)`` of length ``seq_len``, where
    ``target_ids[t] == input_ids[t + 1]`` in the underlying token stream.
    """

    def __init__(
        self,
        tokens: Sequence[int],
        *,
        seq_len: int,
        stride: int | None = None,
    ) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}.")
        effective_stride = seq_len if stride is None else stride
        if effective_stride < 1:
            raise ValueError(f"stride must be >= 1, got {effective_stride}.")
        if len(tokens) < seq_len + 1:
            raise ValueError(
                f"Token stream length ({len(tokens)}) must be >= seq_len + 1 ({seq_len + 1})."
            )

        self._tokens = list(tokens)
        self.seq_len = seq_len
        self.stride = effective_stride
        self._starts = list(range(0, len(self._tokens) - seq_len, self.stride))

    def __len__(self) -> int:
        return len(self._starts)

    def __getitem__(self, index: int) -> tuple[list[int], list[int]]:
        start = self._starts[index]
        inputs = self._tokens[start : start + self.seq_len]
        targets = self._tokens[start + 1 : start + self.seq_len + 1]
        return inputs, targets

    def iter_batches(
        self,
        *,
        batch_size: int,
        shuffle: bool = True,
        seed: int = 42,
        drop_last: bool = False,
    ) -> Iterator[tuple[list[list[int]], list[list[int]]]]:
        """Yield ``(input_batch, target_batch)`` lists of shape ``[B, seq_len]``."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

        order = list(range(len(self)))
        if shuffle:
            random.Random(seed).shuffle(order)

        for offset in range(0, len(order), batch_size):
            batch_indices = order[offset : offset + batch_size]
            if drop_last and len(batch_indices) < batch_size:
                break
            inputs: list[list[int]] = []
            targets: list[list[int]] = []
            for idx in batch_indices:
                x, y = self[idx]
                inputs.append(x)
                targets.append(y)
            yield inputs, targets
