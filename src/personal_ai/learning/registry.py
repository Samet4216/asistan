"""Benchmark-gated Model Version Registry with rollback support (Milestone A7)."""

from __future__ import annotations

import json
import os
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from personal_ai.core.exceptions import PersonalAIError


class ModelRegistryError(PersonalAIError):
    """Raised when model registration, benchmark gating, or rollback fails."""


class ModelVersionEntry(BaseModel):
    """Metadata and benchmark scores for one trained custom model checkpoint."""

    model_config = ConfigDict(frozen=True)

    version_id: str = Field(min_length=1)
    checkpoint_path: str = Field(min_length=1)
    tokenizer_path: str = Field(min_length=1)
    benchmark_pass_rate: float = Field(ge=0.0, le=1.0)
    val_perplexity: float = Field(ge=1.0)
    notes: str = ""
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class _RegistryManifest(BaseModel):
    active_version_id: str | None = None
    previous_version_id: str | None = None
    versions: dict[str, ModelVersionEntry] = Field(default_factory=dict)


class ModelVersionRegistry:
    """Tracks custom Transformer versions, gates promotion by benchmark, and supports rollback."""

    def __init__(self, manifest_path: Path | str) -> None:
        self._path = Path(manifest_path).resolve()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        if not self._path.exists():
            self._save(_RegistryManifest())

    def _load(self) -> _RegistryManifest:
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        return _RegistryManifest.model_validate(raw)

    def _save(self, manifest: _RegistryManifest) -> None:
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(
            json.dumps(manifest.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        os.replace(tmp, self._path)

    def register(self, entry: ModelVersionEntry) -> ModelVersionEntry:
        """Register a newly evaluated checkpoint version without activating it."""
        manifest = self._load()
        if entry.version_id in manifest.versions:
            raise ModelRegistryError(f"Model version '{entry.version_id}' is already registered.")
        manifest.versions[entry.version_id] = entry
        self._save(manifest)
        return entry

    def get_active(self) -> ModelVersionEntry | None:
        """Return the currently active model version, if any."""
        manifest = self._load()
        if manifest.active_version_id is None:
            return None
        return manifest.versions.get(manifest.active_version_id)

    def get_previous(self) -> ModelVersionEntry | None:
        """Return the preserved rollback checkpoint version, if any."""
        manifest = self._load()
        if manifest.previous_version_id is None:
            return None
        return manifest.versions.get(manifest.previous_version_id)

    def promote(
        self,
        version_id: str,
        *,
        min_pass_rate: float = 0.8,
        max_perplexity: float | None = None,
    ) -> ModelVersionEntry:
        """Promote ``version_id`` only if it passes benchmark gates; preserve rollback version."""
        manifest = self._load()
        candidate = manifest.versions.get(version_id)
        if candidate is None:
            raise ModelRegistryError(f"Model version '{version_id}' is not registered.")

        if candidate.benchmark_pass_rate < min_pass_rate:
            raise ModelRegistryError(
                f"Cannot promote '{version_id}': benchmark_pass_rate "
                f"({candidate.benchmark_pass_rate:.2f}) < required ({min_pass_rate:.2f})."
            )
        if max_perplexity is not None and candidate.val_perplexity > max_perplexity:
            raise ModelRegistryError(
                f"Cannot promote '{version_id}': val_perplexity "
                f"({candidate.val_perplexity:.2f}) > max allowed ({max_perplexity:.2f})."
            )

        if manifest.active_version_id is not None and manifest.active_version_id != version_id:
            manifest.previous_version_id = manifest.active_version_id
        manifest.active_version_id = version_id
        self._save(manifest)
        return candidate

    def rollback(self) -> ModelVersionEntry:
        """Restore the previously active working model checkpoint."""
        manifest = self._load()
        if manifest.previous_version_id is None:
            raise ModelRegistryError("No previous working model version available for rollback.")
        target = manifest.versions.get(manifest.previous_version_id)
        if target is None:
            raise ModelRegistryError(
                f"Rollback target '{manifest.previous_version_id}' missing from registry."
            )

        old_active = manifest.active_version_id
        manifest.active_version_id = manifest.previous_version_id
        manifest.previous_version_id = old_active
        self._save(manifest)
        return target
