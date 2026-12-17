"""Local and remote GitHub repository importer with path safety guards."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field

from personal_ai.core.exceptions import GitOperationError, RepositoryImportError
from personal_ai.repository.git_manager import GitManager

ImportSourceType = Literal["local", "remote"]

_SAFE_REPO_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


class ImportedRepository(BaseModel):
    """Metadata describing a registered local or cloned repository."""

    model_config = ConfigDict(frozen=True)

    name: str
    root_path: Path
    source_type: ImportSourceType
    source_reference: str
    imported_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


def _sanitize_repo_name(name: str) -> str:
    cleaned = name.strip()
    if cleaned.endswith(".git"):
        cleaned = cleaned[:-4]
    if not cleaned or not _SAFE_REPO_NAME_PATTERN.match(cleaned) or ".." in cleaned:
        raise RepositoryImportError(f"Invalid or unsafe repository name: '{name}'")
    return cleaned


def _derive_name_from_url(repo_url: str) -> str:
    parsed = urlparse(repo_url)
    path_segment = parsed.path.rstrip("/").split("/")[-1] if parsed.path else ""
    if not path_segment:
        path_segment = Path(repo_url).name
    return _sanitize_repo_name(path_segment)


def _is_within_allowed_roots(target: Path, allowed_roots: Sequence[Path]) -> bool:
    resolved_target = target.resolve()
    for root in allowed_roots:
        resolved_root = root.resolve()
        if resolved_target == resolved_root or resolved_root in resolved_target.parents:
            return True
    return False


class RepositoryImporter:
    """Imports local repositories or clones remote Git repositories safely."""

    def __init__(
        self,
        *,
        workspace_dir: Path,
        allowed_roots: Sequence[Path] | None = None,
        git_manager: GitManager | None = None,
    ) -> None:
        self._workspace_dir = workspace_dir.resolve()
        self._imported_dir = self._workspace_dir / "imported_repositories"
        self._allowed_roots = (
            tuple(root.resolve() for root in allowed_roots) if allowed_roots else None
        )
        self._git_manager = git_manager or GitManager()

    @property
    def imported_repositories_dir(self) -> Path:
        """Return directory where cloned remote repositories are stored."""
        return self._imported_dir

    def import_local(
        self,
        repo_path: Path | str,
        *,
        name: str | None = None,
    ) -> ImportedRepository:
        """Validate and register a local repository directory (read-only)."""
        resolved = Path(repo_path).resolve()
        if not resolved.exists() or not resolved.is_dir():
            raise RepositoryImportError(f"Local repository directory not found: '{resolved}'")

        if self._allowed_roots is not None and not _is_within_allowed_roots(
            resolved,
            self._allowed_roots,
        ):
            raise RepositoryImportError(
                f"Repository path '{resolved}' is outside configured allowed workspace roots."
            )

        repo_name = _sanitize_repo_name(name or resolved.name)
        return ImportedRepository(
            name=repo_name,
            root_path=resolved,
            source_type="local",
            source_reference=str(resolved),
        )

    def import_remote(
        self,
        repo_source: str,
        *,
        name: str | None = None,
        depth: int | None = 1,
        timeout_seconds: float = 60.0,
    ) -> ImportedRepository:
        """Clone a remote repository (e.g., GitHub HTTPS URL) into ``imported_repositories``."""
        repo_name = (
            _sanitize_repo_name(name) if name is not None else _derive_name_from_url(repo_source)
        )
        destination = (self._imported_dir / repo_name).resolve()
        if self._imported_dir.resolve() not in destination.parents:
            raise RepositoryImportError(
                f"Resolved clone destination '{destination}' escapes "
                "imported repositories directory."
            )

        try:
            cloned_path = self._git_manager.clone_repository(
                repo_source,
                destination,
                depth=depth,
                timeout_seconds=timeout_seconds,
            )
        except GitOperationError as exc:
            raise RepositoryImportError(
                f"Failed to import repository '{repo_source}': {exc}"
            ) from exc

        return ImportedRepository(
            name=repo_name,
            root_path=cloned_path,
            source_type="remote",
            source_reference=repo_source,
        )
