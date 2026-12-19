"""Workspace-scoped file access tool with traversal and secret-file guards."""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from personal_ai.core.exceptions import FileAccessError
from personal_ai.repository.analyzer import EXCLUDED_DIRECTORIES, is_secret_file


class WorkspaceFileTool:
    """Reads and writes files strictly inside a single repository root."""

    def __init__(self, root: Path, *, max_file_bytes: int = 512_000) -> None:
        resolved = root.resolve()
        if not resolved.is_dir():
            raise FileAccessError(f"Workspace root is not a directory: '{resolved}'")
        self._root = resolved
        self._max_file_bytes = max_file_bytes

    @property
    def root(self) -> Path:
        """Return the resolved workspace root."""
        return self._root

    def resolve(self, relative_path: str) -> Path:
        """Resolve ``relative_path`` inside the root or raise ``FileAccessError``."""
        cleaned = relative_path.strip().strip("`'\"").replace("\\", "/")
        if not cleaned:
            raise FileAccessError("Empty file path is not allowed.")

        pure = PurePosixPath(cleaned)
        if pure.is_absolute() or (len(cleaned) > 1 and cleaned[1] == ":"):
            raise FileAccessError(f"Absolute paths are not allowed: '{relative_path}'")
        if any(part == ".." for part in pure.parts):
            raise FileAccessError(f"Parent directory traversal is not allowed: '{relative_path}'")
        if any(part in EXCLUDED_DIRECTORIES for part in pure.parts):
            raise FileAccessError(f"Access to excluded directory is not allowed: '{relative_path}'")

        candidate = (self._root / Path(*pure.parts)).resolve()
        if candidate != self._root and self._root not in candidate.parents:
            raise FileAccessError(f"Path escapes workspace root: '{relative_path}'")
        if is_secret_file(candidate):
            raise FileAccessError(f"Access to secret/credential file is blocked: '{relative_path}'")
        return candidate

    def to_relative(self, path: Path) -> str:
        """Convert an absolute path inside the root into a POSIX relative path."""
        return path.resolve().relative_to(self._root).as_posix()

    def exists(self, relative_path: str) -> bool:
        """Return True if ``relative_path`` is an existing file."""
        return self.resolve(relative_path).is_file()

    def read_text(self, relative_path: str) -> str:
        """Read a UTF-8 text file preserving its original line endings."""
        target = self.resolve(relative_path)
        if not target.is_file():
            raise FileAccessError(f"File not found: '{relative_path}'")
        size = target.stat().st_size
        if size > self._max_file_bytes:
            raise FileAccessError(
                f"File '{relative_path}' exceeds size limit "
                f"({size} > {self._max_file_bytes} bytes)."
            )
        try:
            return target.read_bytes().decode("utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise FileAccessError(f"Unable to read '{relative_path}': {exc}") from exc

    def write_text(self, relative_path: str, content: str) -> None:
        """Write UTF-8 text exactly as given (no newline translation)."""
        target = self.resolve(relative_path)
        encoded = content.encode("utf-8")
        if len(encoded) > self._max_file_bytes:
            raise FileAccessError(
                f"Refusing to write '{relative_path}': content exceeds size limit."
            )
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(encoded)
        except OSError as exc:
            raise FileAccessError(f"Unable to write '{relative_path}': {exc}") from exc

    def delete(self, relative_path: str) -> None:
        """Delete a file inside the workspace (used only for transactional rollback)."""
        target = self.resolve(relative_path)
        try:
            if target.is_file():
                target.unlink()
        except OSError as exc:
            raise FileAccessError(f"Unable to delete '{relative_path}': {exc}") from exc
