"""Unit tests for WorkspaceFileTool access guards and I/O."""

from __future__ import annotations

from pathlib import Path

import pytest

from personal_ai.agents.file_tools import WorkspaceFileTool
from personal_ai.core.exceptions import FileAccessError


def test_workspace_file_tool_read_write_and_delete(tmp_path: Path) -> None:
    """Verify safe relative read, write, and delete inside workspace root."""
    tool = WorkspaceFileTool(tmp_path)

    tool.write_text("src/app.py", "def ok() -> int:\n    return 1\n")
    assert tool.exists("src/app.py") is True
    assert tool.read_text("src/app.py") == "def ok() -> int:\n    return 1\n"

    tool.delete("src/app.py")
    assert tool.exists("src/app.py") is False


def test_workspace_file_tool_blocks_traversal_absolute_excluded_and_secrets(tmp_path: Path) -> None:
    """Verify security boundaries block traversal, absolute paths, .git, and secrets."""
    tool = WorkspaceFileTool(tmp_path)

    blocked_paths = [
        "../outside.py",
        "src/../../escape.py",
        "/etc/passwd",
        "C:/Windows/win.ini",
        ".git/config",
        ".venv/lib.py",
        ".env",
        ".env.production",
        "certs/private.pem",
        "credentials.json",
    ]
    for bad_path in blocked_paths:
        with pytest.raises(FileAccessError):
            tool.resolve(bad_path)

    # .env.example template must remain readable
    tool.write_text(".env.example", "APP_ENV=development\n")
    assert "APP_ENV" in tool.read_text(".env.example")


def test_workspace_file_tool_enforces_file_size_limit(tmp_path: Path) -> None:
    """Verify files exceeding max_file_bytes are rejected."""
    tool = WorkspaceFileTool(tmp_path, max_file_bytes=32)

    with pytest.raises(FileAccessError, match="exceeds size limit"):
        tool.write_text("big.txt", "x" * 64)
