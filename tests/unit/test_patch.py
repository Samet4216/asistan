"""Unit tests for SEARCH/REPLACE block parsing, transactional patch, and rollback."""

from __future__ import annotations

from pathlib import Path

import pytest

from personal_ai.agents.file_tools import WorkspaceFileTool
from personal_ai.agents.patch import (
    apply_edits,
    parse_edit_blocks,
    rollback_patch,
)
from personal_ai.core.exceptions import PatchApplyError


def test_parse_edit_blocks_handles_plain_and_fenced_blocks() -> None:
    """Verify parser extracts multiple SEARCH/REPLACE blocks from model output."""
    raw = (
        "Here are the edits:\n\n"
        "FILE: src/calc.py\n"
        "<<<<<<< SEARCH\n"
        "def add(a, b):\n"
        "    return a + b\n"
        "=======\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
        ">>>>>>> REPLACE\n\n"
        "FILE: src/new_mod.py\n"
        "```python\n"
        "<<<<<<< SEARCH\n"
        "=======\n"
        "VALUE = 42\n"
        ">>>>>>> REPLACE\n"
        "```\n"
    )
    edits = parse_edit_blocks(raw)

    assert len(edits) == 2
    assert edits[0].file_path == "src/calc.py"
    assert "return a + b\n" in edits[0].search
    assert edits[1].file_path == "src/new_mod.py"
    assert edits[1].search == ""
    assert edits[1].replace == "VALUE = 42\n"


def test_apply_edits_preserves_crlf_and_supports_rollback(tmp_path: Path) -> None:
    """Verify CRLF preservation, file creation, and clean rollback."""
    tool = WorkspaceFileTool(tmp_path)
    original_crlf = "def f(x: int) -> int:\r\n    return x\r\n"
    tool.write_text("app.py", original_crlf)

    edits = parse_edit_blocks(
        "FILE: app.py\n"
        "<<<<<<< SEARCH\n"
        "    return x\n"
        "=======\n"
        "    return x * 2\n"
        ">>>>>>> REPLACE\n\n"
        "FILE: helper.py\n"
        "<<<<<<< SEARCH\n"
        "=======\n"
        "HELPER = True\n"
        ">>>>>>> REPLACE\n"
    )

    patch = apply_edits(tool, edits)
    assert patch.changed_files == ["app.py", "helper.py"]
    assert patch.created_files == ["helper.py"]
    assert tool.read_text("app.py") == "def f(x: int) -> int:\r\n    return x * 2\r\n"
    assert tool.exists("helper.py") is True

    rollback_patch(tool, patch)
    assert tool.read_text("app.py") == original_crlf
    assert tool.exists("helper.py") is False


def test_apply_edits_is_atomic_on_second_edit_failure(tmp_path: Path) -> None:
    """Verify a failing second edit leaves the first file completely untouched."""
    tool = WorkspaceFileTool(tmp_path)
    tool.write_text("a.py", "x = 1\n")
    tool.write_text("b.py", "y = 2\n")

    edits = parse_edit_blocks(
        "FILE: a.py\n"
        "<<<<<<< SEARCH\n"
        "x = 1\n"
        "=======\n"
        "x = 99\n"
        ">>>>>>> REPLACE\n\n"
        "FILE: b.py\n"
        "<<<<<<< SEARCH\n"
        "y = 999\n"
        "=======\n"
        "y = 3\n"
        ">>>>>>> REPLACE\n"
    )

    with pytest.raises(PatchApplyError, match="not found"):
        apply_edits(tool, edits)

    assert tool.read_text("a.py") == "x = 1\n"
    assert tool.read_text("b.py") == "y = 2\n"


def test_apply_edits_rejects_ambiguous_search_block(tmp_path: Path) -> None:
    """Verify duplicate SEARCH matches raise PatchApplyError."""
    tool = WorkspaceFileTool(tmp_path)
    tool.write_text("dup.py", "pass\npass\n")

    edits = parse_edit_blocks(
        "FILE: dup.py\n<<<<<<< SEARCH\npass\n=======\nreturn\n>>>>>>> REPLACE\n"
    )
    with pytest.raises(PatchApplyError, match="ambiguous"):
        apply_edits(tool, edits)
