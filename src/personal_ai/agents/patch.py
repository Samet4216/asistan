"""SEARCH/REPLACE edit block parsing and transactional patch application."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict, Field

from personal_ai.agents.file_tools import WorkspaceFileTool
from personal_ai.core.exceptions import PatchApplyError

_BLOCK_PATTERN = re.compile(
    r"^FILE:[ \t]*(?P<path>[^\n]+?)[ \t]*\n"
    r"(?:[ \t]*```[^\n]*\n)?"
    r"<<<<<<< SEARCH[ \t]*\n"
    r"(?P<search>.*?)"
    r"^=======[ \t]*\n"
    r"(?P<replace>.*?)"
    r"^>>>>>>> REPLACE[ \t]*$",
    re.DOTALL | re.MULTILINE,
)


class SearchReplaceEdit(BaseModel):
    """Single exact-match edit targeting one file."""

    model_config = ConfigDict(frozen=True)

    file_path: str = Field(min_length=1)
    search: str
    replace: str


class PatchResult(BaseModel):
    """Outcome of a successfully applied patch, including rollback snapshots."""

    changed_files: list[str] = Field(default_factory=list)
    created_files: list[str] = Field(default_factory=list)
    originals: dict[str, str | None] = Field(default_factory=dict)


def parse_edit_blocks(text: str) -> list[SearchReplaceEdit]:
    """Extract SEARCH/REPLACE edit blocks from model output."""
    normalized = text.replace("\r\n", "\n")
    edits: list[SearchReplaceEdit] = []
    for match in _BLOCK_PATTERN.finditer(normalized):
        path = match.group("path").strip().strip("`'\"")
        edits.append(
            SearchReplaceEdit(
                file_path=path,
                search=match.group("search"),
                replace=match.group("replace"),
            )
        )
    return edits


def _apply_single(content: str, edit: SearchReplaceEdit) -> str:
    search = edit.search
    replace = edit.replace
    count = content.count(search)

    if count == 0 and search.endswith("\n"):
        # Tolerate a missing trailing newline at end of file.
        trimmed = search.rstrip("\n")
        if trimmed and content.count(trimmed) == 1:
            search = trimmed
            replace = replace.rstrip("\n")
            count = 1

    if count == 0:
        raise PatchApplyError(f"SEARCH block not found in '{edit.file_path}'.")
    if count > 1:
        raise PatchApplyError(
            f"SEARCH block is ambiguous in '{edit.file_path}' ({count} matches); "
            "include more surrounding lines."
        )
    return content.replace(search, replace, 1)


def apply_edits(tool: WorkspaceFileTool, edits: list[SearchReplaceEdit]) -> PatchResult:
    """Validate all edits in memory first, then write; no partial writes on failure."""
    if not edits:
        raise PatchApplyError("No edits to apply.")

    pending: dict[str, str] = {}
    originals: dict[str, str | None] = {}
    uses_crlf: dict[str, bool] = {}
    created: list[str] = []

    for edit in edits:
        target = tool.resolve(edit.file_path)
        rel = tool.to_relative(target)

        if rel in pending:
            current: str | None = pending[rel]
        elif target.is_file():
            raw = tool.read_text(rel)
            originals[rel] = raw
            uses_crlf[rel] = "\r\n" in raw
            current = raw.replace("\r\n", "\n")
        else:
            originals.setdefault(rel, None)
            uses_crlf.setdefault(rel, False)
            current = None

        if edit.search == "":
            if current is not None and current.strip():
                raise PatchApplyError(
                    f"Empty SEARCH means file creation, but '{rel}' already has content."
                )
            pending[rel] = edit.replace
            if originals.get(rel) is None and rel not in created:
                created.append(rel)
            continue

        if current is None:
            raise PatchApplyError(f"Target file does not exist: '{rel}'")
        pending[rel] = _apply_single(current, edit)

    for rel, new_content in pending.items():
        final = new_content.replace("\n", "\r\n") if uses_crlf.get(rel) else new_content
        tool.write_text(rel, final)

    return PatchResult(
        changed_files=sorted(pending),
        created_files=sorted(created),
        originals=originals,
    )


def rollback_patch(tool: WorkspaceFileTool, patch: PatchResult) -> None:
    """Restore files to their pre-patch state."""
    for rel, original in patch.originals.items():
        if original is None:
            tool.delete(rel)
        else:
            tool.write_text(rel, original)
