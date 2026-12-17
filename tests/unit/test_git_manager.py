"""Unit tests for GitManager safety validation and local Git operations."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from personal_ai.core.exceptions import GitOperationError
from personal_ai.repository.git_manager import (
    GitManager,
    validate_branch_name,
    validate_clone_source,
)


def _init_sample_git_repo(repo_dir: Path) -> None:
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", "-b", "main"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test Engineer"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
    )
    (repo_dir / "app.py").write_text("def hello() -> str:\n    return 'hi'\n", encoding="utf-8")
    subprocess.run(["git", "add", "app.py"], cwd=str(repo_dir), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init sample repo"],
        cwd=str(repo_dir),
        check=True,
        capture_output=True,
    )


def test_validate_branch_name_and_clone_source_guards() -> None:
    """Verify unsafe branch names and Git option injection strings are rejected."""
    assert validate_branch_name("feat/a2-analyzer") == "feat/a2-analyzer"
    for bad_branch in ("", "-bad", "feat..evil", "feat//bad", "branch.lock"):
        with pytest.raises(GitOperationError):
            validate_branch_name(bad_branch)

    assert validate_clone_source("https://github.com/example/repo.git").startswith("https://")
    for bad_source in ("", "--upload-pack=evil", "ssh://untrusted/repo"):
        with pytest.raises(GitOperationError):
            validate_clone_source(bad_source)


def test_git_manager_inspect_branch_diff_and_clone(tmp_path: Path) -> None:
    """Verify GitManager inspects, branches, diffs, and safely clones local repos."""
    source_repo = tmp_path / "source_repo"
    _init_sample_git_repo(source_repo)

    manager = GitManager()
    info = manager.inspect(source_repo)
    assert info.is_git_repo is True
    assert info.current_branch == "main"
    assert info.head_commit is not None
    assert info.head_subject == "init sample repo"
    assert info.is_dirty is False

    # Clone into isolated target directory
    cloned = manager.clone_repository(str(source_repo), tmp_path / "cloned_repo", depth=None)
    assert (cloned / "app.py").is_file()

    # Create isolated branch and verify diff detection
    branch = manager.create_branch(cloned, "agent/test-change")
    assert branch == "agent/test-change"
    (cloned / "app.py").write_text("def hello() -> str:\n    return 'updated'\n", encoding="utf-8")

    cloned_info = manager.inspect(cloned)
    assert cloned_info.current_branch == "agent/test-change"
    assert cloned_info.is_dirty is True
    assert "updated" in manager.get_diff(cloned)


def test_git_manager_inspect_non_git_directory(tmp_path: Path) -> None:
    """Verify non-Git directories cleanly report is_git_repo=False."""
    plain_dir = tmp_path / "not_a_repo"
    plain_dir.mkdir()

    info = GitManager().inspect(plain_dir)
    assert info.is_git_repo is False
    assert info.current_branch is None
