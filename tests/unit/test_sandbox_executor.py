"""Unit tests for Milestone A4 SandboxExecutor."""

from __future__ import annotations

from pathlib import Path

import pytest

from personal_ai.core.exceptions import CommandPolicyViolationError
from personal_ai.execution import SandboxExecutor, SandboxPolicy


def test_sandbox_runs_allowed_python_and_captures_output(tmp_path: Path) -> None:
    executor = SandboxExecutor(SandboxPolicy(workspace_root=tmp_path, timeout_seconds=15.0))
    result = executor.run_python(["-c", "print('sandbox_ok')"])

    assert result.succeeded is True
    assert result.exit_code == 0
    assert result.timed_out is False
    assert "sandbox_ok" in result.stdout


def test_sandbox_blocks_disallowed_executables_and_dangerous_git_subcommands(
    tmp_path: Path,
) -> None:
    executor = SandboxExecutor(SandboxPolicy(workspace_root=tmp_path))

    with pytest.raises(CommandPolicyViolationError, match="not allowed"):
        executor.run(["powershell", "-Command", "Get-Process"])

    with pytest.raises(CommandPolicyViolationError, match="blocked"):
        executor.run(["git", "push", "origin", "main"])

    with pytest.raises(CommandPolicyViolationError, match="blocked"):
        executor.run(["git", "-C", ".", "reset", "--hard"])


def test_sandbox_blocks_cwd_escape_outside_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    executor = SandboxExecutor(SandboxPolicy(workspace_root=workspace))

    with pytest.raises(CommandPolicyViolationError, match="escapes sandbox root"):
        executor.run_python(["-c", "print('nope')"], cwd=tmp_path)


def test_sandbox_scrubs_secret_env_vars_and_enforces_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.setenv("MY_CUSTOM_TOKEN", "tok-secret")
    executor = SandboxExecutor(SandboxPolicy(workspace_root=tmp_path, timeout_seconds=10.0))

    env_result = executor.run_python(
        [
            "-c",
            "import os; print(os.environ.get('OPENAI_API_KEY', 'MISSING'), "
            "os.environ.get('MY_CUSTOM_TOKEN', 'MISSING'))",
        ]
    )
    assert env_result.succeeded is True
    assert env_result.stdout.strip() == "MISSING MISSING"

    timeout_result = executor.run_python(
        ["-c", "import time; time.sleep(5)"],
        timeout_seconds=0.3,
    )
    assert timeout_result.timed_out is True
    assert timeout_result.succeeded is False


def test_sandbox_truncates_oversized_output(tmp_path: Path) -> None:
    executor = SandboxExecutor(
        SandboxPolicy(workspace_root=tmp_path, max_output_bytes=1024, timeout_seconds=10.0)
    )
    result = executor.run_python(["-c", "print('A' * 5000)"])

    assert result.succeeded is True
    assert result.truncated is True
    assert "...[output truncated]" in result.stdout
