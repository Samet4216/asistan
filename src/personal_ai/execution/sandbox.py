"""Controlled subprocess sandbox enforcing allowlists, timeouts, and env scrubbing (A4)."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from personal_ai.core.exceptions import CommandPolicyViolationError, ExecutionError

_SENSITIVE_ENV_SUBSTRINGS = (
    "KEY",
    "SECRET",
    "TOKEN",
    "PASSWORD",
    "PASSWD",
    "CREDENTIAL",
    "AUTH",
)
_SAFE_ENV_KEYS = frozenset(
    {
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "COMSPEC",
        "WINDIR",
        "TEMP",
        "TMP",
        "HOME",
        "USERPROFILE",
        "HOMEDRIVE",
        "HOMEPATH",
        "LANG",
        "LC_ALL",
        "PYTHONIOENCODING",
        "PYTHONUTF8",
        "PYTHONPATH",
        "VIRTUAL_ENV",
    }
)


class SandboxPolicy(BaseModel):
    """Execution policy enforced outside the language model."""

    model_config = ConfigDict(frozen=True)

    workspace_root: Path
    allowed_executables: tuple[str, ...] = ("python", "pytest", "ruff", "mypy", "git")
    blocked_git_subcommands: tuple[str, ...] = ("push", "remote", "config", "clean", "reset")
    timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    max_output_bytes: int = Field(default=200_000, ge=1024)
    allow_network: bool = False
    extra_env: dict[str, str] = Field(default_factory=dict)


class ExecutionResult(BaseModel):
    """Structured result of a single sandboxed command execution."""

    model_config = ConfigDict(frozen=True)

    command: tuple[str, ...]
    cwd: str
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    truncated: bool = False
    duration_ms: int = Field(ge=0)

    @property
    def succeeded(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


def _normalize_executable_name(raw_executable: str) -> str:
    stem = Path(raw_executable).stem.lower()
    if stem.startswith("python"):
        return "python"
    return stem


def _truncate_text(text: str, max_bytes: int) -> tuple[str, bool]:
    encoded = text.encode("utf-8", errors="replace")
    if len(encoded) <= max_bytes:
        return text, False
    truncated_bytes = encoded[:max_bytes]
    return (
        truncated_bytes.decode("utf-8", errors="ignore") + "\n...[output truncated]",
        True,
    )


class SandboxExecutor:
    """Shell-free subprocess executor with workspace confinement and secret env scrubbing."""

    def __init__(self, policy: SandboxPolicy) -> None:
        self._root = policy.workspace_root.resolve()
        if not self._root.exists() or not self._root.is_dir():
            raise ExecutionError(f"Sandbox workspace root does not exist: '{self._root}'")
        self._policy = policy
        self._allowed = frozenset(name.lower() for name in policy.allowed_executables)
        self._blocked_git = frozenset(sub.lower() for sub in policy.blocked_git_subcommands)

    @property
    def policy(self) -> SandboxPolicy:
        return self._policy

    @property
    def workspace_root(self) -> Path:
        return self._root

    def _resolve_cwd(self, cwd: Path | str | None) -> Path:
        if cwd is None:
            return self._root
        candidate = Path(cwd)
        resolved = (candidate if candidate.is_absolute() else (self._root / candidate)).resolve()
        try:
            resolved.relative_to(self._root)
        except ValueError as exc:
            raise CommandPolicyViolationError(
                f"Working directory '{resolved}' escapes sandbox root '{self._root}'."
            ) from exc
        if not resolved.exists() or not resolved.is_dir():
            raise ExecutionError(f"Working directory does not exist: '{resolved}'")
        return resolved

    def _validate_command(self, command: Sequence[str]) -> list[str]:
        if not command:
            raise CommandPolicyViolationError("Command cannot be empty.")

        cmd_list = [str(part) for part in command]
        executable_key = _normalize_executable_name(cmd_list[0])
        if executable_key not in self._allowed:
            raise CommandPolicyViolationError(
                f"Executable '{cmd_list[0]}' (normalized: '{executable_key}') is not allowed. "
                f"Allowed: {sorted(self._allowed)}"
            )

        if executable_key == "git":
            git_opts_with_value = frozenset({"-c", "--git-dir", "--work-tree", "--namespace"})
            idx = 1
            while idx < len(cmd_list):
                arg = cmd_list[idx]
                if arg == "-c":
                    raise CommandPolicyViolationError(
                        "Git '-c' configuration overrides are blocked by sandbox policy."
                    )
                if arg == "-C" or arg.lower() in git_opts_with_value:
                    idx += 2
                    continue
                if arg.startswith("-"):
                    idx += 1
                    continue
                if arg.lower() in self._blocked_git:
                    raise CommandPolicyViolationError(
                        f"Git subcommand '{arg}' is blocked by sandbox policy."
                    )
                break

        return cmd_list

    def _build_env(self) -> dict[str, str]:
        env: dict[str, str] = {}
        for key, value in os.environ.items():
            upper = key.upper()
            if upper in _SAFE_ENV_KEYS:
                env[key] = value
                continue
            if any(marker in upper for marker in _SENSITIVE_ENV_SUBSTRINGS):
                continue
            if upper.startswith("PERSONAL_AI_"):
                continue

        env["PYTHONUTF8"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        if not self._policy.allow_network:
            # Block standard HTTP client libraries from making outbound network calls.
            env["HTTP_PROXY"] = "http://127.0.0.1:0"
            env["HTTPS_PROXY"] = "http://127.0.0.1:0"
            env["ALL_PROXY"] = "http://127.0.0.1:0"
            env["NO_PROXY"] = ""

        for key, value in self._policy.extra_env.items():
            env[key] = value

        return env

    def run(
        self,
        command: Sequence[str],
        *,
        cwd: Path | str | None = None,
        timeout_seconds: float | None = None,
    ) -> ExecutionResult:
        """Execute ``command`` with ``shell=False`` inside the confined workspace."""
        cmd_list = self._validate_command(command)
        resolved_cwd = self._resolve_cwd(cwd)
        timeout = (
            self._policy.timeout_seconds
            if timeout_seconds is None
            else min(timeout_seconds, self._policy.timeout_seconds)
        )
        if timeout <= 0.0:
            raise ExecutionError(f"timeout_seconds must be > 0, got {timeout}.")

        env = self._build_env()
        start_time = time.perf_counter()

        try:
            completed = subprocess.run(
                cmd_list,
                cwd=str(resolved_cwd),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                shell=False,
                check=False,
            )
            elapsed_ms = max(0, round((time.perf_counter() - start_time) * 1000.0))
            stdout, trunc_out = _truncate_text(completed.stdout, self._policy.max_output_bytes)
            stderr, trunc_err = _truncate_text(completed.stderr, self._policy.max_output_bytes)
            return ExecutionResult(
                command=tuple(cmd_list),
                cwd=str(resolved_cwd),
                exit_code=int(completed.returncode),
                stdout=stdout,
                stderr=stderr,
                timed_out=False,
                truncated=trunc_out or trunc_err,
                duration_ms=elapsed_ms,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed_ms = max(0, round((time.perf_counter() - start_time) * 1000.0))
            raw_out = (
                exc.stdout.decode("utf-8", errors="replace")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            )
            raw_err = (
                exc.stderr.decode("utf-8", errors="replace")
                if isinstance(exc.stderr, bytes)
                else (exc.stderr or "")
            )
            stdout, trunc_out = _truncate_text(raw_out, self._policy.max_output_bytes)
            stderr, trunc_err = _truncate_text(raw_err, self._policy.max_output_bytes)
            return ExecutionResult(
                command=tuple(cmd_list),
                cwd=str(resolved_cwd),
                exit_code=-1,
                stdout=stdout,
                stderr=stderr,
                timed_out=True,
                truncated=trunc_out or trunc_err,
                duration_ms=elapsed_ms,
            )
        except OSError as exc:
            raise ExecutionError(f"Failed to execute command {cmd_list[0]!r}: {exc}") from exc

    def run_python(
        self,
        args: Sequence[str],
        *,
        python_executable: str | None = None,
        cwd: Path | str | None = None,
        timeout_seconds: float | None = None,
    ) -> ExecutionResult:
        """Execute the current or configured Python interpreter with ``args``."""
        exe = python_executable or sys.executable
        return self.run([exe, *args], cwd=cwd, timeout_seconds=timeout_seconds)
