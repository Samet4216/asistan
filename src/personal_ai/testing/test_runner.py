"""Automated pytest execution and structured result parser (Milestone A4)."""

from __future__ import annotations

import re
import sys
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from personal_ai.execution.sandbox import ExecutionResult, SandboxExecutor, SandboxPolicy

_PASSED_RE = re.compile(r"(\d+)\s+passed")
_FAILED_RE = re.compile(r"(\d+)\s+failed")
_ERROR_RE = re.compile(r"(\d+)\s+errors?")
_SKIPPED_RE = re.compile(r"(\d+)\s+skipped")
_FAILED_LINE_RE = re.compile(r"^FAILED\s+(\S+)(?:\s+-\s+(.*))?$")


class TestFailure(BaseModel):
    """Single failing test identifier and concise error summary."""

    __test__ = False
    model_config = ConfigDict(frozen=True)

    test_id: str
    summary: str = ""


class TestRunReport(BaseModel):
    """Structured pytest execution report."""

    __test__ = False
    model_config = ConfigDict(frozen=True)

    passed: int = Field(ge=0)
    failed: int = Field(ge=0)
    errors: int = Field(ge=0)
    skipped: int = Field(ge=0)
    exit_code: int
    timed_out: bool = False
    duration_ms: int = Field(ge=0)
    failures: tuple[TestFailure, ...] = ()
    stdout: str = ""
    stderr: str = ""
    command: tuple[str, ...] = ()

    @property
    def succeeded(self) -> bool:
        return self.exit_code == 0 and not self.timed_out and self.failed == 0 and self.errors == 0


def parse_pytest_output(
    stdout: str,
    stderr: str = "",
) -> tuple[int, int, int, int, tuple[TestFailure, ...]]:
    """Extract ``(passed, failed, errors, skipped, failures)`` from pytest text output."""
    combined = f"{stdout}\n{stderr}"
    lines = combined.splitlines()

    failures: list[TestFailure] = []
    for line in lines:
        match = _FAILED_LINE_RE.match(line.strip())
        if match:
            failures.append(
                TestFailure(
                    test_id=match.group(1),
                    summary=(match.group(2) or "").strip(),
                )
            )

    # Scan from the bottom to find pytest's final summary line first.
    passed = failed = errors = skipped = 0
    for line in reversed(lines):
        stripped = line.strip()
        if not stripped:
            continue
        m_pass = _PASSED_RE.search(stripped)
        m_fail = _FAILED_RE.search(stripped)
        m_err = _ERROR_RE.search(stripped)
        m_skip = _SKIPPED_RE.search(stripped)
        if m_pass or m_fail or m_err or m_skip:
            passed = int(m_pass.group(1)) if m_pass else 0
            failed = int(m_fail.group(1)) if m_fail else 0
            errors = int(m_err.group(1)) if m_err else 0
            skipped = int(m_skip.group(1)) if m_skip else 0
            break

    return passed, failed, errors, skipped, tuple(failures)


class TestRunner:
    """Runs pytest and syntax checks inside a confined ``SandboxExecutor``."""

    __test__ = False

    def __init__(
        self,
        workspace_root: Path,
        *,
        executor: SandboxExecutor | None = None,
        python_executable: str | None = None,
        timeout_seconds: float = 120.0,
    ) -> None:
        self._root = workspace_root.resolve()
        self._executor = executor or SandboxExecutor(
            SandboxPolicy(
                workspace_root=self._root,
                timeout_seconds=timeout_seconds,
            )
        )
        self._python = python_executable or sys.executable

    def run_pytest(
        self,
        test_paths: Sequence[str] | None = None,
        *,
        extra_args: Sequence[str] = (),
        timeout_seconds: float | None = None,
    ) -> TestRunReport:
        """Execute pytest in the sandbox and parse its structured results."""
        args: list[str] = [
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "--tb=short",
            "-rA",
        ]
        args.extend(extra_args)
        if test_paths:
            args.extend(test_paths)

        exec_result = self._executor.run_python(
            args,
            python_executable=self._python,
            timeout_seconds=timeout_seconds,
        )
        passed, failed, errors, skipped, failures = parse_pytest_output(
            exec_result.stdout,
            exec_result.stderr,
        )
        return TestRunReport(
            passed=passed,
            failed=failed,
            errors=errors,
            skipped=skipped,
            exit_code=exec_result.exit_code,
            timed_out=exec_result.timed_out,
            duration_ms=exec_result.duration_ms,
            failures=failures,
            stdout=exec_result.stdout,
            stderr=exec_result.stderr,
            command=exec_result.command,
        )

    def run_syntax_check(
        self,
        relative_paths: Sequence[str],
        *,
        timeout_seconds: float | None = None,
    ) -> ExecutionResult:
        """Compile Python files via ``python -m py_compile`` inside the sandbox."""
        if not relative_paths:
            return ExecutionResult(
                command=(self._python, "-m", "py_compile"),
                cwd=str(self._root),
                exit_code=0,
                stdout="",
                stderr="",
                duration_ms=0,
            )
        return self._executor.run_python(
            ["-m", "py_compile", *relative_paths],
            python_executable=self._python,
            timeout_seconds=timeout_seconds,
        )
