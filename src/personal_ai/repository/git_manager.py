"""Safe Git CLI wrapper for repository inspection, cloning, and branch isolation."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from personal_ai.core.exceptions import GitOperationError

_SAFE_BRANCH_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,127}$")
_ALLOWED_REMOTE_SCHEMES = ("https://", "http://", "file://")


class GitRepoInfo(BaseModel):
    """Read-only Git metadata extracted from a directory."""

    model_config = ConfigDict(frozen=True)

    is_git_repo: bool
    root_path: Path | None = None
    current_branch: str | None = None
    head_commit: str | None = None
    head_subject: str | None = None
    is_dirty: bool = False
    remote_urls: tuple[str, ...] = ()


def validate_branch_name(branch_name: str) -> str:
    """Validate that a Git branch name is safe and well-formed."""
    cleaned = branch_name.strip()
    if (
        not cleaned
        or not _SAFE_BRANCH_PATTERN.match(cleaned)
        or ".." in cleaned
        or "//" in cleaned
        or cleaned.endswith("/")
        or cleaned.endswith(".lock")
    ):
        raise GitOperationError(f"Invalid or unsafe Git branch name: '{branch_name}'")
    return cleaned


def validate_clone_source(repo_source: str) -> str:
    """Validate a clone URL or local path against Git option injection."""
    cleaned = repo_source.strip()
    if not cleaned or cleaned.startswith("-"):
        raise GitOperationError(f"Unsafe repository clone source: '{repo_source}'")

    if cleaned.startswith(_ALLOWED_REMOTE_SCHEMES):
        return cleaned

    local_candidate = Path(cleaned)
    if local_candidate.exists():
        return str(local_candidate.resolve())

    raise GitOperationError(
        f"Unsupported clone source '{repo_source}'. "
        "Provide an https:// URL or an existing local repository path."
    )


class GitManager:
    """Executes bounded, shell-free Git CLI operations."""

    def __init__(self, *, default_timeout_seconds: float = 30.0) -> None:
        self._default_timeout_seconds = default_timeout_seconds

    def _run_git(
        self,
        args: list[str],
        *,
        cwd: Path | None = None,
        timeout_seconds: float | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str]:
        timeout = timeout_seconds or self._default_timeout_seconds
        try:
            result = subprocess.run(
                ["git", *args],
                cwd=str(cwd) if cwd is not None else None,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                shell=False,
                timeout=timeout,
                check=False,
            )
        except FileNotFoundError as exc:
            raise GitOperationError("Git executable was not found on PATH.") from exc
        except subprocess.TimeoutExpired as exc:
            raise GitOperationError(
                f"Git command timed out after {timeout}s: git {' '.join(args[:3])}"
            ) from exc

        if check and result.returncode != 0:
            stderr = result.stderr.strip() or result.stdout.strip()
            raise GitOperationError(f"Git command failed (exit {result.returncode}): {stderr}")
        return result

    def inspect(self, repo_path: Path) -> GitRepoInfo:
        """Inspect read-only Git metadata for ``repo_path``."""
        resolved = repo_path.resolve()
        if not resolved.is_dir():
            return GitRepoInfo(is_git_repo=False)

        top = self._run_git(
            ["rev-parse", "--show-toplevel"],
            cwd=resolved,
            check=False,
        )
        if top.returncode != 0:
            return GitRepoInfo(is_git_repo=False)

        git_root = Path(top.stdout.strip()).resolve()

        branch_proc = self._run_git(
            ["symbolic-ref", "--short", "HEAD"],
            cwd=git_root,
            check=False,
        )
        current_branch = branch_proc.stdout.strip() or None
        if current_branch is None:
            detached = self._run_git(
                ["rev-parse", "--short", "HEAD"],
                cwd=git_root,
                check=False,
            )
            current_branch = (
                f"detached@{detached.stdout.strip()}" if detached.returncode == 0 else None
            )

        head_proc = self._run_git(
            ["log", "-1", "--format=%H%x1f%s"],
            cwd=git_root,
            check=False,
        )
        head_commit: str | None = None
        head_subject: str | None = None
        if head_proc.returncode == 0 and head_proc.stdout.strip():
            parts = head_proc.stdout.strip().split("\x1f", maxsplit=1)
            head_commit = parts[0] or None
            head_subject = parts[1] if len(parts) > 1 and parts[1] else None

        status_proc = self._run_git(
            ["status", "--porcelain"],
            cwd=git_root,
            check=False,
        )
        is_dirty = bool(status_proc.stdout.strip()) if status_proc.returncode == 0 else False

        remotes_proc = self._run_git(["remote", "-v"], cwd=git_root, check=False)
        remote_urls: set[str] = set()
        if remotes_proc.returncode == 0:
            for line in remotes_proc.stdout.splitlines():
                tokens = line.split()
                if len(tokens) >= 2:
                    remote_urls.add(tokens[1])

        return GitRepoInfo(
            is_git_repo=True,
            root_path=git_root,
            current_branch=current_branch,
            head_commit=head_commit,
            head_subject=head_subject,
            is_dirty=is_dirty,
            remote_urls=tuple(sorted(remote_urls)),
        )

    def clone_repository(
        self,
        repo_source: str,
        destination: Path,
        *,
        depth: int | None = 1,
        timeout_seconds: float = 60.0,
    ) -> Path:
        """Clone an untrusted repository safely with Git hooks disabled."""
        safe_source = validate_clone_source(repo_source)
        dest_resolved = destination.resolve()
        if dest_resolved.exists():
            raise GitOperationError(f"Clone destination already exists: '{dest_resolved}'")

        dest_resolved.parent.mkdir(parents=True, exist_ok=True)
        args = ["clone", "-c", f"core.hooksPath={os.devnull}"]
        is_local_path = not safe_source.startswith(_ALLOWED_REMOTE_SCHEMES)
        if is_local_path:
            args.append("--local")
        elif depth is not None and depth > 0:
            args.extend(["--depth", str(depth)])
        args.extend(["--", safe_source, str(dest_resolved)])

        self._run_git(args, timeout_seconds=timeout_seconds, check=True)
        return dest_resolved

    def create_branch(self, repo_path: Path, branch_name: str) -> str:
        """Create and switch to a new isolated Git branch inside ``repo_path``."""
        safe_branch = validate_branch_name(branch_name)
        self._run_git(["checkout", "-b", safe_branch], cwd=repo_path.resolve(), check=True)
        return safe_branch

    def get_diff(self, repo_path: Path) -> str:
        """Return unified diff for unstaged and staged changes in ``repo_path``."""
        result = self._run_git(["diff", "HEAD"], cwd=repo_path.resolve(), check=False)
        if result.returncode != 0:
            fallback = self._run_git(["diff"], cwd=repo_path.resolve(), check=True)
            return fallback.stdout
        return result.stdout
