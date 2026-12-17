"""Repository structural analyzer combining AST, symbol index, graph, and config metadata."""

from __future__ import annotations

import hashlib
import tomllib
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from personal_ai.core.exceptions import RepositoryError
from personal_ai.logging import get_logger
from personal_ai.repository.ast_parser import (
    CodeSymbol,
    ParsedFile,
    PythonASTParser,
    SourceParser,
)
from personal_ai.repository.dependency_graph import DependencyGraph
from personal_ai.repository.git_manager import GitManager, GitRepoInfo
from personal_ai.repository.symbol_index import SymbolIndex

EXCLUDED_DIRECTORIES: frozenset[str] = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        "node_modules",
        "dist",
        "build",
        ".eggs",
        ".tox",
        ".idea",
        ".vscode",
    }
)

_SECRET_FILE_SUFFIXES: frozenset[str] = frozenset({".pem", ".key", ".p12", ".pfx", ".kdbx"})
_SECRET_FILE_NAMES: frozenset[str] = frozenset(
    {
        ".env",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "credentials.json",
        "secrets.yaml",
        "secrets.yml",
        "secrets.json",
    }
)
_ALLOWED_ENV_TEMPLATES: frozenset[str] = frozenset({".env.example", ".env.sample", ".env.template"})

_EXTENSION_LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".md": "markdown",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".json": "json",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
    ".cc": "cpp",
    ".m": "matlab",
    ".sh": "shell",
    ".ps1": "powershell",
    ".bat": "batch",
    ".js": "javascript",
    ".ts": "typescript",
    ".sql": "sql",
    ".txt": "text",
    ".ini": "ini",
    ".cfg": "ini",
}

_CONFIG_FILE_NAMES: frozenset[str] = frozenset(
    {
        "pyproject.toml",
        "setup.py",
        "setup.cfg",
        "requirements.txt",
        "requirements-dev.txt",
        "dockerfile",
        "docker-compose.yml",
        "docker-compose.yaml",
        "makefile",
        "pytest.ini",
        ".pre-commit-config.yaml",
    }
)


class RepositoryFileInfo(BaseModel):
    """Inventory metadata for a single inspected repository file."""

    model_config = ConfigDict(frozen=True)

    relative_path: str
    language: str
    size_bytes: int = Field(ge=0)
    file_hash: str
    is_test: bool = False


class RepositoryAnalysisReport(BaseModel):
    """Complete structural analysis report for a repository."""

    model_config = ConfigDict(frozen=True)

    repo_name: str
    root_path: Path
    analyzed_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    total_files: int = Field(ge=0)
    language_counts: dict[str, int] = Field(default_factory=dict)
    file_tree: list[str] = Field(default_factory=list)
    files: list[RepositoryFileInfo] = Field(default_factory=list)
    readme_path: str | None = None
    readme_summary: str | None = None
    config_files: list[str] = Field(default_factory=list)
    declared_dependencies: list[str] = Field(default_factory=list)
    entry_points: list[str] = Field(default_factory=list)
    test_files: list[str] = Field(default_factory=list)
    python_modules: list[str] = Field(default_factory=list)
    symbol_counts: dict[str, int] = Field(default_factory=dict)
    symbols: list[CodeSymbol] = Field(default_factory=list)
    internal_dependencies: dict[str, list[str]] = Field(default_factory=dict)
    external_imports: list[str] = Field(default_factory=list)
    dependency_cycles: list[list[str]] = Field(default_factory=list)
    parse_errors: dict[str, str] = Field(default_factory=dict)
    git_info: GitRepoInfo


def is_secret_file(path: Path) -> bool:
    """Return True if ``path`` looks like a secret/credential file that must be skipped."""
    lower_name = path.name.lower()
    if lower_name in _ALLOWED_ENV_TEMPLATES:
        return False
    if lower_name in _SECRET_FILE_NAMES:
        return True
    if lower_name.startswith(".env."):
        return True
    return path.suffix.lower() in _SECRET_FILE_SUFFIXES


def _detect_language(path: Path) -> str:
    return _EXTENSION_LANGUAGE_MAP.get(path.suffix.lower(), "other")


def _is_test_file(relative_posix: str) -> bool:
    parts = [p.lower() for p in relative_posix.split("/")]
    filename = parts[-1]
    if "tests" in parts or "test" in parts:
        return filename.endswith(".py")
    return filename.startswith("test_") or filename.endswith("_test.py")


def _hash_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_readme_summary(readme_path: Path, max_chars: int = 500) -> str | None:
    """Read a bounded preview of README text (treated strictly as untrusted data)."""
    try:
        content = readme_path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None
    if not content:
        return None
    lines = [line.strip() for line in content.splitlines() if line.strip()]
    joined = "\n".join(lines[:10])
    if len(joined) > max_chars:
        return f"{joined[: max_chars - 3]}..."
    return joined


def _parse_pyproject_metadata(pyproject_path: Path) -> tuple[list[str], list[str]]:
    """Extract declared dependencies and console entry points from ``pyproject.toml``."""
    dependencies: list[str] = []
    entry_points: list[str] = []
    try:
        raw = pyproject_path.read_bytes()
        data = tomllib.loads(raw.decode("utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return dependencies, entry_points

    project = data.get("project")
    if not isinstance(project, dict):
        return dependencies, entry_points

    raw_deps = project.get("dependencies")
    if isinstance(raw_deps, list):
        dependencies.extend(dep for dep in raw_deps if isinstance(dep, str))

    opt_deps = project.get("optional-dependencies")
    if isinstance(opt_deps, dict):
        for group_name, group_deps in opt_deps.items():
            if isinstance(group_deps, list):
                for dep in group_deps:
                    if isinstance(dep, str):
                        dependencies.append(f"[{group_name}] {dep}")

    scripts = project.get("scripts")
    if isinstance(scripts, dict):
        for cmd, target in scripts.items():
            if isinstance(cmd, str) and isinstance(target, str):
                entry_points.append(f"{cmd} = {target}")

    return dependencies, entry_points


def _parse_requirements_txt(req_path: Path) -> list[str]:
    deps: list[str] = []
    try:
        for raw_line in req_path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or line.startswith("-"):
                continue
            deps.append(line)
    except OSError:
        return deps
    return deps


class RepositoryAnalyzer:
    """Performs structural, AST-backed, read-only analysis of a repository."""

    def __init__(
        self,
        *,
        parsers: Sequence[SourceParser] | None = None,
        git_manager: GitManager | None = None,
        excluded_dirs: frozenset[str] = EXCLUDED_DIRECTORIES,
    ) -> None:
        active_parsers = list(parsers) if parsers is not None else [PythonASTParser()]
        self._parser_by_ext: dict[str, SourceParser] = {}
        for parser in active_parsers:
            for ext in parser.supported_extensions:
                self._parser_by_ext[ext.lower()] = parser
        self._git_manager = git_manager or GitManager()
        self._excluded_dirs = excluded_dirs
        self._logger = get_logger("repository.analyzer")

    def _walk_files(self, root: Path) -> list[Path]:
        collected: list[Path] = []

        def _scan(directory: Path) -> None:
            try:
                entries = sorted(
                    directory.iterdir(),
                    key=lambda p: (not p.is_dir(), p.name.lower()),
                )
            except OSError:
                return

            for entry in entries:
                if entry.is_symlink():
                    continue
                if entry.is_dir():
                    if entry.name in self._excluded_dirs or entry.name.endswith(".egg-info"):
                        continue
                    _scan(entry)
                elif entry.is_file():
                    if is_secret_file(entry):
                        continue
                    collected.append(entry)

        _scan(root)
        return collected

    def analyze_with_index(
        self,
        repo_path: Path | str,
    ) -> tuple[RepositoryAnalysisReport, SymbolIndex, DependencyGraph]:
        """Analyze ``repo_path`` and return ``(report, symbol_index, dependency_graph)``."""
        root = Path(repo_path).resolve()
        if not root.exists() or not root.is_dir():
            raise RepositoryError(f"Repository root directory not found: '{root}'")

        discovered_files = self._walk_files(root)
        file_infos: list[RepositoryFileInfo] = []
        file_tree: list[str] = []
        language_counter: Counter[str] = Counter()
        config_files: list[str] = []
        test_files: list[str] = []
        parsed_files: list[ParsedFile] = []
        parse_errors: dict[str, str] = {}
        declared_dependencies: list[str] = []
        entry_points: list[str] = []
        readme_rel: str | None = None
        readme_summary: str | None = None

        for abs_path in discovered_files:
            rel_posix = abs_path.relative_to(root).as_posix()
            language = _detect_language(abs_path)
            is_test = _is_test_file(rel_posix)
            size_bytes = abs_path.stat().st_size
            file_hash = _hash_file_sha256(abs_path)

            file_tree.append(rel_posix)
            language_counter[language] += 1
            file_infos.append(
                RepositoryFileInfo(
                    relative_path=rel_posix,
                    language=language,
                    size_bytes=size_bytes,
                    file_hash=file_hash,
                    is_test=is_test,
                )
            )

            lower_name = abs_path.name.lower()
            if is_test:
                test_files.append(rel_posix)

            if lower_name in _CONFIG_FILE_NAMES or (
                rel_posix.startswith("config/") and abs_path.suffix.lower() in {".yaml", ".yml"}
            ):
                config_files.append(rel_posix)

            if readme_rel is None and lower_name in {"readme.md", "readme.rst", "readme.txt"}:
                readme_rel = rel_posix
                readme_summary = _extract_readme_summary(abs_path)

            if lower_name == "pyproject.toml" and rel_posix == "pyproject.toml":
                py_deps, py_entries = _parse_pyproject_metadata(abs_path)
                declared_dependencies.extend(py_deps)
                entry_points.extend(py_entries)
            elif lower_name == "requirements.txt" and rel_posix == "requirements.txt":
                declared_dependencies.extend(_parse_requirements_txt(abs_path))

            parser = self._parser_by_ext.get(abs_path.suffix.lower())
            if parser is not None:
                parsed = parser.parse_file(abs_path, relative_path=rel_posix)
                parsed_files.append(parsed)
                if parsed.parse_error is not None:
                    parse_errors[rel_posix] = parsed.parse_error
                if parsed.has_main_guard or abs_path.name == "__main__.py":
                    entry_points.append(rel_posix)

        symbol_index = SymbolIndex(parsed_files)
        dependency_graph = DependencyGraph(parsed_files)
        git_info = self._git_manager.inspect(root)

        report = RepositoryAnalysisReport(
            repo_name=root.name,
            root_path=root,
            total_files=len(file_infos),
            language_counts=dict(sorted(language_counter.items())),
            file_tree=sorted(file_tree),
            files=file_infos,
            readme_path=readme_rel,
            readme_summary=readme_summary,
            config_files=sorted(config_files),
            declared_dependencies=declared_dependencies,
            entry_points=sorted(set(entry_points)),
            test_files=sorted(test_files),
            python_modules=dependency_graph.internal_modules(),
            symbol_counts=symbol_index.summary_counts(),
            symbols=symbol_index.all_symbols(),
            internal_dependencies=dependency_graph.adjacency_dict(),
            external_imports=dependency_graph.external_dependencies(),
            dependency_cycles=dependency_graph.find_cycles(),
            parse_errors=parse_errors,
            git_info=git_info,
        )

        self._logger.info(
            "Repository analysis completed",
            extra={
                "context": {
                    "repo_name": report.repo_name,
                    "total_files": report.total_files,
                    "python_modules": len(report.python_modules),
                    "total_symbols": report.symbol_counts.get("total", 0),
                    "parse_errors": len(report.parse_errors),
                }
            },
        )
        return report, symbol_index, dependency_graph

    def analyze(self, repo_path: Path | str) -> RepositoryAnalysisReport:
        """Analyze ``repo_path`` and return a serializable ``RepositoryAnalysisReport``."""
        report, _, _ = self.analyze_with_index(repo_path)
        return report
