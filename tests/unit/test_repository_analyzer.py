"""Unit tests for RepositoryAnalyzer and RepositoryImporter."""

from __future__ import annotations

from pathlib import Path

import pytest

from personal_ai.core.exceptions import RepositoryError, RepositoryImportError
from personal_ai.repository.analyzer import RepositoryAnalyzer, is_secret_file
from personal_ai.repository.importer import RepositoryImporter

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_is_secret_file_excludes_credentials_but_allows_env_example() -> None:
    """Verify secret file filter protects private keys and .env while allowing templates."""
    assert is_secret_file(Path(".env")) is True
    assert is_secret_file(Path(".env.local")) is True
    assert is_secret_file(Path("server.key")) is True
    assert is_secret_file(Path("cert.pem")) is True
    assert is_secret_file(Path("credentials.json")) is True
    assert is_secret_file(Path(".env.example")) is False
    assert is_secret_file(Path("app.py")) is False


def test_repository_analyzer_skips_secrets_and_parses_project_metadata(tmp_path: Path) -> None:
    """Verify analyzer builds tree, skips secrets/venv, parses pyproject, and logs errors."""
    repo = tmp_path / "sample_project"
    (repo / "src" / "sample").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / ".venv").mkdir()

    (repo / "README.md").write_text(
        "# Sample Project\n\nEngineering test repo.\n",
        encoding="utf-8",
    )
    (repo / "pyproject.toml").write_text(
        "[project]\n"
        'name = "sample"\n'
        'dependencies = ["pydantic>=2.0"]\n'
        "[project.scripts]\n"
        'sample-cli = "sample.main:run"\n',
        encoding="utf-8",
    )
    (repo / ".env").write_text("SECRET_TOKEN=must-not-be-indexed\n", encoding="utf-8")
    (repo / "private.pem").write_text("PRIVATE KEY DATA", encoding="utf-8")
    (repo / ".venv" / "ignored.py").write_text("def nope(): pass\n", encoding="utf-8")

    (repo / "src" / "sample" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "sample" / "math_ops.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    (repo / "src" / "sample" / "main.py").write_text(
        "from sample.math_ops import add\n\ndef run() -> int:\n    return add(1, 2)\n",
        encoding="utf-8",
    )
    (repo / "src" / "sample" / "broken.py").write_text("def oops(:\n    pass\n", encoding="utf-8")
    (repo / "tests" / "test_math.py").write_text(
        "from sample.math_ops import add\n\ndef test_add() -> None:\n    assert add(1, 2) == 3\n",
        encoding="utf-8",
    )

    analyzer = RepositoryAnalyzer()
    report, index, graph = analyzer.analyze_with_index(repo)

    assert ".env" not in report.file_tree
    assert "private.pem" not in report.file_tree
    assert not any(path.startswith(".venv/") for path in report.file_tree)

    assert report.readme_path == "README.md"
    assert report.readme_summary is not None and "Sample Project" in report.readme_summary
    assert "pydantic>=2.0" in report.declared_dependencies
    assert "sample-cli = sample.main:run" in report.entry_points
    assert "tests/test_math.py" in report.test_files
    assert "src/sample/broken.py" in report.parse_errors

    assert len(index.find_by_name("add")) == 1
    assert graph.impact_area("sample.math_ops") == ["sample.main", "tests.test_math"]


def test_repository_analyzer_missing_path_raises_repository_error(tmp_path: Path) -> None:
    """Verify analyzing a missing directory fails with RepositoryError."""
    with pytest.raises(RepositoryError, match="not found"):
        RepositoryAnalyzer().analyze(tmp_path / "does_not_exist")


def test_repository_importer_enforces_allowlist_and_sanitizes_names(tmp_path: Path) -> None:
    """Verify RepositoryImporter rejects paths outside allowlist and unsafe names."""
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    repo_ok = allowed / "demo"
    repo_ok.mkdir(parents=True)
    outside.mkdir(parents=True)

    importer = RepositoryImporter(
        workspace_dir=tmp_path / "workspace",
        allowed_roots=[allowed],
    )

    imported = importer.import_local(repo_ok)
    assert imported.name == "demo"
    assert imported.source_type == "local"

    with pytest.raises(RepositoryImportError, match="outside configured allowed"):
        importer.import_local(outside)

    with pytest.raises(RepositoryImportError, match="Invalid or unsafe repository name"):
        importer.import_local(repo_ok, name="../escape")


def test_repository_analyzer_self_analyzes_personal_engineering_ai() -> None:
    """Verify RepositoryAnalyzer accurately analyzes this repository itself."""
    analyzer = RepositoryAnalyzer()
    report, index, graph = analyzer.analyze_with_index(PROJECT_ROOT)

    assert report.parse_errors == {}
    assert report.dependency_cycles == []
    assert "personal_ai.core.orchestrator" in report.python_modules
    assert "personal_ai.repository.analyzer" in report.python_modules
    assert len(index.find_by_name("Orchestrator")) == 1
    assert "personal_ai.core.orchestrator" in graph.impact_area("personal_ai.models.router")
