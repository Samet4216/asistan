"""Unit tests for DependencyGraph import resolution, impact analysis, and cycle detection."""

from __future__ import annotations

from personal_ai.repository.ast_parser import PythonASTParser
from personal_ai.repository.dependency_graph import DependencyGraph


def test_dependency_graph_resolves_absolute_relative_and_external_imports() -> None:
    """Verify internal edges, transitive impact area, and stdlib vs third-party filtering."""
    parser = PythonASTParser()
    files = [
        parser.parse_source("", relative_path="src/pkg/__init__.py"),
        parser.parse_source(
            "import json\nimport numpy as np\n",
            relative_path="src/pkg/core.py",
        ),
        parser.parse_source(
            "from .core import x\nimport pydantic\n",
            relative_path="src/pkg/service.py",
        ),
        parser.parse_source(
            "from pkg import service\n",
            relative_path="src/pkg/cli.py",
        ),
    ]

    graph = DependencyGraph(files)

    assert graph.dependencies_of("pkg.service") == ["pkg.core"]
    assert graph.dependencies_of("pkg.cli") == ["pkg.service"]
    assert graph.dependents_of("pkg.core") == ["pkg.service"]
    assert graph.impact_area("pkg.core") == ["pkg.cli", "pkg.service"]
    assert graph.external_dependencies() == ["numpy", "pydantic"]
    assert graph.find_cycles() == []


def test_dependency_graph_detects_import_cycles() -> None:
    """Verify deterministic cycle detection on mutually importing modules."""
    parser = PythonASTParser()
    files = [
        parser.parse_source("import app.b\n", relative_path="src/app/a.py"),
        parser.parse_source("import app.a\n", relative_path="src/app/b.py"),
    ]

    graph = DependencyGraph(files)
    cycles = graph.find_cycles()

    assert cycles == [["app.a", "app.b", "app.a"]]
