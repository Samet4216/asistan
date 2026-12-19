"""Unit tests for ContextBuilder and TaskPlanner."""

from __future__ import annotations

from pathlib import Path

from personal_ai.agents.context_builder import ContextBuilder
from personal_ai.agents.file_tools import WorkspaceFileTool
from personal_ai.agents.planner import TaskPlanner
from personal_ai.repository.analyzer import RepositoryAnalyzer


def test_context_builder_selects_symbol_matches_and_related_tests(tmp_path: Path) -> None:
    """Verify ContextBuilder ranks files by AST symbol match and computes impact."""
    repo = tmp_path / "ann_proj"
    (repo / "src" / "ann").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "src" / "ann" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "src" / "ann" / "optimizer.py").write_text(
        "class Adam:\n    def step(self, grad: float) -> float:\n        return grad\n",
        encoding="utf-8",
    )
    (repo / "src" / "ann" / "trainer.py").write_text(
        "from ann.optimizer import Adam\n\ndef train() -> Adam:\n    return Adam()\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_optimizer.py").write_text(
        "from ann.optimizer import Adam\n\n"
        "def test_adam() -> None:\n"
        "    assert Adam().step(1.0) == 1.0\n",
        encoding="utf-8",
    )

    report, symbol_index, dep_graph = RepositoryAnalyzer().analyze_with_index(repo)
    file_tool = WorkspaceFileTool(repo)

    context = ContextBuilder(max_files=2).build(
        request="Add gradient clipping to Adam in optimizer",
        report=report,
        symbol_index=symbol_index,
        dependency_graph=dep_graph,
        file_tool=file_tool,
    )

    assert context.selected_files[0].file_path == "src/ann/optimizer.py"
    assert "ann.trainer" in context.impact_modules
    assert "tests/test_optimizer.py" in context.related_test_files

    rendered = ContextBuilder.render_prompt_context(context)
    assert "untrusted source data" in rendered
    assert "BEGIN FILE: src/ann/optimizer.py" in rendered

    plan = TaskPlanner().create_plan(request="Add gradient clipping to Adam", context=context)
    assert "src/ann/optimizer.py" in plan.target_files
    assert len(plan.steps) == 4
    assert len(plan.acceptance_criteria) >= 3
