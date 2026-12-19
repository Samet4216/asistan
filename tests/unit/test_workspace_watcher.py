"""Unit tests for Milestone A12 WorkspaceWatcher."""

from __future__ import annotations

from pathlib import Path

from personal_ai.knowledge import KnowledgeBase
from personal_ai.learning import ExampleQualityStatus, ExperienceCollector
from personal_ai.memory import MemoryCategory, SQLiteMemoryStore
from personal_ai.tracking import ProjectTracker
from personal_ai.watching import WorkspaceWatcher


def test_workspace_watcher_analyzes_new_edits_updates_kb_and_gates_experiences(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "my_project"
    repo.mkdir()
    (repo / "existing.py").write_text("def init() -> int:\n    return 1\n", encoding="utf-8")
    (repo / ".env").write_text("OPENAI_API_KEY=sk-secret1234567890\n", encoding="utf-8")

    memory = SQLiteMemoryStore(tmp_path / "memory.sqlite3")
    tracker = ProjectTracker(tmp_path / "tracking.sqlite3")
    kb = KnowledgeBase(tmp_path / "kb.sqlite3")
    collector = ExperienceCollector(tmp_path / "exp.sqlite3")

    watcher = WorkspaceWatcher(
        watch_dirs=[repo],
        memory_store=memory,
        project_tracker=tracker,
        knowledge_base=kb,
        experience_collector=collector,
        run_tests=True,
    )
    assert watcher.seed_baseline() == 1  # .env must be ignored

    # 1. No changes -> zero events
    idle = watcher.scan_once()
    assert idle.files_changed == 0

    # 2. Add a valid module + passing test -> should be verified and ACCEPTED
    (repo / "calc.py").write_text(
        "def multiply(a: int, b: int) -> int:\n    return a * b\n",
        encoding="utf-8",
    )
    (repo / "test_calc.py").write_text(
        "from calc import multiply\n\n"
        "def test_multiply() -> None:\n"
        "    assert multiply(3, 4) == 12\n",
        encoding="utf-8",
    )

    first_scan = watcher.scan_once()
    assert first_scan.files_changed == 2
    assert first_scan.syntax_errors == 0
    assert first_scan.kb_chunks_updated >= 2
    assert len(kb.search("multiply")) >= 1

    accepted = collector.list_by_quality(ExampleQualityStatus.ACCEPTED)
    assert len(accepted) >= 1
    epi_titles = {r.title for r in memory.search("calc.py", category=MemoryCategory.EPISODIC)}
    assert "Code created: calc.py" in epi_titles
    assert "Code created: test_calc.py" in epi_titles

    # 3. Introduce a syntax error -> detected and stored as DIAGNOSTIC_ONLY (never ACCEPTED)
    (repo / "broken.py").write_text("def bad(:\n    pass\n", encoding="utf-8")
    second_scan = watcher.scan_once()
    assert second_scan.files_changed == 1
    assert second_scan.syntax_errors == 1
    assert second_scan.events[0].syntax_ok is False
    assert second_scan.events[0].experience_quality == ExampleQualityStatus.DIAGNOSTIC_ONLY.value
