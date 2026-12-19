"""Unit tests for Milestone A8 ProjectTracker."""

from __future__ import annotations

from pathlib import Path

import pytest

from personal_ai.core.exceptions import MemorySecurityError
from personal_ai.tracking import ActivityType, ProjectTracker, ProjectTrackerError


def test_project_tracker_registers_analyzes_and_logs_activities(tmp_path: Path) -> None:
    repo = tmp_path / "sample_repo"
    repo.mkdir()
    (repo / "app.py").write_text(
        "class Engine:\n    def run(self) -> int:\n        return 42\n",
        encoding="utf-8",
    )

    tracker = ProjectTracker(tmp_path / "tracking.sqlite3")
    proj = tracker.register_project(repo, name="Sample Repo", notes="Initial prototype")

    assert proj.project_id == "sample-repo"
    assert proj.module_count == 1
    assert proj.symbol_count == 2  # Engine + Engine.run

    # Re-registering updates in place instead of failing or duplicating
    refreshed = tracker.register_project(repo, name="Sample Repo")
    assert refreshed.project_id == proj.project_id
    assert len(tracker.list_projects()) == 1

    act = tracker.log_activity(
        project_id=proj.project_id,
        activity_type=ActivityType.TEST_RUN,
        summary="pytest passed 12/12",
        metadata={"passed": 12, "failed": 0},
        last_test_status="passed (12/12)",
    )
    assert act.activity_type == ActivityType.TEST_RUN

    updated = tracker.get_project(proj.project_id)
    assert updated is not None
    assert updated.last_test_status == "passed (12/12)"

    activities = tracker.list_activities(proj.project_id)
    assert len(activities) == 3  # register + refresh + test_run


def test_project_tracker_rejects_secrets_and_unknown_projects(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    tracker = ProjectTracker(tmp_path / "tracking.sqlite3")

    with pytest.raises(MemorySecurityError):
        tracker.register_project(repo, notes="API key sk-1234567890abcdefghijklmnop", analyze=False)

    with pytest.raises(ProjectTrackerError, match="not registered"):
        tracker.log_activity(
            project_id="nonexistent",
            activity_type=ActivityType.CODE_EDIT,
            summary="Edited file",
        )
