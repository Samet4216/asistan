"""End-to-end Milestone A2 integration tests (Import -> Analyze -> CLI output)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from typer.testing import CliRunner

from personal_ai.interface.cli import app
from personal_ai.repository.analyzer import RepositoryAnalyzer
from personal_ai.repository.importer import RepositoryImporter

runner = CliRunner()


def test_a2_end_to_end_import_analyze_and_cli_json(tmp_path: Path) -> None:
    """Verify importing a local Git repo, analyzing it, and querying via CLI."""
    origin_repo = tmp_path / "origin_ann"
    (origin_repo / "src" / "ann").mkdir(parents=True)
    (origin_repo / "src" / "ann" / "__init__.py").write_text("", encoding="utf-8")
    (origin_repo / "src" / "ann" / "optimizer.py").write_text(
        "class Adam:\n    def step(self) -> None:\n        pass\n",
        encoding="utf-8",
    )
    (origin_repo / "src" / "ann" / "trainer.py").write_text(
        "from ann.optimizer import Adam\n\ndef train() -> Adam:\n    return Adam()\n",
        encoding="utf-8",
    )
    subprocess.run(
        ["git", "init", "-b", "main"],
        cwd=str(origin_repo),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=str(origin_repo),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=str(origin_repo),
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=str(origin_repo), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "initial"],
        cwd=str(origin_repo),
        check=True,
        capture_output=True,
    )

    importer = RepositoryImporter(workspace_dir=tmp_path / "workspace")
    cloned = importer.import_remote(str(origin_repo), name="ann_copy", depth=None)

    report = RepositoryAnalyzer().analyze(cloned.root_path)
    assert report.git_info.is_git_repo is True
    assert report.parse_errors == {}

    cli_result = runner.invoke(
        app,
        [
            "analyze",
            str(cloned.root_path),
            "--symbol",
            "Adam",
            "--impact",
            "ann.optimizer",
            "--json",
        ],
    )
    assert cli_result.exit_code == 0
    payload = json.loads(cli_result.stdout)
    assert payload["report"]["repo_name"] == "ann_copy"
    matched_qualified = [sym["qualified_name"] for sym in payload["matched_symbols"]]
    assert "ann.optimizer.Adam" in matched_qualified
    assert "ann.optimizer.Adam.step" in matched_qualified
    assert payload["impact_area"]["impacted_modules"] == ["ann.trainer"]
