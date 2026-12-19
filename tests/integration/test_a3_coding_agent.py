"""End-to-end Milestone A3 integration test via CLI `personal-ai code`."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from personal_ai.agents.coding_agent import CodingAgent
from personal_ai.interface import cli as cli_module
from personal_ai.interface.cli import app
from personal_ai.models.router import ModelRouter, load_models_config

runner = CliRunner()
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_a3_cli_code_command_end_to_end_with_isolated_branch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `personal-ai code` creates a Git branch, applies Ollama patch, and outputs diff."""
    repo = tmp_path / "sample_repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "greeter.py").write_text(
        'def greet(name: str) -> str:\n    return f"Hello {name}"\n',
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-b", "main"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "Test"],
        cwd=str(repo),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=str(repo),
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(
        ["git", "commit", "-m", "init"],
        cwd=str(repo),
        check=True,
        capture_output=True,
    )

    patch_text = (
        "FILE: src/greeter.py\n"
        "<<<<<<< SEARCH\n"
        '    return f"Hello {name}"\n'
        "=======\n"
        '    return f"Hello, {name}!"\n'
        ">>>>>>> REPLACE\n"
    )

    def mock_ollama(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:7b-instruct-q4_K_M",
                "message": {"role": "assistant", "content": patch_text},
                "prompt_eval_count": 90,
                "eval_count": 35,
                "done_reason": "stop",
            },
        )

    models_cfg = load_models_config(project_root=PROJECT_ROOT)
    router = ModelRouter.from_config(models_cfg, transport=httpx.MockTransport(mock_ollama))
    agent = CodingAgent(model_router=router)

    def _fake_builder(
        _models_config_path: Path | None,
        *,
        check_availability: bool = False,
    ) -> CodingAgent:
        return agent

    monkeypatch.setattr(cli_module, "_build_coding_agent", _fake_builder)

    result = runner.invoke(
        app,
        [
            "code",
            str(repo),
            "Add comma and exclamation mark to greet()",
            "--branch",
            "agent/greet-punctuation",
            "--json",
        ],
    )

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["status"] == "COMPLETED"
    assert payload["branch_name"] == "agent/greet-punctuation"
    assert payload["changed_files"] == ["src/greeter.py"]
    assert "Hello, {name}!" in payload["diff"]

    # Confirm main branch itself still has the unmodified original content
    main_show = subprocess.run(
        ["git", "show", "main:src/greeter.py"],
        cwd=str(repo),
        check=True,
        capture_output=True,
        text=True,
    )
    assert 'return f"Hello {name}"' in main_show.stdout
