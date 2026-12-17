"""End-to-end Milestone A1 integration tests across config, router, provider, and orchestrator."""

from __future__ import annotations

import json
from pathlib import Path

import httpx

from personal_ai.core.orchestrator import Orchestrator
from personal_ai.core.task_manager import TaskStatus, TaskType
from personal_ai.models.router import ModelRouter, load_models_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_a1_end_to_end_pipeline_routes_coding_and_math_through_ollama_http() -> None:
    """Verify full A1 stack from models.yaml through OllamaProvider HTTP layer."""
    requested_models: list[str] = []

    def mock_ollama_handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        body = json.loads(request.content.decode("utf-8"))
        model_name = body["model"]
        requested_models.append(model_name)
        return httpx.Response(
            200,
            json={
                "model": model_name,
                "message": {"role": "assistant", "content": f"Answered by {model_name}"},
                "prompt_eval_count": 25,
                "eval_count": 11,
                "done_reason": "stop",
            },
        )

    models_cfg = load_models_config(project_root=PROJECT_ROOT)
    router = ModelRouter.from_config(
        models_cfg,
        transport=httpx.MockTransport(mock_ollama_handler),
    )
    orchestrator = Orchestrator(model_router=router)

    coding_task = orchestrator.submit_task("Implement a Python class for a ring buffer")
    math_task = orchestrator.submit_task("Explain the Jacobian matrix and gradient proof")

    assert coding_task.status == TaskStatus.COMPLETED
    assert coding_task.task_type == TaskType.CODING
    assert coding_task.result == "Answered by qwen2.5:7b-instruct-q4_K_M"

    assert math_task.status == TaskStatus.COMPLETED
    assert math_task.task_type == TaskType.MATHEMATICAL_REASONING
    assert math_task.result == "Answered by deepseek-r1:7b"

    assert requested_models == [
        "qwen2.5:7b-instruct-q4_K_M",
        "deepseek-r1:7b",
    ]
    assert len(orchestrator.task_manager.list_tasks(status=TaskStatus.COMPLETED)) == 2
