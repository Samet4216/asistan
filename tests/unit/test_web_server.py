"""Unit and live localhost HTTP tests for Milestone A11 LocalWebServer."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

from personal_ai.core.orchestrator import Orchestrator
from personal_ai.core.task_manager import TaskType
from personal_ai.interface.chat import ChatSession
from personal_ai.interface.web_server import WebAppContext, WebServerError, create_web_server
from personal_ai.knowledge import KnowledgeBase
from personal_ai.memory import MemoryCategory, SQLiteMemoryStore
from personal_ai.models.provider import ChatMessage, ModelInfo, ModelProvider, ModelResponse
from personal_ai.models.router import ModelRouter
from personal_ai.tracking import ProjectTracker


class _MockWebProvider(ModelProvider):
    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> ModelResponse:
        del temperature, max_tokens, timeout_seconds
        return ModelResponse(
            content=f"Web reply to: {messages[-1].content[-40:]}",
            provider="mock",
            model_name="mock-web-v1",
            input_tokens=15,
            output_tokens=8,
            duration_ms=3,
            finish_reason="stop",
        )

    def get_model_info(self) -> ModelInfo:
        return ModelInfo(
            provider="mock",
            model_name="mock-web-v1",
            context_length=2048,
            is_local=True,
            capabilities=("general",),
        )

    def is_available(self) -> bool:
        return True


def _build_context(tmp_path: Path) -> WebAppContext:
    router = ModelRouter(
        providers={"local_chat": _MockWebProvider()},
        default_model="local_chat",
        routing={TaskType.GENERAL: "local_chat"},
    )
    orchestrator = Orchestrator(model_router=router)
    memory = SQLiteMemoryStore(tmp_path / "mem.sqlite3")
    memory.add(
        category=MemoryCategory.IDENTITY,
        title="GPU",
        content="RTX 4050 Laptop 6GB",
        source="nvidia-smi",
    )

    tracker = ProjectTracker(tmp_path / "trk.sqlite3")
    sample_repo = tmp_path / "demo_repo"
    sample_repo.mkdir()
    (sample_repo / "main.py").write_text("def run() -> None:\n    pass\n", encoding="utf-8")
    tracker.register_project(sample_repo, name="Demo Repo")

    kb = KnowledgeBase(tmp_path / "kb.sqlite3")
    (sample_repo / "notes.md").write_text(
        "Kalman filtresi durum kestirimi için kovaryans matrisini günceller.\n",
        encoding="utf-8",
    )
    kb.ingest([sample_repo / "notes.md"])

    session = ChatSession(
        orchestrator=orchestrator,
        memory_store=memory,
        project_tracker=tracker,
        knowledge_base=kb,
    )
    return WebAppContext(
        orchestrator=orchestrator,
        memory_store=memory,
        project_tracker=tracker,
        knowledge_base=kb,
        chat_session=session,
    )


def test_web_server_rejects_non_loopback_host(tmp_path: Path) -> None:
    ctx = _build_context(tmp_path)
    with pytest.raises(WebServerError, match="non-loopback"):
        create_web_server(ctx, host="0.0.0.0", port=0)


def test_web_server_serves_dashboard_and_rest_api_endpoints(tmp_path: Path) -> None:
    ctx = _build_context(tmp_path)
    server = create_web_server(ctx, host="127.0.0.1", port=0)
    port = int(server.server_address[1])
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    base = f"http://127.0.0.1:{port}"
    try:
        with httpx.Client(timeout=5.0) as client:
            html_res = client.get(f"{base}/")
            assert html_res.status_code == 200
            assert "Personal Engineering AI" in html_res.text

            health = client.get(f"{base}/api/health").json()
            assert health["status"] == "ok"
            assert health["models"] == 1
            assert health["projects"] == 1
            assert health["knowledge"]["documents"] == 1

            models = client.get(f"{base}/api/models").json()
            assert "local_chat" in models["models"]

            projects = client.get(f"{base}/api/projects").json()
            assert len(projects["projects"]) == 1

            mem = client.get(f"{base}/api/memory", params={"q": "RTX"}).json()
            assert len(mem["records"]) == 1

            kb = client.get(f"{base}/api/knowledge", params={"q": "Kalman"}).json()
            assert len(kb["hits"]) == 1

            chat = client.post(f"{base}/api/chat", json={"message": "Merhaba"}).json()
            assert "Web reply to:" in chat["output"]
            assert chat["model_name"] == "mock-web-v1"

            bad = client.post(f"{base}/api/chat", json={"message": ""})
            assert bad.status_code == 400
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3.0)
