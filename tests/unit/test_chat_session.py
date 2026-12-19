"""Unit tests for Milestone A9 interactive ChatSession."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from personal_ai.core.orchestrator import Orchestrator
from personal_ai.core.task_manager import TaskType
from personal_ai.interface.chat import ChatSession
from personal_ai.memory import SQLiteMemoryStore
from personal_ai.models.provider import ChatMessage, ModelInfo, ModelProvider, ModelResponse
from personal_ai.models.router import ModelRouter
from personal_ai.tracking import ProjectTracker


class _EchoChatProvider(ModelProvider):
    def __init__(self) -> None:
        self.last_user_content: str = ""

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> ModelResponse:
        del temperature, max_tokens, timeout_seconds
        self.last_user_content = messages[-1].content
        return ModelResponse(
            content="Verified response from mock provider.",
            provider="mock",
            model_name="mock-chat-v1",
            input_tokens=20,
            output_tokens=6,
            duration_ms=4,
            finish_reason="stop",
        )

    def get_model_info(self) -> ModelInfo:
        return ModelInfo(
            provider="mock",
            model_name="mock-chat-v1",
            context_length=2048,
            is_local=True,
            capabilities=("general",),
        )

    def is_available(self) -> bool:
        return True


def test_chat_session_slash_commands_memory_recall_and_bounded_history(tmp_path: Path) -> None:
    provider = _EchoChatProvider()
    router = ModelRouter(
        providers={"local_chat": provider},
        default_model="local_chat",
        routing={TaskType.GENERAL: "local_chat"},
    )
    orchestrator = Orchestrator(model_router=router)
    memory = SQLiteMemoryStore(tmp_path / "memory.sqlite3")
    tracker = ProjectTracker(tmp_path / "tracking.sqlite3")

    session = ChatSession(
        orchestrator=orchestrator,
        memory_store=memory,
        project_tracker=tracker,
        max_history_turns=2,
    )

    assert "Available session commands" in session.handle_input("/help").output
    assert "local_chat" in session.handle_input("/models").output
    assert "No tracked projects" in session.handle_input("/projects").output

    saved = session.handle_input("/remember identity | GPU | RTX 4050 6GB VRAM")
    assert "Saved memory" in saved.output
    assert "RTX 4050" in session.handle_input("/memory RTX").output

    # Secret rejection still works through /remember
    blocked = session.handle_input("/remember identity | Bad | sk-1234567890abcdefghijklmnop")
    assert "Could not save memory" in blocked.output

    # Prompting invokes Orchestrator and injects matching memory
    turn1 = session.handle_input("RTX 4050 ile eğitim nasıl gider?")
    assert turn1.output == "Verified response from mock provider."
    assert turn1.model_name == "mock-chat-v1"
    assert "RTX 4050 6GB VRAM" in provider.last_user_content
    assert session.history_length == 1

    # History stays bounded to max_history_turns=2
    session.handle_input("Second turn")
    session.handle_input("Third turn")
    assert session.history_length == 2

    session.handle_input("/clear")
    assert session.history_length == 0
    assert session.handle_input("/exit").should_exit is True
