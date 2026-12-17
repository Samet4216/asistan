"""Unit tests for Core Orchestrator task execution, routing, and telemetry."""

from __future__ import annotations

from collections.abc import Sequence

from personal_ai.core.event_bus import WILDCARD_EVENT, DomainEvent, EventBus
from personal_ai.core.exceptions import ModelTimeoutError
from personal_ai.core.orchestrator import (
    DEFAULT_PROMPT_VERSION,
    Orchestrator,
    classify_task_type,
)
from personal_ai.core.task_manager import TaskManager, TaskStatus, TaskType
from personal_ai.models.provider import ChatMessage, ModelInfo, ModelProvider, ModelResponse
from personal_ai.models.router import ModelRouter


class FakeProvider(ModelProvider):
    """Configurable test double for ModelProvider."""

    def __init__(
        self,
        model_name: str,
        *,
        reply: str = "Verified engineering response.",
        error: Exception | None = None,
    ) -> None:
        self._model_name = model_name
        self._reply = reply
        self._error = error
        self.received_messages: list[ChatMessage] = []

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> ModelResponse:
        self.received_messages = list(messages)
        if self._error is not None:
            raise self._error
        return ModelResponse(
            content=self._reply,
            provider="fake",
            model_name=self._model_name,
            model_version="v1",
            input_tokens=20,
            output_tokens=10,
            duration_ms=42,
            finish_reason="stop",
        )

    def get_model_info(self) -> ModelInfo:
        return ModelInfo(
            provider="fake",
            model_name=self._model_name,
            model_version="v1",
            context_length=2048,
            is_local=True,
        )

    def is_available(self) -> bool:
        return True


def test_classify_task_type_categories() -> None:
    """Verify deterministic task classification across core categories."""
    assert (
        classify_task_type("Implement a Python function with pytest unit test") == TaskType.CODING
    )
    assert classify_task_type("Debug this traceback exception and fix error") == TaskType.DEBUGGING
    assert (
        classify_task_type("Analyze the repository AST and dependency graph")
        == TaskType.REPOSITORY_ANALYSIS
    )
    assert (
        classify_task_type("Compute the derivative and gradient for backpropagation")
        == TaskType.MATHEMATICAL_REASONING
    )
    assert classify_task_type("Good morning, let us begin") == TaskType.GENERAL


def test_orchestrator_submit_task_completes_and_records_metrics() -> None:
    """Verify Orchestrator transitions task states, routes model, and records run telemetry."""
    coding_provider = FakeProvider("coder-7b", reply="def add(a: int, b: int) -> int: return a + b")
    math_provider = FakeProvider("reasoner-7b", reply="d/dx(x^2) = 2x")

    router = ModelRouter(
        providers={"coding": coding_provider, "reasoning": math_provider},
        default_model="coding",
        routing={
            TaskType.CODING: "coding",
            TaskType.MATHEMATICAL_REASONING: "reasoning",
        },
    )
    bus = EventBus()
    emitted: list[DomainEvent] = []
    bus.subscribe(WILDCARD_EVENT, emitted.append)

    orchestrator = Orchestrator(
        model_router=router,
        task_manager=TaskManager(),
        event_bus=bus,
    )

    record = orchestrator.submit_task("Compute the derivative and eigenvalue of the matrix")

    assert record.status == TaskStatus.COMPLETED
    assert record.task_type == TaskType.MATHEMATICAL_REASONING
    assert record.result == "d/dx(x^2) = 2x"
    assert record.error is None
    assert record.completed_at is not None

    assert len(record.runs) == 1
    run = record.runs[0]
    assert run.model_provider == "fake"
    assert run.model_name == "reasoner-7b"
    assert run.prompt_version == DEFAULT_PROMPT_VERSION
    assert run.input_tokens == 20
    assert run.output_tokens == 10
    assert run.duration_ms == 42

    emitted_types = [evt.event_type for evt in emitted]
    assert emitted_types == [
        "task.created",
        "task.analyzing",
        "task.routed",
        "task.executing",
        "task.completed",
    ]
    assert len(math_provider.received_messages) == 2
    assert math_provider.received_messages[0].role == "system"
    assert math_provider.received_messages[1].role == "user"


def test_orchestrator_records_failure_on_provider_timeout() -> None:
    """Verify model timeout marks task FAILED and stores failed run telemetry."""
    failing = FakeProvider("slow-7b", error=ModelTimeoutError("timed out after 30s"))
    router = ModelRouter(providers={"default": failing}, default_model="default")
    orchestrator = Orchestrator(model_router=router)

    record = orchestrator.submit_task("Implement parser in Python")

    assert record.status == TaskStatus.FAILED
    assert record.result is None
    assert record.error is not None
    assert "timed out" in record.error
    assert len(record.runs) == 1
    assert record.runs[0].status == "FAILED"


def test_orchestrator_records_failure_on_routing_error() -> None:
    """Verify unknown model alias fails task cleanly during ANALYZING."""
    provider = FakeProvider("coder-7b")
    router = ModelRouter(providers={"default": provider}, default_model="default")
    orchestrator = Orchestrator(model_router=router)

    record = orchestrator.submit_task("Write a script", model_alias="nonexistent")

    assert record.status == TaskStatus.FAILED
    assert record.error is not None
    assert "nonexistent" in record.error
    assert record.runs == []
