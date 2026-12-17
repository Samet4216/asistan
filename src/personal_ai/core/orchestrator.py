"""Core Orchestrator coordinating task lifecycle, events, and model routing."""

from __future__ import annotations

import re
import time

from personal_ai.core.event_bus import EventBus
from personal_ai.core.exceptions import ModelProviderError, ModelRoutingError
from personal_ai.core.task_manager import (
    AgentRunRecord,
    TaskManager,
    TaskRecord,
    TaskStatus,
    TaskType,
)
from personal_ai.logging import get_logger
from personal_ai.models.provider import ChatMessage
from personal_ai.models.router import ModelRouter

DEFAULT_PROMPT_VERSION = "a1-v1"
DEFAULT_SYSTEM_PROMPT = (
    "You are Personal Engineering AI, a technically precise software and machine learning "
    "engineering assistant. Provide direct, accurate answers. Clearly distinguish verified facts "
    "from assumptions, never fabricate test or execution results, and state uncertainty explicitly."
)

_TASK_TYPE_KEYWORDS: dict[TaskType, tuple[str, ...]] = {
    TaskType.DEBUGGING: (
        "traceback",
        "exception",
        "stack trace",
        "stacktrace",
        "bug",
        "debug",
        "segfault",
        "crash",
        "fix error",
        "hata",
        "nan loss",
    ),
    TaskType.REPOSITORY_ANALYSIS: (
        "repository",
        "repo",
        "codebase",
        "architecture",
        "dependency graph",
        "file tree",
        "symbol index",
        "ast",
        "depo analiz",
        "mimari analiz",
    ),
    TaskType.MATHEMATICAL_REASONING: (
        "derivative",
        "integral",
        "gradient",
        "matrix",
        "eigenvalue",
        "theorem",
        "proof",
        "equation",
        "jacobian",
        "hessian",
        "laplace",
        "kalman",
        "backpropagation",
        "türev",
        "matematik",
    ),
    TaskType.CODING: (
        "implement",
        "refactor",
        "function",
        "class",
        "python",
        "pytest",
        "unit test",
        "script",
        "code",
        "kod yaz",
        "fonksiyon",
    ),
}


def classify_task_type(prompt: str) -> TaskType:
    """Deterministically classify a user prompt into a ``TaskType``."""
    normalized = prompt.lower()
    best_type = TaskType.GENERAL
    best_score = 0

    for task_type, keywords in _TASK_TYPE_KEYWORDS.items():
        score = 0
        for kw in keywords:
            pattern = r"(?:\b|_)" + re.escape(kw) + r"(?:\b|_)"
            matches = re.findall(pattern, normalized)
            if matches:
                weight = 2 if " " in kw or len(kw) > 8 else 1
                score += len(matches) * weight
        if score > best_score:
            best_score = score
            best_type = task_type

    return best_type


def _summarize_text(text: str, max_chars: int = 160) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return f"{collapsed[: max_chars - 3]}..."


class Orchestrator:
    """Central coordination layer managing task execution without writing code directly."""

    def __init__(
        self,
        *,
        model_router: ModelRouter,
        task_manager: TaskManager | None = None,
        event_bus: EventBus | None = None,
        prompt_version: str = DEFAULT_PROMPT_VERSION,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        check_availability: bool = False,
    ) -> None:
        self._model_router = model_router
        self._task_manager = task_manager or TaskManager()
        self._event_bus = event_bus or EventBus()
        self._prompt_version = prompt_version
        self._system_prompt = system_prompt
        self._check_availability = check_availability
        self._logger = get_logger("core.orchestrator")

    @property
    def task_manager(self) -> TaskManager:
        """Return the underlying TaskManager."""
        return self._task_manager

    @property
    def event_bus(self) -> EventBus:
        """Return the underlying EventBus."""
        return self._event_bus

    @property
    def model_router(self) -> ModelRouter:
        """Return the underlying ModelRouter."""
        return self._model_router

    def submit_task(
        self,
        prompt: str,
        *,
        title: str | None = None,
        task_type: TaskType | None = None,
        model_alias: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> TaskRecord:
        """Execute a task through the core lifecycle and return its final ``TaskRecord``."""
        initial_type = task_type or TaskType.GENERAL
        task = self._task_manager.create_task(
            description=prompt,
            title=title,
            task_type=initial_type,
        )
        self._event_bus.emit(
            "task.created",
            {"task_id": task.task_id, "task_type": initial_type.value},
        )

        # Phase 1: Analyze & Route
        self._task_manager.transition_task(
            task.task_id,
            TaskStatus.ANALYZING,
            reason="Classifying request and resolving model provider",
        )
        self._event_bus.emit("task.analyzing", {"task_id": task.task_id})

        resolved_type = task_type if task_type is not None else classify_task_type(prompt)
        if resolved_type != initial_type:
            self._task_manager.set_task_type(task.task_id, resolved_type)

        try:
            chosen_alias, provider = self._model_router.resolve(
                resolved_type,
                model_alias=model_alias,
                check_availability=self._check_availability,
            )
        except ModelRoutingError as exc:
            error_msg = str(exc)
            self._logger.error(
                "Model routing failed",
                extra={"context": {"task_id": task.task_id, "error": error_msg}},
            )
            failed_task = self._task_manager.fail_task(task.task_id, error_msg)
            self._event_bus.emit(
                "task.failed",
                {"task_id": task.task_id, "error": error_msg},
            )
            return failed_task

        model_info = provider.get_model_info()
        self._task_manager.record_event(
            task.task_id,
            "model_routed",
            {
                "model_alias": chosen_alias,
                "provider": model_info.provider,
                "model_name": model_info.model_name,
                "task_type": resolved_type.value,
            },
        )
        self._event_bus.emit(
            "task.routed",
            {
                "task_id": task.task_id,
                "model_alias": chosen_alias,
                "provider": model_info.provider,
                "model_name": model_info.model_name,
            },
        )

        # Phase 2: Execute via ModelProvider
        self._task_manager.transition_task(
            task.task_id,
            TaskStatus.EXECUTING,
            reason=f"Executing via model '{chosen_alias}' ({model_info.model_name})",
        )
        self._event_bus.emit(
            "task.executing",
            {"task_id": task.task_id, "model_alias": chosen_alias},
        )

        messages = [
            ChatMessage(role="system", content=self._system_prompt),
            ChatMessage(role="user", content=prompt.strip()),
        ]

        started = time.perf_counter()
        try:
            response = provider.generate(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
            )
        except (ModelProviderError, Exception) as exc:
            duration_ms = int((time.perf_counter() - started) * 1000)
            error_msg = str(exc)
            self._task_manager.record_run(
                task.task_id,
                AgentRunRecord(
                    task_id=task.task_id,
                    model_provider=model_info.provider,
                    model_name=model_info.model_name,
                    model_version=model_info.model_version,
                    prompt_version=self._prompt_version,
                    status=TaskStatus.FAILED.value,
                    duration_ms=duration_ms,
                    result_summary=_summarize_text(error_msg),
                ),
            )
            self._logger.error(
                "Model execution failed",
                extra={
                    "context": {
                        "task_id": task.task_id,
                        "model_alias": chosen_alias,
                        "provider": model_info.provider,
                        "model_name": model_info.model_name,
                        "duration_ms": duration_ms,
                        "error": error_msg,
                    }
                },
            )
            failed_task = self._task_manager.fail_task(task.task_id, error_msg)
            self._event_bus.emit(
                "task.failed",
                {"task_id": task.task_id, "error": error_msg},
            )
            return failed_task

        # Phase 3: Record Telemetry & Complete
        run_record = AgentRunRecord(
            task_id=task.task_id,
            model_provider=response.provider,
            model_name=response.model_name,
            model_version=response.model_version,
            prompt_version=self._prompt_version,
            status=TaskStatus.COMPLETED.value,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            duration_ms=response.duration_ms,
            result_summary=_summarize_text(response.content),
        )
        self._task_manager.record_run(task.task_id, run_record)
        completed_task = self._task_manager.complete_task(task.task_id, response.content)

        self._logger.info(
            "Task completed successfully",
            extra={
                "context": {
                    "task_id": task.task_id,
                    "task_type": resolved_type.value,
                    "model_alias": chosen_alias,
                    "provider": response.provider,
                    "model_name": response.model_name,
                    "prompt_version": self._prompt_version,
                    "input_tokens": response.input_tokens,
                    "output_tokens": response.output_tokens,
                    "duration_ms": response.duration_ms,
                }
            },
        )
        self._event_bus.emit(
            "task.completed",
            {
                "task_id": task.task_id,
                "run_id": run_record.run_id,
                "duration_ms": response.duration_ms,
            },
        )
        return completed_task
