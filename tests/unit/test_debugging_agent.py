"""Unit and integration tests for Milestone A5 DebuggingAgent."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from personal_ai.agents.debugging_agent import DebuggingAgent
from personal_ai.core.task_manager import TaskStatus, TaskType
from personal_ai.models.provider import ChatMessage, ModelInfo, ModelProvider, ModelResponse
from personal_ai.models.router import ModelRouter


class _ScriptedDebugProvider(ModelProvider):
    """Deterministic fake provider returning scripted responses per iteration."""

    def __init__(self, responses: Sequence[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list[ChatMessage]] = []

    def generate(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout_seconds: float | None = None,
    ) -> ModelResponse:
        del temperature, max_tokens, timeout_seconds
        idx = min(len(self.calls), len(self._responses) - 1)
        self.calls.append(list(messages))
        return ModelResponse(
            content=self._responses[idx],
            provider="scripted_debug",
            model_name="mock-debugger",
            input_tokens=40,
            output_tokens=25,
            duration_ms=5,
            finish_reason="stop",
        )

    def get_model_info(self) -> ModelInfo:
        return ModelInfo(
            provider="scripted_debug",
            model_name="mock-debugger",
            context_length=2048,
            is_local=True,
            capabilities=("debugging",),
        )

    def is_available(self) -> bool:
        return True


def _make_router(provider: ModelProvider) -> ModelRouter:
    return ModelRouter(
        providers={"debugger": provider},
        default_model="debugger",
        routing={TaskType.DEBUGGING: "debugger"},
    )


def test_debugging_agent_exits_immediately_when_tests_already_pass(tmp_path: Path) -> None:
    (tmp_path / "test_ok.py").write_text(
        "def test_pass() -> None:\n    assert True\n",
        encoding="utf-8",
    )
    provider = _ScriptedDebugProvider(["should not be called"])
    agent = DebuggingAgent(model_router=_make_router(provider))

    result = agent.debug(repo_path=tmp_path, test_paths=["test_ok.py"])

    assert result.status == TaskStatus.COMPLETED
    assert result.iterations_run == 0
    assert result.final_report.succeeded is True
    assert len(provider.calls) == 0


def test_debugging_agent_rolls_back_bad_fix_and_succeeds_on_second_hypothesis(
    tmp_path: Path,
) -> None:
    (tmp_path / "calc.py").write_text(
        "def divide(a: float, b: float) -> float:\n    return a - b\n",
        encoding="utf-8",
    )
    (tmp_path / "test_calc.py").write_text(
        "from calc import divide\n\ndef test_divide() -> None:\n    assert divide(6, 2) == 3\n",
        encoding="utf-8",
    )

    wrong_fix = (
        "HYPOTHESIS: Operator should be multiplication instead of subtraction\n"
        "FILE: calc.py\n"
        "<<<<<<< SEARCH\n"
        "    return a - b\n"
        "=======\n"
        "    return a * b\n"
        ">>>>>>> REPLACE\n"
    )
    correct_fix = (
        "HYPOTHESIS: Operator should be division instead of subtraction\n"
        "FILE: calc.py\n"
        "<<<<<<< SEARCH\n"
        "    return a - b\n"
        "=======\n"
        "    return a / b\n"
        ">>>>>>> REPLACE\n"
    )

    provider = _ScriptedDebugProvider([wrong_fix, correct_fix])
    agent = DebuggingAgent(model_router=_make_router(provider))

    result = agent.debug(
        repo_path=tmp_path,
        test_paths=["test_calc.py"],
        target_files=["calc.py"],
        max_iterations=3,
    )

    assert result.status == TaskStatus.COMPLETED
    assert result.iterations_run == 2
    assert result.initial_report.succeeded is False
    assert result.final_report.succeeded is True
    assert result.attempts[0].rolled_back is True
    assert result.attempts[0].succeeded is False
    assert result.attempts[1].succeeded is True
    assert result.changed_files == ("calc.py",)
    assert "return a / b" in (tmp_path / "calc.py").read_text(encoding="utf-8")

    # Second prompt must include the first failed hypothesis so it is not repeated
    second_user_prompt = provider.calls[1][1].content
    assert "multiplication instead of subtraction" in second_user_prompt


def test_debugging_agent_stops_at_max_iterations_and_preserves_original_file(
    tmp_path: Path,
) -> None:
    original = "def add(a: int, b: int) -> int:\n    return a - b\n"
    (tmp_path / "math_mod.py").write_text(original, encoding="utf-8")
    (tmp_path / "test_math_mod.py").write_text(
        "from math_mod import add\n\ndef test_add() -> None:\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    bad_syntax_fix = (
        "HYPOTHESIS: Broken syntax edit\n"
        "FILE: math_mod.py\n"
        "<<<<<<< SEARCH\n"
        "    return a - b\n"
        "=======\n"
        "    return a +\n"
        ">>>>>>> REPLACE\n"
    )
    provider = _ScriptedDebugProvider([bad_syntax_fix, bad_syntax_fix])
    agent = DebuggingAgent(model_router=_make_router(provider))

    result = agent.debug(
        repo_path=tmp_path,
        test_paths=["test_math_mod.py"],
        target_files=["math_mod.py"],
        max_iterations=2,
    )

    assert result.status == TaskStatus.FAILED
    assert result.iterations_run == 2
    assert result.error is not None
    assert (tmp_path / "math_mod.py").read_text(encoding="utf-8") == original
