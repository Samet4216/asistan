"""Unit tests for Milestone A7 ExperienceCollector and ModelVersionRegistry."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from personal_ai.core.exceptions import MemorySecurityError
from personal_ai.core.task_manager import TaskType
from personal_ai.learning import (
    ExampleQualityStatus,
    ExperienceCollector,
    ExperienceOutcome,
    ModelRegistryError,
    ModelVersionEntry,
    ModelVersionRegistry,
)


def test_experience_collector_gates_verified_diagnostic_and_unverified_examples(
    tmp_path: Path,
) -> None:
    collector = ExperienceCollector(tmp_path / "experiences.sqlite3")

    accepted = collector.record(
        task_type=TaskType.CODING,
        prompt="Fix division bug in calc.py",
        response="ROUTE: coding",
        outcome=ExperienceOutcome.SUCCEEDED,
        verified_by_tests=True,
        model_provider="ollama",
        model_name="qwen2.5:7b-instruct-q4_K_M",
        project_id="personal-ai",
    )
    failed = collector.record(
        task_type=TaskType.DEBUGGING,
        prompt="Fix division bug in calc.py",
        response="return a * b",
        outcome=ExperienceOutcome.ROLLED_BACK,
        verified_by_tests=False,
        model_provider="ollama",
        model_name="qwen2.5:7b-instruct-q4_K_M",
        diagnostic_note="AssertionError: 12 != 3",
    )
    unverified = collector.record(
        task_type=TaskType.GENERAL,
        prompt="Explain RoPE",
        response="RoPE rotates Q and K pairs.",
        outcome=ExperienceOutcome.SUCCEEDED,
        verified_by_tests=False,
        model_provider="ollama",
        model_name="qwen2.5:7b-instruct-q4_K_M",
    )

    assert accepted.quality_status == ExampleQualityStatus.ACCEPTED
    assert failed.quality_status == ExampleQualityStatus.DIAGNOSTIC_ONLY
    assert unverified.quality_status == ExampleQualityStatus.REJECTED

    out_file = tmp_path / "train_candidates.jsonl"
    summary = collector.export_training_jsonl(out_file)

    assert summary.exported_count == 1
    assert summary.skipped_diagnostic_count == 1
    assert summary.skipped_rejected_count == 1

    lines = [line for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    row = json.loads(lines[0])
    assert row["experience_id"] == accepted.experience_id
    assert "ROUTE: coding" in row["text"]


def test_experience_collector_rejects_secrets(tmp_path: Path) -> None:
    collector = ExperienceCollector(tmp_path / "experiences.sqlite3")
    with pytest.raises(MemorySecurityError):
        collector.record(
            task_type=TaskType.CODING,
            prompt="Use key sk-1234567890abcdefghijklmnop",
            response="ok",
            outcome=ExperienceOutcome.SUCCEEDED,
            verified_by_tests=True,
            model_provider="ollama",
            model_name="qwen",
        )


def test_model_version_registry_enforces_benchmark_gate_and_supports_rollback(
    tmp_path: Path,
) -> None:
    registry = ModelVersionRegistry(tmp_path / "registry.json")

    v1 = ModelVersionEntry(
        version_id="conductor-v1",
        checkpoint_path="data/checkpoints/v1/best.pt",
        tokenizer_path="data/checkpoints/v1/tokenizer.json",
        benchmark_pass_rate=0.85,
        val_perplexity=12.4,
    )
    v2_bad = ModelVersionEntry(
        version_id="conductor-v2-bad",
        checkpoint_path="data/checkpoints/v2_bad/best.pt",
        tokenizer_path="data/checkpoints/v2_bad/tokenizer.json",
        benchmark_pass_rate=0.45,
        val_perplexity=35.0,
    )
    v2_good = ModelVersionEntry(
        version_id="conductor-v2",
        checkpoint_path="data/checkpoints/v2/best.pt",
        tokenizer_path="data/checkpoints/v2/tokenizer.json",
        benchmark_pass_rate=0.95,
        val_perplexity=8.2,
    )

    registry.register(v1)
    registry.register(v2_bad)
    registry.register(v2_good)

    assert registry.get_active() is None
    registry.promote("conductor-v1", min_pass_rate=0.8, max_perplexity=15.0)
    active = registry.get_active()
    assert active is not None and active.version_id == "conductor-v1"

    with pytest.raises(ModelRegistryError, match="benchmark_pass_rate"):
        registry.promote("conductor-v2-bad", min_pass_rate=0.8)

    # Promote v2_good; v1 must be preserved as previous_version_id for rollback
    registry.promote("conductor-v2", min_pass_rate=0.8, max_perplexity=10.0)
    active_v2 = registry.get_active()
    prev_v1 = registry.get_previous()
    assert active_v2 is not None and active_v2.version_id == "conductor-v2"
    assert prev_v1 is not None and prev_v1.version_id == "conductor-v1"

    # Rollback restores v1
    restored = registry.rollback()
    assert restored.version_id == "conductor-v1"
    active_after = registry.get_active()
    assert active_after is not None and active_after.version_id == "conductor-v1"
