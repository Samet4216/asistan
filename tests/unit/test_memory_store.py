"""Unit tests for Milestone A6 SQLiteMemoryStore and AGENTS.md Section 7 policies."""

from __future__ import annotations

from pathlib import Path

import pytest

from personal_ai.core.exceptions import MemorySecurityError, MemoryStoreError
from personal_ai.memory import (
    MemoryCategory,
    SQLiteMemoryStore,
    VerificationStatus,
)


def test_memory_store_adds_all_four_categories_and_searches(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite3")

    r_id = store.add(
        category=MemoryCategory.IDENTITY,
        title="GPU Hardware",
        content="NVIDIA GeForce RTX 4050 Laptop GPU with 6 GB VRAM",
        source="nvidia-smi",
        confidence=1.0,
        verification_status=VerificationStatus.VERIFIED,
        tags=("hardware", "cuda"),
    )
    r_proj = store.add(
        category=MemoryCategory.PROJECT,
        title="Transformer Norm Choice",
        content="Decoder uses Pre-LN RMSNorm with RoPE and SwiGLU",
        source="neural_network/architecture/decoder.py",
        confidence=1.0,
        verification_status=VerificationStatus.VERIFIED,
        project_id="personal-ai",
    )
    r_epi = store.add(
        category=MemoryCategory.EPISODIC,
        title="B4 RTX 4050 Run",
        content="60 steps in bfloat16 reached val_loss 4.2394 at 163.40 MB VRAM",
        source="pytest+benchmark",
        confidence=0.95,
        verification_status=VerificationStatus.VERIFIED,
        project_id="personal-ai",
    )
    r_skill = store.add(
        category=MemoryCategory.SKILL,
        title="Windows Ruff Sandbox Flag",
        content="Pass --no-cache to ruff inside restricted Windows sandboxes",
        source="observed-workflow",
        confidence=0.9,
        verification_status=VerificationStatus.OBSERVED,
    )

    assert all(res.created for res in (r_id, r_proj, r_epi, r_skill))

    gpu_hits = store.search("RTX 4050")
    assert len(gpu_hits) == 2

    proj_hits = store.search(category=MemoryCategory.PROJECT, project_id="personal-ai")
    assert len(proj_hits) == 1
    assert proj_hits[0].title == "Transformer Norm Choice"


def test_memory_store_deduplicates_exact_records(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite3")

    first = store.add(
        category=MemoryCategory.SKILL,
        title="Pytest No Cache",
        content="Use -p no:cacheprovider on Windows sandbox",
        source="cli-run",
    )
    second = store.add(
        category=MemoryCategory.SKILL,
        title="Pytest No Cache",
        content="Use -p no:cacheprovider on Windows sandbox",
        source="cli-run-2",
    )

    assert first.created is True
    assert second.created is False
    assert second.duplicate_of == first.record.memory_id
    assert len(store.search()) == 1


def test_memory_store_preserves_contradictory_evidence_instead_of_overwriting(
    tmp_path: Path,
) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite3")

    first = store.add(
        category=MemoryCategory.PROJECT,
        title="Context Length",
        content="Default Ollama num_ctx is 4096",
        source="initial-note",
        project_id="personal-ai",
        topic_key="ollama-num-ctx",
        verification_status=VerificationStatus.INFERRED,
    )
    second = store.add(
        category=MemoryCategory.PROJECT,
        title="Context Length",
        content="Default Ollama num_ctx is 2048 for 6 GB VRAM safety",
        source="config/models.yaml",
        project_id="personal-ai",
        topic_key="ollama-num-ctx",
        verification_status=VerificationStatus.VERIFIED,
    )

    assert first.created is True
    assert second.created is True
    assert second.contradicts_id == first.record.memory_id

    # Both records must remain preserved in the database!
    assert store.get(first.record.memory_id) is not None
    assert store.get(second.record.memory_id) is not None
    pairs = store.list_contradictions()
    assert len(pairs) == 1
    assert pairs[0][0].memory_id == second.record.memory_id
    assert pairs[0][1].memory_id == first.record.memory_id


def test_memory_store_rejects_secrets_and_credentials(tmp_path: Path) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite3")

    secret_samples = [
        "My OpenAI key is sk-1234567890abcdefghijklmnop",
        "GitHub token ghp_1234567890abcdefghij1234567890",
        "password=super_secret_password_123",
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAK...",
    ]
    for sample in secret_samples:
        with pytest.raises(MemorySecurityError):
            store.add(
                category=MemoryCategory.IDENTITY,
                title="Secret Note",
                content=sample,
                source="user",
            )

    assert store.search() == []


def test_memory_store_mark_outdated_and_promote_verification_with_evidence(
    tmp_path: Path,
) -> None:
    store = SQLiteMemoryStore(tmp_path / "memory.sqlite3")

    res = store.add(
        category=MemoryCategory.PROJECT,
        title="CUDA Support",
        content="poyraz.env supports torch 2.6.0+cu124",
        source="initial-inference",
        confidence=0.6,
        verification_status=VerificationStatus.INFERRED,
    )
    mem_id = res.record.memory_id

    with pytest.raises(MemoryStoreError, match="evidence_source"):
        store.promote_verification(
            mem_id,
            new_status=VerificationStatus.VERIFIED,
            evidence_source="   ",
        )

    promoted = store.promote_verification(
        mem_id,
        new_status=VerificationStatus.VERIFIED,
        evidence_source="pytest tests/unit/test_nn_transformer.py",
        confidence=1.0,
    )
    assert promoted.verification_status == VerificationStatus.VERIFIED
    assert promoted.confidence == 1.0

    outdated = store.mark_outdated(mem_id)
    assert outdated.is_outdated is True
    assert store.search() == []
    assert len(store.search(include_outdated=True)) == 1
