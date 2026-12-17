# Architecture Overview

This document describes the **currently implemented** architecture of Personal Engineering AI (Milestones **M0** and **A1**). Future components listed in `TECHNICAL_SPECIFICATION.md` are intentionally omitted until implemented and verified.

## High-Level Component Flow (M0 + A1)

```text
CLI (`personal_ai.interface.cli`)
  │
  ▼
Configuration & Structured Logging (`config.py`, `logging.py`)
  │
  ▼
Core Orchestrator (`core/orchestrator.py`)
  ├── TaskManager (`core/task_manager.py`)  ──► State machine, TaskEvents, AgentRunRecords
  ├── EventBus (`core/event_bus.py`)        ──► Synchronous domain event pub/sub
  └── ModelRouter (`models/router.py`)      ──► TaskType -> ModelProvider resolution
        ├── OllamaProvider (`models/local_provider.py`)
        └── OpenAICompatibleProvider (`models/external_provider.py`)
```

## Layers & Responsibilities

### 1. Configuration & Logging (`src/personal_ai/config.py`, `src/personal_ai/logging.py`)

- **`AppSettings` (`pydantic-settings`):** Loads configuration with strict schema validation (`extra="forbid"`) using the precedence order:
  1. Environment variables (`PERSONAL_AI_*`, nested delimiter `__`)
  2. Optional `.env` file
  3. YAML file (`config/app.yaml` or `--config`)
  4. Built-in defaults
- **Structured Logging:** Standard library `logging` configured under the `personal_ai` namespace with JSON or console formatters, optional file output, `stderr` streaming (keeping `stdout` clean for machine-readable CLI output), and `SecretRedactionFilter` masking common API keys, bearer tokens, passwords, and sensitive structured context keys.

### 2. Core Orchestration (`src/personal_ai/core/`)

- **`TaskManager` (`task_manager.py`):**
  - Owns the canonical task lifecycle state machine:
    `PENDING`, `ANALYZING`, `PLANNING`, `AWAITING_APPROVAL`, `EXECUTING`, `TESTING`, `REVISING`, `COMPLETED`, `FAILED`, `CANCELLED`.
  - Rejects illegal state transitions with `InvalidTaskTransitionError`.
  - Generates unique `task_id` values and records chronological `TaskEvent` and `AgentRunRecord` entries (provider, model name/version, prompt version, token usage, duration, status).
  - Returns defensive deep copies to prevent external callers from mutating internal state directly.
- **`EventBus` (`event_bus.py`):**
  - Typed in-process synchronous pub/sub supporting exact event names (`task.created`, `task.analyzing`, `task.routed`, `task.executing`, `task.completed`, `task.failed`) and wildcard `"*"` subscriptions.
  - Isolates subscriber errors by default while logging exceptions.
- **`Orchestrator` (`orchestrator.py`):**
  - Coordinates `TaskManager`, `EventBus`, and `ModelRouter` without writing code directly.
  - Classifies prompts deterministically into `TaskType` (`general`, `coding`, `repository_analysis`, `mathematical_reasoning`, `debugging`) unless explicitly overridden.
  - Records run telemetry (`AgentRunRecord`) for both successful and failed model invocations.

### 3. Model Abstraction & Routing (`src/personal_ai/models/`)

- **`ModelProvider` (`provider.py`):** Abstract interface (`generate`, `get_model_info`, `is_available`) isolating application logic from specific model vendors.
- **`OllamaProvider` (`local_provider.py`):** HTTP client (`httpx`) targeting Ollama `/api/chat` and `/api/tags`, enforcing explicit `num_ctx` (default `2048` for 6 GB VRAM) and connect/read timeouts, mapping transport failures to `ModelTimeoutError`, `ModelConnectionError`, and `ModelProviderError`.
- **`OpenAICompatibleProvider` (`external_provider.py`):** HTTP client targeting `/chat/completions`. Reads API keys dynamically from the configured environment variable name (`api_key_env`) and omits credentials from `repr`, `ModelInfo`, and logs.
- **`ModelRouter` (`router.py`):** Loads declarative provider profiles and routing rules from `config/models.yaml`, supports explicit alias overrides, and walks `fallback_order` when availability probing is enabled.

### 4. CLI Entry Point (`src/personal_ai/interface/cli.py`)

Exposes Typer commands:
- `personal-ai version`
- `personal-ai check-config`
- `personal-ai info [--json]`
- `personal-ai models [--check] [--json]`
- `personal-ai run "<prompt>" [--task-type] [--model] [--max-tokens] [--temperature] [--check-availability] [--json]`
