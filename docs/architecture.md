# Architecture Overview

This document describes the **currently implemented** architecture of Personal Engineering AI (Milestones **M0**, **A1–A12**, and **B0–B6**). Future components listed in `TECHNICAL_SPECIFICATION.md` are intentionally omitted until implemented and verified.

## High-Level Component Flow (M0 + A1 + A2 + A3)

```text
CLI (`personal_ai.interface.cli`)
  │
  ▼
Configuration & Structured Logging (`config.py`, `logging.py`)
  │
  ├──► Core Orchestrator (`core/orchestrator.py`)
  │      ├── TaskManager (`core/task_manager.py`)  ──► State machine, TaskEvents, AgentRunRecords
  │      ├── EventBus (`core/event_bus.py`)        ──► Synchronous domain event pub/sub
  │      └── ModelRouter (`models/router.py`)      ──► TaskType -> ModelProvider resolution
  │            ├── OllamaProvider (`models/local_provider.py`)
  │            ├── OpenAICompatibleProvider (`models/external_provider.py`)
  │            └── CustomTransformerProvider (`models/custom_provider.py`) [experimental]
  │
  ├──► Repository Analyzer (`repository/analyzer.py`)
  │      ├── RepositoryImporter (`repository/importer.py`)      ──► Local allowlist + safe remote clone
  │      ├── PythonASTParser (`repository/ast_parser.py`)       ──► Pluggable SourceParser (Python AST)
  │      ├── SymbolIndex (`repository/symbol_index.py`)         ──► Class/function/method index
  │      ├── DependencyGraph (`repository/dependency_graph.py`) ──► Imports, impact area, cycle detection
  │      └── GitManager (`repository/git_manager.py`)           ──► Shell-free Git metadata & branching
  │
  └──► Coding Agent (`agents/coding_agent.py`)
         ├── ContextBuilder (`agents/context_builder.py`) ──► Bounded AST/symbol file selection
         ├── TaskPlanner (`agents/planner.py`)            ──► Scoped implementation plans
         ├── WorkspaceFileTool (`agents/file_tools.py`)   ──► Traversal & secret-safe file I/O
         └── Patch Engine (`agents/patch.py`)             ──► Transactional SEARCH/REPLACE + rollback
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
- **`CustomTransformerProvider` (`custom_provider.py` — B6):** Experimental local `ModelProvider` lazily wrapping `neural_network.inference.TextGenerator.from_checkpoint(...)`. Keeps Track A completely independent of PyTorch when disabled (`enabled: false` in `config/models.yaml`) and records full token/latency telemetry into `AgentRunRecord`.
- **`ModelRouter` (`router.py`):** Loads declarative provider profiles (`ollama`, `openai_compatible`, `custom_transformer`) and routing rules from `config/models.yaml`, supports explicit alias overrides, and walks `fallback_order` when availability probing is enabled.

### 4. Repository Analysis (`src/personal_ai/repository/`)

- **`SourceParser` & `PythonASTParser` (`ast_parser.py`):** Language-extensible parser interface; Python implementation extracts classes, functions, async functions, methods, signatures, decorators, line ranges, docstrings, imports, call targets, and `__main__` guards without crashing on syntax-broken files.
- **`SymbolIndex` (`symbol_index.py`):** Deterministic lookup by exact/substring name, file path, dotted module name, and symbol type.
- **`DependencyGraph` (`dependency_graph.py`):** Resolves absolute and relative imports into internal module edges, separates third-party packages from Python stdlib (`sys.stdlib_module_names`), detects directed import cycles, and computes transitive `impact_area(module_name)` for change analysis.
- **`GitManager` (`git_manager.py`):** Shell-free `subprocess.run(["git", ...])` wrapper enforcing safe branch names, blocking Git option injection, and cloning untrusted repositories with `core.hooksPath` disabled.
- **`RepositoryImporter` (`importer.py`):** Registers local repositories (with optional allowlist enforcement) or clones remote URLs into `workspace/imported_repositories/` with path-traversal protection.
- **`RepositoryAnalyzer` (`analyzer.py`):** Builds a filtered file tree (skipping `.git`, `.venv`, caches, and secret/credential files like `.env`, `*.pem`, `*.key`), parses `pyproject.toml`/`requirements.txt`, locates tests and entry points, and returns a serializable `RepositoryAnalysisReport`.

### 5. Coding Agent (`src/personal_ai/agents/`)

- **`WorkspaceFileTool` (`file_tools.py`):** Confines all reads, writes, and rollbacks inside a single repository root, blocking path traversal (`..`), absolute paths, `.git`/`.venv`, secret files (`.env`, `*.pem`, `*.key`, `credentials.json`), and oversized files while preserving exact line endings.
- **`Patch Engine` (`patch.py`):** Parses `FILE / SEARCH / REPLACE` edit blocks, validates every match in memory before writing (atomic — zero partial writes on ambiguity or missing match), preserves CRLF/LF endings, and supports full `rollback_patch`.
- **`ContextBuilder` (`context_builder.py`):** Ranks relevant files using explicit targets, filename mentions, and `SymbolIndex` matches within a strict character budget (`max_context_chars`) and computes transitive `impact_modules` and `related_test_files`.
- **`TaskPlanner` (`planner.py`):** Produces minimal, scoped `TaskPlan` steps and acceptance criteria before any edit occurs.
- **`CodingAgent` (`coding_agent.py`):** Model-independent agent coordinating analysis, planning, isolated Git branch creation, `ModelProvider` patch generation, Python `ast.parse` syntax verification with automatic rollback on syntax errors, and unified diff reporting.
- **`DebuggingAgent` (`debugging_agent.py` — A5):** Hypothesis-driven self-correction loop pairing `TestRunner` with `ModelRouter`. Feeds failing pytest output and previously failed hypotheses into each iteration (preventing repeated failed fixes), applies atomic syntax-checked patches, rolls back unsuccessful attempts, enforces a strict `max_iterations` cap (`1..5`), and records every run in `TaskManager`.

### 6. From-Scratch Neural Network Track (`neural_network/` — Milestones B0–B5)

- **`math_ops.py` (B0):** Explicit tensor rank/shape/matmul validation (`ShapeError`), numerically stable `matmul`, `softmax`, `cross_entropy`, and `layer_norm` forward + analytical backward passes, and central-difference `numerical_gradient` / `check_gradients`.
- **`tokenizer/` (B1):**
  - `vocabulary.py`: Bidirectional token-ID registry with fixed special tokens (`<pad>=0`, `<unk>=1`, `<bos>=2`, `<eos>=3`, `<sep>=4`) and JSON persistence.
  - `bpe.py`: From-scratch Byte-Level BPE trainer and merge engine operating on raw UTF-8 bytes (256 base byte tokens) for 100% lossless English, Turkish, and source code encoding/decoding.
  - `tokenizer.py`: High-level `BPETokenizer` facade supporting NFC normalization, BOS/EOS markers, batch truncation/padding, and save/load.
- **`architecture/` (B2–B3):**
  - `config.py`: `TransformerConfig` dataclass with validation, head-dimension checks, and exact parameter / VRAM estimators.
  - `embedding.py`: `TokenEmbedding` (normal init `std=0.02`) and `RMSNorm` (FP32 variance accumulation for numerical stability).
  - `positional_encoding.py`: `RotaryPositionalEmbedding` (RoPE) + `apply_rope`, and `SinusoidalPositionalEncoding`.
  - `attention.py`: `MultiHeadCausalSelfAttention` with explicit upper-triangular causal mask buffer (`j > i` masked to `-inf`) and optional attention-weight return for verification.
  - `feed_forward.py`: `SwiGLUFFN` (`W_down(SiLU(W_gate(x)) * W_up(x))`).
  - `transformer_block.py`: Pre-LN `TransformerBlock` with residual connections.
  - `decoder.py`: `DecoderOnlyTransformer` with GPT-2 residual initialization scaling, optional weight tying, shifted next-token cross-entropy loss, and autoregressive `generate()` (greedy / temperature / top-k / EOS stop).
- **`data/` & `training/` (B4):**
  - `data/dataset.py`: Secret-safe corpus loader (`load_text_corpus`), deterministic disjoint document-level train/val splitter (`prepare_token_splits`), and shifted next-token `TokenBlockDataset`.
  - `training/config.py` & `training/scheduler.py`: `TrainingConfig` hyperparameter schema and `CosineWarmupScheduler` (linear warmup + cosine decay).
  - `training/checkpoint.py`: Atomic checkpoint persistence (`save_checkpoint` / `load_checkpoint`) with model/optimizer states, hyperparameters, and metrics history.
  - `training/trainer.py`: `Trainer` with decoupled-weight-decay AdamW, gradient accumulation, gradient clipping, CUDA AMP (`bfloat16`/`float16`), periodic train/val perplexity evaluation, overfitting detection, peak VRAM tracking, `best.pt`/`last.pt`/`run_metadata.json`, and `resume_from`.
- **`inference/` & `evaluation/` (B5):**
  - `inference/sampler.py`: `SamplingConfig`, CTRL-style `apply_repetition_penalty`, `apply_top_k_top_p` (nucleus), and `sample_next_token`.
  - `inference/generator.py`: Checkpoint-backed `TextGenerator` (`from_checkpoint`, greedy/temperature/top-k/top-p decoding, EOS & stop-sequence handling, latency & tok/s telemetry).
  - `evaluation/metrics.py` & `evaluation/benchmark.py`: Token-weighted `compute_perplexity` and deterministic `run_benchmark` suite producing serializable `BenchmarkReport` outputs to gate deployment.

### 7. Sandbox Execution & Test Engine (`src/personal_ai/execution/`, `src/personal_ai/testing/` — A4)

- **`SandboxExecutor` & `SandboxPolicy` (`execution/sandbox.py`):** Shell-free (`shell=False`) subprocess executor enforcing an executable allowlist (`python`, `pytest`, `ruff`, `mypy`, `git`), blocking dangerous Git subcommands (`push`, `remote`, `config`, `clean`, `reset`, and `-c` overrides even after `-C <dir>`), confining `cwd` inside `workspace_root`, scrubbing secret environment variables, blocking outbound proxy network access by default, enforcing strict timeouts, and truncating oversized output.
- **`TestRunner` (`testing/test_runner.py`):** Executes `pytest` and `py_compile` syntax checks inside `SandboxExecutor` and parses structured `TestRunReport` counts (`passed`, `failed`, `errors`, `skipped`) and `TestFailure` summaries.

### 8. Persistent Memory, Learning & Project Tracking (`memory/`, `learning/`, `tracking/` — A6–A8)

- **`SQLiteMemoryStore` (`memory/store.py`):** WAL-mode SQLite persistence for all four memory categories (`identity`, `project`, `episodic`, `skill`) with mandatory provenance (`source`), UTC timestamps, `confidence`, and `verification_status` (`verified`, `observed`, `inferred`, `untested`). Enforces secret rejection (`MemorySecurityError`), exact deduplication, contradiction preservation (`contradicts_id`), non-destructive `mark_outdated`, and evidence-gated `promote_verification`. See `docs/database.md` for the exact table schema.
- **`ExperienceCollector` (`learning/collector.py` — A7):** Records task outcomes in SQLite with secret scanning and strict quality gating (`ACCEPTED` only for test-verified successes; `DIAGNOSTIC_ONLY` for failed/rolled-back attempts; `REJECTED` for unverified outputs) and exports curated `ACCEPTED` examples to JSONL for periodic Track B training.
- **`ModelVersionRegistry` (`learning/registry.py` — A7):** Tracks trained custom Transformer checkpoints, gates `promote()` by benchmark pass-rate and perplexity thresholds, and preserves `previous_version_id` for atomic `rollback()`.
- **`ProjectTracker` (`tracking/tracker.py` — A8):** Explicit engineering-only SQLite tracker (`data/tracking.sqlite3`) recording registered projects (AST module/symbol counts + Git branch) and chronological technical activities with secret-rejection enforcement.
- **`KnowledgeBase` (`knowledge/store.py` — A10):** Incremental local document & paper ingestion (`.md`, `.txt`, `.py`, and optional `.pdf` via `pypdf`) using SQLite FTS5 (`unicode61` tokenizer) with BM25 ranking, SHA-256 change detection, secret-file skipping, and automatic source-cited passage injection in `ChatSession`.
- **`WorkspaceWatcher` (`watching/watcher.py` — A12):** Allowlisted background observer polling registered project directories, running AST/syntax checks on created/modified code, refreshing `KnowledgeBase`, logging `ProjectTracker` & `EPISODIC` memory entries, and gating `ExperienceCollector` examples (only test-verified edits become `ACCEPTED`; syntax errors become `DIAGNOSTIC_ONLY`).

### 9. CLI Entry Point (`src/personal_ai/interface/cli.py`)

Exposes Typer commands:
- `personal-ai version`
- `personal-ai check-config`
- `personal-ai info [--json]`
- `personal-ai models [--check] [--json]`
- `personal-ai run "<prompt>" [--task-type] [--model] [--max-tokens] [--temperature] [--check-availability] [--json]`
- `personal-ai analyze <path> [--symbol NAME] [--impact MODULE] [--json]`
- `personal-ai import-repo <source> [--name NAME] [--json]`
- `personal-ai code <repo_path> "<instruction>" [--file PATH] [--branch NAME] [--no-branch] [--dry-run] [--model ALIAS] [--json]`
- `personal-ai test <repo_path> [--target PATH] [--timeout SEC] [--json]`
- `personal-ai debug <repo_path> [--target PATH] [--file PATH] [--max-iterations N] [--model ALIAS] [--json]`
- `personal-ai memory add <category> <title> <content> --source SRC [--project P] [--topic K] [--status S] [--json]`
- `personal-ai memory search [query] [--category C] [--project P] [--include-outdated] [--json]`
- `personal-ai project register <path> [--name NAME] [--notes TEXT] [--json]`
- `personal-ai project list [--json]`
- `personal-ai project status <project_id> [--limit N] [--json]`
- `personal-ai chat [--model ALIAS] [--project PROJECT_ID] [--check-availability]` (interactive REPL with bounded history, memory & knowledge recall, `/models`, `/projects`, `/memory`, `/kb`, `/remember`, `/clear`, `/exit`)
- `personal-ai knowledge ingest <path...> [--db PATH] [--json]`
- `personal-ai knowledge search "<query>" [--top-k N] [--db PATH] [--json]`
- `personal-ai serve [--host 127.0.0.1] [--port 8080] [--project PROJECT_ID] [--model ALIAS]` (localhost-only dark-mode Web Dashboard + JSON REST API: `/`, `/api/health`, `/api/models`, `/api/projects`, `/api/memory`, `/api/knowledge`, `POST /api/chat`)
- `personal-ai watch <dir...> [--interval SEC] [--once] [--run-tests] [--json]` (allowlisted background code analyzer & experience collector)
