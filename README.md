# Personal Engineering AI

Local autonomous software engineering assistant and from-scratch neural network research platform.

> **Current Status:** `Track A (M0 + A1–A12)` & `Track B (B0–B6 + Real-Data Trainer)` implemented and verified.  
> - **Track A (`src/personal_ai/`):** Layered config, secret-redacting structured logging, `TaskManager` state machine, `EventBus`, `Orchestrator`, model-independent `ModelProvider` (`OllamaProvider`, `OpenAICompatibleProvider`, experimental `CustomTransformerProvider`), YAML `ModelRouter`, Python AST `RepositoryAnalyzer`, `CodingAgent` (atomic `SEARCH/REPLACE` patcher + syntax verification + isolated Git branching), shell-free `SandboxExecutor` + `TestRunner`, hypothesis-driven `DebuggingAgent`, 4-category SQLite `SQLiteMemoryStore`, benchmark-gated `ExperienceCollector` & `ModelVersionRegistry`, `ProjectTracker`, and interactive `personal-ai chat` REPL.
> - **Track B (`neural_network/`):** From-scratch NumPy tensor/gradcheck foundation (B0), lossless Byte-Level BPE tokenizer (B1), Pre-LN `RMSNorm` + RoPE + `SwiGLU` causal `DecoderOnlyTransformer` (B2–B3), CUDA `bfloat16` AMP `Trainer` with atomic checkpoints & VRAM tracking (B4), perplexity/sampling/benchmark engine (B5), `CustomTransformerProvider` agent adapter (B6), and real-data directory/JSONL training script (`neural_network/scripts/train_from_corpus.py`).

## Requirements

- Python `3.11+`
- Git
- Optional for local inference: [Ollama](https://ollama.com/) with installed models configured in `config/models.yaml`

## Setup

Create and activate a local virtual environment, then install the project with development dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Optionally copy `.env.example` to `.env` for local overrides:

```powershell
Copy-Item .env.example .env
```

Never commit `.env`, API keys, or private credentials to version control.

## CLI Usage

```powershell
# Show available commands
personal-ai --help

# Show installed version
personal-ai version

# Validate app configuration (defaults to config/app.yaml)
personal-ai check-config

# Display application status and resolved settings
personal-ai info
personal-ai info --json

# List enabled models, task routing rules, and probe local availability
personal-ai models
personal-ai models --check
personal-ai models --json

# Submit a task through the Orchestrator and ModelRouter
personal-ai run "Explain gradient clipping in Adam."
personal-ai run "Write a typed Python binary search function." --task-type coding --max-tokens 256
personal-ai run "Compute d/dx(x^3 + 2x)." --model local_reasoning --json

# Analyze a local Python repository (AST symbols, dependency graph, impact area)
personal-ai analyze .
personal-ai analyze . --symbol Orchestrator --impact personal_ai.models.router
personal-ai analyze . --json

# Register a local repo or clone a GitHub repo into workspace/imported_repositories
personal-ai import-repo . --name personal-ai-local

# Plan or apply a syntax-verified code change on an isolated Git branch
personal-ai code . "Inspect TaskPlanner in planner.py" --dry-run
personal-ai code ./path/to/repo "Add gradient clipping to Adam" --branch agent/grad-clip

# Run pytest inside the confined subprocess sandbox
personal-ai test . --target tests/unit/test_config.py

# Run hypothesis-driven automated test debugging with rollback protection
personal-ai debug ./path/to/repo --target tests/test_mod.py --file src/mod.py --max-iterations 3

# Manage persistent 4-category SQLite memory (identity, project, episodic, skill)
personal-ai memory add project "Transformer Norm" "Pre-LN RMSNorm + RoPE + SwiGLU" --source decoder.py --status verified
personal-ai memory search "RMSNorm"

# Track engineering projects and technical activities
personal-ai project register . --name personal-ai
personal-ai project list
personal-ai project status personal-ai

# Start an interactive engineering assistant chat session
personal-ai chat --project personal-ai

# Index local Markdown/TXT/Python/PDF notes & papers and search with BM25
personal-ai knowledge ingest ./docs ./my_papers
personal-ai knowledge search "Kalman filtresi kovaryans" --top-k 5

# Launch the localhost-only Web UI Dashboard & REST API (http://127.0.0.1:8080)
personal-ai serve --port 8080

# Watch allowlisted project folders in the background to analyze edits & collect verified experiences
personal-ai watch . --interval 10 --run-tests

# Train the from-scratch Transformer on real local files or JSONL (in a PyTorch CUDA venv)
python -m neural_network.scripts.train_from_corpus --data-dir ./my_docs --jsonl ./my_dataset.jsonl --output-dir data/checkpoints/run_1 --device cuda

# Module invocation
python -m personal_ai models
```

## Configuration

### Application Configuration (`config/app.yaml`)

Loaded in strict precedence order (highest to lowest):

1. Environment variables prefixed with `PERSONAL_AI_` (`__` nested delimiter, e.g., `PERSONAL_AI_LOGGING__LEVEL=DEBUG`).
2. Local `.env` file (if present).
3. YAML file at `config/app.yaml` (or custom path via `--config` / `PERSONAL_AI_CONFIG_FILE`).
4. Built-in defaults in `src/personal_ai/config.py`.

### Model Routing Configuration (`config/models.yaml`)

Model providers, context limits, timeouts, task-type routing, and fallback order are kept strictly separate from application logic in `config/models.yaml` (overridable via `--models-config` or `PERSONAL_AI_MODELS_CONFIG_FILE`).

- Local Ollama profiles default to `context_length: 2048` to stay safely within a 6 GB VRAM budget.
- External OpenAI-compatible profiles are disabled by default and read API keys exclusively from the configured environment variable (`api_key_env`).

## Development Checks

```powershell
ruff check src neural_network tests
ruff format --check src neural_network tests
mypy
pytest
```

## Documentation

- [docs/architecture.md](docs/architecture.md) — Implemented Track A & Track B architecture
- [docs/database.md](docs/database.md) — SQLite schemas (`memories`, `experiences`, `projects`, `activities`)
- [docs/security.md](docs/security.md) — Enforced sandbox, file-access, and secret-hygiene controls
- [docs/development_log.md](docs/development_log.md) — Chronological engineering decisions and verified results

## Project Layout

```text
.
├── AGENTS.md
├── TECHNICAL_SPECIFICATION.md
├── README.md
├── pyproject.toml
├── config/
│   ├── app.yaml
│   └── models.yaml
├── docs/
│   ├── architecture.md
│   ├── database.md
│   ├── development_log.md
│   └── security.md
├── neural_network/
│   ├── math_ops.py
│   ├── tokenizer/
│   ├── architecture/
│   ├── data/
│   ├── training/
│   ├── inference/
│   ├── evaluation/
│   └── scripts/
│       └── train_from_corpus.py
├── src/personal_ai/
│   ├── config.py
│   ├── logging.py
│   ├── core/          # Orchestrator, TaskManager, EventBus, Exceptions
│   ├── models/        # ModelProvider, Ollama, OpenAI-compatible, CustomTransformer, Router
│   ├── repository/    # AST parser, SymbolIndex, DependencyGraph, GitManager, Importer, Analyzer
│   ├── agents/        # CodingAgent, DebuggingAgent, Planner, ContextBuilder, Patch, FileTools
│   ├── execution/     # SandboxExecutor, SandboxPolicy
│   ├── testing/       # TestRunner, pytest output parser
│   ├── memory/        # 4-category SQLiteMemoryStore
│   ├── learning/      # ExperienceCollector, benchmark-gated ModelVersionRegistry
│   ├── tracking/      # ProjectTracker (engineering-only, zero surveillance)
│   └── interface/     # Typer CLI & interactive ChatSession
└── tests/
    ├── integration/
    └── unit/
```
