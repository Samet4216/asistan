# Personal Engineering AI

Local autonomous software engineering assistant and from-scratch neural network research platform.

> **Current Milestone:** `A3 — Coding Agent` (building on `M0`, `A1`, and `A2`)  
> Implemented: project infrastructure, layered configuration, structured logging with secret redaction, TaskManager state machine, EventBus, Core Orchestrator, abstract `ModelProvider` interface, local Ollama and external OpenAI-compatible HTTP providers, YAML-driven `ModelRouter`, Python AST Repository Analyzer, model-independent Coding Agent (ContextBuilder, TaskPlanner, WorkspaceFileTool, atomic SEARCH/REPLACE patcher with syntax verification and auto-rollback, isolated Git branching), and CLI commands (`version`, `check-config`, `info`, `models`, `run`, `analyze`, `import-repo`, `code`).  
> Not yet implemented: Sandbox & Test Engine (A4), Debugging Agent (A5), SQLite persistence & Memory System (A6), Learning Pipeline (A8), and From-Scratch Neural Network (Track B).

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
ruff check src tests
ruff format --check src tests
mypy
pytest
```

## Current Project Structure (M0 + A1 + A2)

```text
.
├── AGENTS.md
├── M0_INITIAL_TASK.md
├── TECHNICAL_SPECIFICATION.md
├── README.md
├── pyproject.toml
├── .env.example
├── .gitignore
├── config/
│   ├── app.yaml
│   └── models.yaml
├── docs/
│   ├── architecture.md
│   └── development_log.md
├── src/
│   └── personal_ai/
│       ├── __init__.py
│       ├── __main__.py
│       ├── config.py
│       ├── logging.py
│       ├── core/
│       │   ├── __init__.py
│       │   ├── event_bus.py
│       │   ├── exceptions.py
│       │   ├── orchestrator.py
│       │   └── task_manager.py
│       ├── interface/
│       │   ├── __init__.py
│       │   └── cli.py
│       ├── models/
│       │   ├── __init__.py
│       │   ├── external_provider.py
│       │   ├── local_provider.py
│       │   ├── provider.py
│       │   └── router.py
│       └── repository/
│           ├── __init__.py
│           ├── analyzer.py
│           ├── ast_parser.py
│           ├── dependency_graph.py
│           ├── git_manager.py
│           ├── importer.py
│           └── symbol_index.py
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── integration/
    │   ├── __init__.py
    │   ├── test_a1_end_to_end.py
    │   └── test_a2_repository_analysis.py
    └── unit/
        ├── __init__.py
        ├── test_ast_parser.py
        ├── test_cli.py
        ├── test_config.py
        ├── test_dependency_graph.py
        ├── test_event_bus.py
        ├── test_git_manager.py
        ├── test_logging.py
        ├── test_model_providers.py
        ├── test_model_router.py
        ├── test_orchestrator.py
        ├── test_repository_analyzer.py
        ├── test_symbol_index.py
        └── test_task_manager.py
```
