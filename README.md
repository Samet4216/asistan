# Personal Engineering AI

Local autonomous software engineering assistant and from-scratch neural network research platform.

> **Current Milestone:** `M0 — Project Infrastructure`  
> Only the foundational project structure, configuration management, structured logging, minimal CLI entry point, static quality tooling, and initial unit tests are implemented at this stage. Coding Agent, database, memory, and Transformer modules will be added incrementally in subsequent milestones.

## Requirements

- Python `3.11+`
- Git

## Setup

Create and activate a local virtual environment, then install the project with development dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

Optionally copy `.env.example` to `.env` to apply local environment overrides:

```powershell
Copy-Item .env.example .env
```

Never commit `.env` or private credentials to version control.

## CLI Usage

The minimal terminal entry point can be invoked either as an installed script or as a Python module:

```powershell
# Show available commands
personal-ai --help

# Show installed version
personal-ai version

# Validate configuration (defaults to config/app.yaml)
personal-ai check-config

# Display application status and resolved settings
personal-ai info
personal-ai info --json

# Module invocation
python -m personal_ai info
```

## Configuration

Configuration is loaded in the following precedence order (highest to lowest):

1. Environment variables prefixed with `PERSONAL_AI_` (using `__` as nested delimiter, e.g. `PERSONAL_AI_LOGGING__LEVEL=DEBUG`).
2. Local `.env` file (if present).
3. YAML file at `config/app.yaml` (or custom path via `--config` / `PERSONAL_AI_CONFIG_FILE`).
4. Built-in defaults defined in `src/personal_ai/config.py`.

## Development Checks

Run linting, formatting checks, static type checking, and unit tests:

```powershell
ruff check src tests
ruff format --check src tests
mypy
pytest
```

## Current Project Structure (M0)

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
│   └── app.yaml
├── docs/
│   └── development_log.md
├── src/
│   └── personal_ai/
│       ├── __init__.py
│       ├── __main__.py
│       ├── config.py
│       ├── logging.py
│       ├── core/
│       │   ├── __init__.py
│       │   └── exceptions.py
│       └── interface/
│           ├── __init__.py
│           └── cli.py
└── tests/
    ├── __init__.py
    ├── conftest.py
    └── unit/
        ├── __init__.py
        ├── test_cli.py
        ├── test_config.py
        └── test_logging.py
```
