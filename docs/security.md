# Security Architecture & Enforced Controls (`docs/security.md`)

This document describes the **currently implemented and test-verified** security controls of Personal Engineering AI (`AGENTS.md` Section 9).

## 1. Execution & Subprocess Sandbox (`src/personal_ai/execution/sandbox.py`)

Tool permissions are enforced in Python outside the language model:
- **Shell-free execution:** All subprocesses run with `shell=False` to prevent shell metacharacter injection.
- **Executable allowlist:** Only explicitly allowed executables (`python`, `pytest`, `ruff`, `mypy`, `git` by default) may run (`CommandPolicyViolationError`).
- **Git hardening:** Dangerous Git subcommands (`push`, `remote`, `config`, `clean`, `reset`) and `-c` configuration overrides are blocked even when preceded by global flags such as `-C <dir>`.
- **Workspace confinement:** Working directories (`cwd`) are canonicalized and verified to stay strictly within `workspace_root`.
- **Environment scrubbing & network blocking:** Sensitive environment variables (`*KEY*`, `*SECRET*`, `*TOKEN*`, `*PASSWORD*`, `*CREDENTIAL*`, `*AUTH*`, `PERSONAL_AI_*`) are stripped from subprocesses. When `allow_network=False` (default), proxy variables are bound to `http://127.0.0.1:0` to block standard outbound HTTP clients.
- **Timeouts & output bounds:** Subprocesses are terminated on timeout and oversized stdout/stderr payloads are truncated.

## 2. Untrusted Repository & File Access Guards

- **`WorkspaceFileTool` (`src/personal_ai/agents/file_tools.py`):** Blocks path traversal (`..`), absolute paths outside the repository root, `.git`/`.venv` directories, symlinks escaping the root, oversized writes, and secret files (`.env`, `.env.*` except templates, `*.pem`, `*.key`, `credentials.json`, `secrets.*`).
- **`GitManager` (`src/personal_ai/repository/git_manager.py`):** Validates branch names, blocks option injection (arguments starting with `-`), and disables Git hooks (`-c core.hooksPath=<devnull>`) during repository cloning.
- **`RepositoryAnalyzer` & `load_text_corpus`:** Skip secret files and hidden VCS/environment directories during analysis and dataset loading.

## 3. Secret Redaction & Memory/Learning Hygiene

- **Structured Logging (`src/personal_ai/logging.py`):** `SecretRedactionFilter` masks API keys, bearer tokens, passwords, and sensitive context keys across messages, structured fields, and tracebacks while preserving numeric LLM telemetry (`input_tokens`, `output_tokens`).
- **Memory, Learning & Tracking Stores (`memory/store.py`, `learning/collector.py`, `tracking/tracker.py`):** Reject any payload containing API keys, GitHub tokens, bearer tokens, passwords, or private keys (`MemorySecurityError`) before writing to SQLite.
- **Zero Surveillance:** The project tracker records only explicit engineering actions (`analysis`, `code_edit`, `test_run`, `debug_session`, `training_run`, `memory_update`). No keylogging, screen capture, password collection, or browser session extraction exists anywhere in the codebase.
