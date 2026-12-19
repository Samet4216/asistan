# Database Schema (`docs/database.md`)

This document describes the currently implemented SQLite database schema for **Personal Engineering AI** (Milestone **A6**).

## Storage Engine

- **Engine:** Python standard library `sqlite3` (zero external ORM dependency)
- **Default Path:** `data/memory.sqlite3` (configured via `paths.data_dir`)
- **Pragmas:** `PRAGMA journal_mode=WAL;`, `PRAGMA foreign_keys=ON;`

## Table: `memories`

Stores all four long-term memory categories defined in `AGENTS.md` Section 7 (`identity`, `project`, `episodic`, `skill`).

| Column | Type | Nullable | Description |
| :--- | :--- | :--- | :--- |
| `memory_id` | `TEXT PRIMARY KEY` | No | Unique identifier (`mem_<12 hex chars>`) |
| `category` | `TEXT` | No | One of `identity`, `project`, `episodic`, `skill` |
| `title` | `TEXT` | No | Concise summary title |
| `content` | `TEXT` | No | Structured or plain-text memory payload (secret-scanned before write) |
| `source` | `TEXT` | No | Provenance / evidence source |
| `confidence` | `REAL` | No | Confidence score in `[0.0, 1.0]` |
| `verification_status` | `TEXT` | No | One of `verified`, `observed`, `inferred`, `untested` |
| `project_id` | `TEXT` | Yes | Optional project link |
| `topic_key` | `TEXT` | Yes | Normalized topic key used for contradiction detection |
| `tags_json` | `TEXT` | No | JSON array of normalized lowercase tags |
| `is_outdated` | `INTEGER` | No | `0` (active) or `1` (flagged outdated; historical record preserved) |
| `contradicts_id` | `TEXT` | Yes | Links to an earlier active record on the same `(category, project_id, topic_key)` with differing content |
| `created_at` | `TEXT` | No | ISO-8601 UTC creation timestamp |
| `updated_at` | `TEXT` | No | ISO-8601 UTC last-update timestamp |

### Indexes

- `idx_memories_category_project (category, project_id, is_outdated)`
- `idx_memories_topic (category, project_id, topic_key)`

## Enforced Data Policies

1. **Secret Rejection:** Writes are scanned against API key, token, password, and private-key patterns before any SQL insert/update (`MemorySecurityError`).
2. **Exact Deduplication:** Active records with matching `(category, project_id, title, content)` return the existing record instead of creating duplicates.
3. **Contradiction Preservation:** Conflicting records sharing `(category, project_id, topic_key)` are both preserved, with the newer record pointing to the older via `contradicts_id`.
4. **Verification Discipline:** Promoting `verification_status` requires an explicit non-empty `evidence_source`.

---

## Table: `experiences` (Milestone A7 — `data/experiences.sqlite3`)

Stores agent task experiences for diagnostics and curated periodic training (`AGENTS.md` Section 8).

| Column | Type | Nullable | Description |
| :--- | :--- | :--- | :--- |
| `experience_id` | `TEXT PRIMARY KEY` | No | Unique identifier (`exp_<12 hex chars>`) |
| `task_type` | `TEXT` | No | Classified `TaskType` (`coding`, `debugging`, etc.) |
| `prompt` | `TEXT` | No | User/task prompt (secret-scanned) |
| `response` | `TEXT` | No | Model output (secret-scanned) |
| `outcome` | `TEXT` | No | `succeeded`, `failed`, or `rolled_back` |
| `verified_by_tests` | `INTEGER` | No | `1` if verified by tests, `0` otherwise |
| `quality_status` | `TEXT` | No | `accepted`, `diagnostic_only`, or `rejected` |
| `model_provider` | `TEXT` | No | Provider identifier |
| `model_name` | `TEXT` | No | Model identifier |
| `project_id` | `TEXT` | Yes | Optional project link |
| `diagnostic_note` | `TEXT` | Yes | Failure/rollback diagnostics |
| `created_at` | `TEXT` | No | ISO-8601 UTC timestamp |

### Index

- `idx_experiences_quality (quality_status, task_type, created_at)`

---

## Tables: `projects` & `activities` (Milestone A8 — `data/tracking.sqlite3`)

Stores registered engineering projects and explicit chronological technical activity events.

- **`projects`:** `project_id` (PK), `name`, `root_path` (UNIQUE), `status` (`active`/`paused`/`archived`), `active_branch`, `module_count`, `symbol_count`, `last_test_status`, `notes`, `created_at`, `updated_at`.
- **`activities`:** `activity_id` (PK), `project_id` (FK -> `projects.project_id` ON DELETE CASCADE), `activity_type`, `summary`, `metadata_json`, `created_at`.
- **Index:** `idx_activities_project_time (project_id, created_at DESC)`.

---

## Tables: `documents`, `chunks` & `chunks_fts` (Milestone A10 — `data/knowledge.sqlite3`)

Stores locally indexed Markdown, TXT, Python, and PDF documents for BM25 full-text retrieval.

- **`documents`:** `source_path` (PK), `title`, `sha256` (incremental skip of unchanged files), `chunk_count`, `indexed_at`.
- **`chunks`:** `chunk_id` (PK), `source_path` (FK -> `documents.source_path` ON DELETE CASCADE), `title`, `chunk_index`, `content`.
- **`chunks_fts`:** SQLite FTS5 virtual table (`chunk_id UNINDEXED`, `title`, `content`, `tokenize='unicode61'`) supporting BM25 ranking over Turkish and English technical text.
