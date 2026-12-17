"""Structured logging configuration with secret redaction."""

from __future__ import annotations

import json
import logging
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

if TYPE_CHECKING:
    from personal_ai.config import LoggingConfig

APP_LOGGER_NAME = "personal_ai"
REDACTED_VALUE = "[REDACTED]"

_SENSITIVE_KEY_FRAGMENTS = (
    "api_key",
    "apikey",
    "password",
    "passwd",
    "secret",
    "authorization",
    "credential",
)

_NON_SECRET_METRIC_KEYS = frozenset(
    {
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "prompt_tokens",
        "completion_tokens",
        "max_tokens",
        "token_count",
        "tokens_per_sec",
    }
)

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"), REDACTED_VALUE),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}\b"), REDACTED_VALUE),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+/=]{8,}"), f"Bearer {REDACTED_VALUE}"),
    (
        re.compile(
            r"(?i)\b(api[_-]?key|password|passwd|secret|token|authorization)"
            r"(\s*[:=]\s*)([^\s,;'\")}\]]+)"
        ),
        rf"\1\2{REDACTED_VALUE}",
    ),
)

_STANDARD_RECORD_ATTRS = frozenset(
    {
        "args",
        "asctime",
        "created",
        "exc_info",
        "exc_text",
        "filename",
        "funcName",
        "levelname",
        "levelno",
        "lineno",
        "module",
        "msecs",
        "message",
        "msg",
        "name",
        "pathname",
        "process",
        "processName",
        "relativeCreated",
        "stack_info",
        "taskName",
        "thread",
        "threadName",
    }
)


def redact_text(value: str) -> str:
    """Mask secret-like substrings inside a text value."""
    redacted = value
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def _is_sensitive_key(key: str) -> bool:
    normalized = key.lower().replace("-", "_")
    if normalized in _NON_SECRET_METRIC_KEYS:
        return False
    if normalized == "token" or normalized.endswith("_token"):
        return True
    return any(fragment in normalized for fragment in _SENSITIVE_KEY_FRAGMENTS)


def redact_value(value: Any, *, key_hint: str | None = None) -> Any:
    """Recursively redact secrets from structured log values."""
    if key_hint is not None and _is_sensitive_key(key_hint):
        return REDACTED_VALUE
    if isinstance(value, str):
        return redact_text(value)
    if isinstance(value, dict):
        return {str(k): redact_value(v, key_hint=str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(redact_value(item) for item in value)
    return value


def _extract_context(record: logging.LogRecord) -> dict[str, Any]:
    """Extract structured extra fields attached to a log record."""
    context: dict[str, Any] = {}
    for key, value in record.__dict__.items():
        if key in _STANDARD_RECORD_ATTRS or key.startswith("_"):
            continue
        if key == "context" and isinstance(value, dict):
            for nested_key, nested_value in value.items():
                context[str(nested_key)] = redact_value(nested_value, key_hint=str(nested_key))
        else:
            context[key] = redact_value(value, key_hint=key)
    return context


class SecretRedactionFilter(logging.Filter):
    """Filter that scrubs secret values from log messages before formatting."""

    def filter(self, record: logging.LogRecord) -> bool:
        rendered_message = record.getMessage()
        record.msg = redact_text(rendered_message)
        record.args = None
        return True


class JsonLogFormatter(logging.Formatter):
    """Single-line JSON log formatter for structured logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_text(record.getMessage()),
        }

        context = _extract_context(record)
        if context:
            payload["context"] = context

        if record.exc_info:
            payload["exception"] = redact_text(self.formatException(record.exc_info))

        return json.dumps(payload, ensure_ascii=False, default=str)


class ConsoleLogFormatter(logging.Formatter):
    """Human-readable structured formatter for terminal output."""

    def format(self, record: logging.LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        message = redact_text(record.getMessage())
        line = f"{timestamp} | {record.levelname:<8} | {record.name} | {message}"

        context = _extract_context(record)
        if context:
            pairs = " ".join(f"{k}={v}" for k, v in context.items())
            line = f"{line} | {pairs}"

        if record.exc_info:
            exception_text = redact_text(self.formatException(record.exc_info))
            line = f"{line}\n{exception_text}"

        return line


def _build_formatter(log_format: str) -> logging.Formatter:
    if log_format == "console":
        return ConsoleLogFormatter()
    return JsonLogFormatter()


def configure_logging(
    config: LoggingConfig,
    *,
    logs_dir: Path | None = None,
    stream: TextIO | None = None,
) -> logging.Logger:
    """Configure structured logging for the ``personal_ai`` logger namespace."""
    logger = logging.getLogger(APP_LOGGER_NAME)
    level_value = getattr(logging, config.level, logging.INFO)
    logger.setLevel(level_value)
    logger.propagate = False

    # Close and remove existing handlers to make repeated configuration idempotent.
    for existing_handler in list(logger.handlers):
        logger.removeHandler(existing_handler)
        existing_handler.close()

    formatter = _build_formatter(config.format)
    redaction_filter = SecretRedactionFilter()

    stream_handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    stream_handler.setLevel(level_value)
    stream_handler.setFormatter(formatter)
    stream_handler.addFilter(redaction_filter)
    logger.addHandler(stream_handler)

    if config.file_enabled:
        target_dir = (logs_dir or Path("logs")).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        log_file_path = target_dir / config.file_name

        file_handler = logging.FileHandler(log_file_path, encoding="utf-8")
        file_handler.setLevel(level_value)
        file_handler.setFormatter(formatter)
        file_handler.addFilter(redaction_filter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a logger scoped under the ``personal_ai`` namespace."""
    if name == APP_LOGGER_NAME or name.startswith(f"{APP_LOGGER_NAME}."):
        return logging.getLogger(name)
    return logging.getLogger(f"{APP_LOGGER_NAME}.{name}")
