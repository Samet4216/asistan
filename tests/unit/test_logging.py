"""Unit tests for structured logging and secret redaction."""

from __future__ import annotations

import io
import json
from pathlib import Path

from personal_ai.config import LoggingConfig
from personal_ai.logging import REDACTED_VALUE, configure_logging, get_logger


def test_json_logging_format_and_context() -> None:
    """Verify JSON formatter emits valid JSON containing metadata and context."""
    buffer = io.StringIO()
    configure_logging(LoggingConfig(level="INFO", format="json"), stream=buffer)

    logger = get_logger("tests.sample")
    logger.info("Pipeline started", extra={"context": {"milestone": "M0", "step": 1}})

    output_lines = buffer.getvalue().strip().splitlines()
    assert len(output_lines) == 1

    payload = json.loads(output_lines[0])
    assert payload["level"] == "INFO"
    assert payload["logger"] == "personal_ai.tests.sample"
    assert payload["message"] == "Pipeline started"
    assert payload["context"] == {"milestone": "M0", "step": 1}
    assert "timestamp" in payload


def test_console_logging_format() -> None:
    """Verify console formatter renders readable structured lines."""
    buffer = io.StringIO()
    configure_logging(LoggingConfig(level="DEBUG", format="console"), stream=buffer)

    logger = get_logger("tests.console")
    logger.debug("Checking config", extra={"context": {"source": "yaml"}})

    output = buffer.getvalue().strip()
    assert "| DEBUG" in output
    assert "personal_ai.tests.console" in output
    assert "Checking config" in output
    assert "source=yaml" in output


def test_secret_redaction_in_message_and_context() -> None:
    """Verify credentials and token patterns are redacted from log messages and context."""
    buffer = io.StringIO()
    configure_logging(LoggingConfig(level="INFO", format="json"), stream=buffer)

    openai_like = "sk-proj1234567890abcdef"
    github_like = "ghp_1234567890abcdef123456"
    bearer_token = "eyJhbGciOiJIUzI1NiJ9.payload"
    password_val = "s3cr3tPass!"

    logger = get_logger("tests.security")
    logger.warning(
        "Auth debug: %s %s Bearer %s password=%s",
        openai_like,
        github_like,
        bearer_token,
        password_val,
        extra={
            "context": {
                "api_key": "raw-api-key-value",
                "nested": {"access_token": "raw-token-value", "safe_field": "visible"},
            }
        },
    )

    raw_output = buffer.getvalue()
    leaked_values = (
        openai_like,
        github_like,
        bearer_token,
        password_val,
        "raw-api-key-value",
        "raw-token-value",
    )
    for secret in leaked_values:
        assert secret not in raw_output

    payload = json.loads(raw_output.strip())
    assert REDACTED_VALUE in payload["message"]
    assert payload["context"]["api_key"] == REDACTED_VALUE
    assert payload["context"]["nested"]["access_token"] == REDACTED_VALUE
    assert payload["context"]["nested"]["safe_field"] == "visible"


def test_secret_redaction_preserves_llm_token_count_metrics() -> None:
    """Verify non-secret LLM token count telemetry is not mistakenly redacted."""
    buffer = io.StringIO()
    configure_logging(LoggingConfig(level="INFO", format="json"), stream=buffer)

    logger = get_logger("tests.metrics")
    logger.info(
        "Run metrics recorded",
        extra={
            "context": {
                "input_tokens": 73,
                "output_tokens": 49,
                "max_tokens": 256,
                "auth_token": "should-be-hidden",
            }
        },
    )

    payload = json.loads(buffer.getvalue().strip())
    assert payload["context"]["input_tokens"] == 73
    assert payload["context"]["output_tokens"] == 49
    assert payload["context"]["max_tokens"] == 256
    assert payload["context"]["auth_token"] == REDACTED_VALUE


def test_file_logging_writes_to_disk(tmp_path: Path) -> None:
    """Verify optional file handler writes structured entries to the target directory."""
    buffer = io.StringIO()
    configure_logging(
        LoggingConfig(
            level="INFO",
            format="json",
            file_enabled=True,
            file_name="app.log",
        ),
        logs_dir=tmp_path / "logs",
        stream=buffer,
    )

    logger = get_logger("tests.file")
    logger.info("Persisted entry")

    log_file = tmp_path / "logs" / "app.log"
    assert log_file.is_file()
    lines = log_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["message"] == "Persisted entry"


def test_reconfigure_logging_is_idempotent() -> None:
    """Verify calling configure_logging repeatedly does not duplicate log handlers."""
    first_buffer = io.StringIO()
    second_buffer = io.StringIO()

    configure_logging(LoggingConfig(level="INFO", format="json"), stream=first_buffer)
    logger = configure_logging(LoggingConfig(level="INFO", format="json"), stream=second_buffer)

    assert len(logger.handlers) == 1

    get_logger("tests.idempotent").info("Single delivery")
    assert first_buffer.getvalue() == ""
    assert len(second_buffer.getvalue().strip().splitlines()) == 1


def test_exception_logging_redacts_secrets_in_traceback() -> None:
    """Verify tracebacks logged with exc_info also redact secrets."""
    buffer = io.StringIO()
    configure_logging(LoggingConfig(level="ERROR", format="json"), stream=buffer)

    leaked_secret = "sk-traceback9876543210abcd"
    logger = get_logger("tests.exc")
    try:
        raise RuntimeError(f"Upstream call failed with key {leaked_secret}")
    except RuntimeError:
        logger.exception("Execution failed")

    raw_output = buffer.getvalue()
    assert leaked_secret not in raw_output

    payload = json.loads(raw_output.strip())
    assert "exception" in payload
    assert REDACTED_VALUE in payload["exception"]
