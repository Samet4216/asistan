"""Shared pytest fixtures for test isolation."""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator

import pytest

# Keep conftest dependency-free so external CUDA venvs (e.g. poyraz.env) can run
# neural_network tests without requiring Track A's pydantic dependency.
APP_LOGGER_NAME = "personal_ai"


@pytest.fixture(autouse=True)
def clean_personal_ai_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove host PERSONAL_AI_* environment variables for deterministic tests."""
    for key in list(os.environ):
        if key.startswith("PERSONAL_AI_"):
            monkeypatch.delenv(key, raising=False)


@pytest.fixture(autouse=True)
def reset_app_logger() -> Iterator[None]:
    """Close and remove handlers on the application logger after every test."""
    yield
    logger = logging.getLogger(APP_LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
