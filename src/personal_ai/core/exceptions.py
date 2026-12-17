"""Base exception hierarchy for Personal Engineering AI."""

from __future__ import annotations


class PersonalAIError(Exception):
    """Base exception for all Personal Engineering AI domain errors."""


class ConfigurationError(PersonalAIError):
    """Raised when application configuration cannot be loaded or validated."""
