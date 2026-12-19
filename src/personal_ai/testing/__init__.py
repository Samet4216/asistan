"""Automated test execution and parsing package (Milestone A4)."""

from personal_ai.testing.test_runner import (
    TestFailure,
    TestRunner,
    TestRunReport,
    parse_pytest_output,
)

__all__ = [
    "TestFailure",
    "TestRunReport",
    "TestRunner",
    "parse_pytest_output",
]
