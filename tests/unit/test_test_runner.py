"""Unit tests for Milestone A4 TestRunner and pytest output parser."""

from __future__ import annotations

from pathlib import Path

from personal_ai.testing import TestRunner, parse_pytest_output


def test_parse_pytest_output_extracts_counts_and_failures() -> None:
    sample_stdout = (
        "=========================== short test summary info ===========================\n"
        "FAILED tests/test_math.py::test_div - ZeroDivisionError: division by zero\n"
        "FAILED tests/test_math.py::test_add - AssertionError: assert 3 == 4\n"
        "=================== 2 failed, 5 passed, 1 skipped in 0.42s ====================\n"
    )
    passed, failed, errors, skipped, failures = parse_pytest_output(sample_stdout)

    assert passed == 5
    assert failed == 2
    assert errors == 0
    assert skipped == 1
    assert len(failures) == 2
    assert failures[0].test_id == "tests/test_math.py::test_div"
    assert "ZeroDivisionError" in failures[0].summary


def test_test_runner_executes_real_passing_and_failing_pytest_in_sandbox(tmp_path: Path) -> None:
    test_file = tmp_path / "test_sample.py"
    test_file.write_text(
        "def test_ok() -> None:\n"
        "    assert 2 + 2 == 4\n\n"
        "def test_broken() -> None:\n"
        "    assert 1 == 2\n",
        encoding="utf-8",
    )

    runner = TestRunner(workspace_root=tmp_path, timeout_seconds=30.0)
    fail_report = runner.run_pytest(["test_sample.py"])

    assert fail_report.succeeded is False
    assert fail_report.passed == 1
    assert fail_report.failed == 1
    assert len(fail_report.failures) == 1
    assert "test_broken" in fail_report.failures[0].test_id

    # Fix the test and re-run to verify passing report
    test_file.write_text(
        "def test_ok() -> None:\n    assert 2 + 2 == 4\n",
        encoding="utf-8",
    )
    pass_report = runner.run_pytest(["test_sample.py"])
    assert pass_report.succeeded is True
    assert pass_report.passed == 1
    assert pass_report.failed == 0


def test_test_runner_syntax_check_detects_syntax_error(tmp_path: Path) -> None:
    good = tmp_path / "good.py"
    bad = tmp_path / "bad.py"
    good.write_text("x = 1\n", encoding="utf-8")
    bad.write_text("def broken(:\n    pass\n", encoding="utf-8")

    runner = TestRunner(workspace_root=tmp_path, timeout_seconds=15.0)
    assert runner.run_syntax_check(["good.py"]).succeeded is True
    assert runner.run_syntax_check(["bad.py"]).succeeded is False
