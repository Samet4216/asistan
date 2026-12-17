"""Unit tests for the Python AST source parser."""

from __future__ import annotations

from pathlib import Path

from personal_ai.repository.ast_parser import PythonASTParser, derive_python_module_name


def test_derive_python_module_name_handles_src_and_packages() -> None:
    """Verify dotted module derivation for src layouts, flat files, and __init__.py."""
    assert derive_python_module_name("src/personal_ai/core/orchestrator.py") == (
        "personal_ai.core.orchestrator",
        False,
    )
    assert derive_python_module_name("src/personal_ai/core/__init__.py") == (
        "personal_ai.core",
        True,
    )
    assert derive_python_module_name("tests/unit/test_cli.py") == ("tests.unit.test_cli", False)


def test_python_ast_parser_extracts_classes_methods_functions_imports_and_calls() -> None:
    """Verify full structural extraction from typed Python source."""
    source = (
        '"""Sample optimizer module."""\n\n'
        "from __future__ import annotations\n"
        "import math\n"
        "from .base import Optimizer\n\n"
        "class Adam(Optimizer):\n"
        '    """Adaptive moment estimator."""\n\n'
        "    @property\n"
        "    def lr(self) -> float:\n"
        "        return 0.001\n\n"
        "    async def step_async(self, grad: float) -> float:\n"
        "        return math.sqrt(abs(grad))\n\n"
        "def clip_norm(value: float, max_norm: float = 1.0) -> float:\n"
        '    """Clip scalar gradient norm."""\n'
        "    return min(value, max_norm)\n\n"
        'if __name__ == "__main__":\n'
        "    clip_norm(2.0)\n"
    )
    parser = PythonASTParser()
    parsed = parser.parse_source(source, relative_path="src/nn/adam.py")

    assert parsed.parse_error is None
    assert parsed.module_name == "nn.adam"
    assert parsed.has_main_guard is True
    assert len(parsed.imports) == 3

    by_name = {sym.qualified_name: sym for sym in parsed.symbols}
    assert "nn.adam.Adam" in by_name
    assert by_name["nn.adam.Adam"].symbol_type == "class"
    assert by_name["nn.adam.Adam"].signature == "class Adam(Optimizer)"
    assert by_name["nn.adam.Adam"].docstring_summary == "Adaptive moment estimator."

    assert "nn.adam.Adam.lr" in by_name
    assert by_name["nn.adam.Adam.lr"].symbol_type == "method"
    assert by_name["nn.adam.Adam.lr"].decorators == ("property",)
    assert by_name["nn.adam.Adam.lr"].parent_symbol == "src/nn/adam.py::Adam"

    assert "nn.adam.Adam.step_async" in by_name
    assert by_name["nn.adam.Adam.step_async"].symbol_type == "async_method"
    assert "math.sqrt" in by_name["nn.adam.Adam.step_async"].calls
    assert "abs" in by_name["nn.adam.Adam.step_async"].calls

    assert "nn.adam.clip_norm" in by_name
    assert by_name["nn.adam.clip_norm"].symbol_type == "function"
    assert "max_norm: float=1.0" in by_name["nn.adam.clip_norm"].signature
    assert "min" in by_name["nn.adam.clip_norm"].calls


def test_python_ast_parser_handles_syntax_errors_gracefully(tmp_path: Path) -> None:
    """Verify broken Python files record parse_error instead of crashing analysis."""
    broken = tmp_path / "broken.py"
    broken.write_text("def incomplete(\n    return 1\n", encoding="utf-8")

    parser = PythonASTParser()
    parsed = parser.parse_file(broken, relative_path="broken.py")

    assert parsed.parse_error is not None
    assert "SyntaxError" in parsed.parse_error
    assert parsed.symbols == ()
