"""Unit tests for the structural SymbolIndex."""

from __future__ import annotations

from personal_ai.repository.ast_parser import PythonASTParser
from personal_ai.repository.symbol_index import SymbolIndex


def test_symbol_index_queries_by_name_file_module_and_type() -> None:
    """Verify SymbolIndex lookup methods and summary counts."""
    parser = PythonASTParser()
    parsed_a = parser.parse_source(
        "class Tensor:\n    def backward(self) -> None:\n        pass\n",
        relative_path="src/nn/tensor.py",
    )
    parsed_b = parser.parse_source(
        "def check_gradient() -> bool:\n    return True\n",
        relative_path="src/nn/gradcheck.py",
    )

    index = SymbolIndex([parsed_a, parsed_b])

    assert len(index.find_by_name("Tensor", exact=True)) == 1
    assert len(index.find_by_name("grad", exact=False)) == 1
    assert len(index.find_by_file("src/nn/tensor.py")) == 2
    assert len(index.find_by_module("nn.gradcheck")) == 1
    assert len(index.find_by_type("method")) == 1

    counts = index.summary_counts()
    assert counts["class"] == 1
    assert counts["method"] == 1
    assert counts["function"] == 1
    assert counts["total"] == 3
