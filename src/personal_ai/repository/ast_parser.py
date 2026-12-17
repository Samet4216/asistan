"""Pluggable source code parser interface and Python AST implementation."""

from __future__ import annotations

import ast
import hashlib
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

SymbolType = Literal["class", "function", "async_function", "method", "async_method"]


class ImportRecord(BaseModel):
    """Structured import statement extracted from a source file."""

    model_config = ConfigDict(frozen=True)

    module: str | None = None
    names: tuple[str, ...] = ()
    is_relative: bool = False
    level: int = Field(default=0, ge=0)
    line: int = Field(ge=1)


class CodeSymbol(BaseModel):
    """Structured symbol definition extracted from source code."""

    model_config = ConfigDict(frozen=True)

    symbol_id: str
    file_path: str
    module_name: str
    name: str
    qualified_name: str
    symbol_type: SymbolType
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    signature: str
    docstring_summary: str | None = None
    decorators: tuple[str, ...] = ()
    parent_symbol: str | None = None
    calls: tuple[str, ...] = ()


class ParsedFile(BaseModel):
    """Complete structural parse output for a single source file."""

    model_config = ConfigDict(frozen=True)

    file_path: str
    module_name: str
    language: str
    file_hash: str
    line_count: int = Field(ge=0)
    is_package: bool = False
    has_main_guard: bool = False
    symbols: tuple[CodeSymbol, ...] = ()
    imports: tuple[ImportRecord, ...] = ()
    parse_error: str | None = None


class SourceParser(ABC):
    """Language-extensible parser interface (Python AST now; Tree-sitter later)."""

    @property
    @abstractmethod
    def language(self) -> str:
        """Canonical language name handled by this parser."""
        raise NotImplementedError

    @property
    @abstractmethod
    def supported_extensions(self) -> frozenset[str]:
        """Lowercase file extensions (including dot) supported by this parser."""
        raise NotImplementedError

    @abstractmethod
    def parse_file(self, file_path: Path, relative_path: str) -> ParsedFile:
        """Parse a file on disk into structured symbols and imports."""
        raise NotImplementedError


def derive_python_module_name(relative_path: str) -> tuple[str, bool]:
    """Convert a POSIX relative path into ``(dotted_module_name, is_package)``."""
    normalized = relative_path.replace("\\", "/").lstrip("./")
    parts = [part for part in normalized.split("/") if part]
    if parts and parts[0] == "src" and len(parts) > 1:
        parts = parts[1:]

    if not parts:
        return "", False

    is_package = parts[-1] == "__init__.py"
    if is_package:
        module_parts = parts[:-1]
    else:
        stem = parts[-1][:-3] if parts[-1].endswith(".py") else parts[-1]
        module_parts = [*parts[:-1], stem]

    return ".".join(module_parts), is_package


def _extract_dotted_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _extract_dotted_name(node.value)
        return f"{prefix}.{node.attr}" if prefix else node.attr
    return None


def _extract_calls(node: ast.AST) -> tuple[str, ...]:
    """Collect deduplicated, sorted call target names inside a function or class."""
    found: set[str] = set()
    for child in ast.walk(node):
        if isinstance(child, ast.Call):
            target = _extract_dotted_name(child.func)
            if target:
                found.add(target)
    return tuple(sorted(found))


def _first_docstring_line(
    node: ast.AsyncFunctionDef | ast.FunctionDef | ast.ClassDef,
) -> str | None:
    doc = ast.get_docstring(node, clean=True)
    if not doc:
        return None
    first_line = doc.splitlines()[0].strip()
    return first_line or None


def _format_decorators(decorators: list[ast.expr]) -> tuple[str, ...]:
    rendered: list[str] = []
    for dec in decorators:
        try:
            rendered.append(ast.unparse(dec))
        except Exception:
            rendered.append("<decorator>")
    return tuple(rendered)


def _format_function_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args_str = ast.unparse(node.args)
    returns_str = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    return f"{prefix} {node.name}({args_str}){returns_str}"


def _format_class_signature(node: ast.ClassDef) -> str:
    if not node.bases:
        return f"class {node.name}"
    bases = ", ".join(ast.unparse(base) for base in node.bases)
    return f"class {node.name}({bases})"


def _is_main_guard(node: ast.If) -> bool:
    """Detect ``if __name__ == '__main__':`` module guards."""
    test = node.test
    if not isinstance(test, ast.Compare) or len(test.ops) != 1 or len(test.comparators) != 1:
        return False
    if not isinstance(test.ops[0], ast.Eq):
        return False
    left = test.left
    right = test.comparators[0]
    return (
        isinstance(left, ast.Name)
        and left.id == "__name__"
        and isinstance(right, ast.Constant)
        and right.value == "__main__"
    ) or (
        isinstance(right, ast.Name)
        and right.id == "__name__"
        and isinstance(left, ast.Constant)
        and left.value == "__main__"
    )


class PythonASTParser(SourceParser):
    """Parses Python source files using the standard library ``ast`` module."""

    @property
    def language(self) -> str:
        return "python"

    @property
    def supported_extensions(self) -> frozenset[str]:
        return frozenset({".py"})

    def parse_source(self, source: str, relative_path: str) -> ParsedFile:
        """Parse in-memory Python source text into a ``ParsedFile``."""
        posix_path = relative_path.replace("\\", "/")
        module_name, is_package = derive_python_module_name(posix_path)
        file_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
        line_count = len(source.splitlines())

        try:
            tree = ast.parse(source, filename=posix_path)
        except SyntaxError as exc:
            error_msg = f"SyntaxError at line {exc.lineno}: {exc.msg}"
            return ParsedFile(
                file_path=posix_path,
                module_name=module_name,
                language=self.language,
                file_hash=file_hash,
                line_count=line_count,
                is_package=is_package,
                parse_error=error_msg,
            )

        imports: list[ImportRecord] = []
        symbols: list[CodeSymbol] = []
        has_main_guard = False

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imports.append(
                        ImportRecord(
                            module=alias.name,
                            names=(),
                            is_relative=False,
                            level=0,
                            line=node.lineno,
                        )
                    )
            elif isinstance(node, ast.ImportFrom):
                imports.append(
                    ImportRecord(
                        module=node.module,
                        names=tuple(alias.name for alias in node.names),
                        is_relative=node.level > 0,
                        level=node.level,
                        line=node.lineno,
                    )
                )

        for top_node in tree.body:
            if isinstance(top_node, ast.If) and _is_main_guard(top_node):
                has_main_guard = True
            elif isinstance(top_node, ast.ClassDef):
                self._collect_class(
                    top_node,
                    posix_path=posix_path,
                    module_name=module_name,
                    symbols=symbols,
                )
            elif isinstance(top_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._collect_function(
                    top_node,
                    posix_path=posix_path,
                    module_name=module_name,
                    parent_class=None,
                    symbols=symbols,
                )

        imports.sort(key=lambda item: (item.line, item.module or ""))
        return ParsedFile(
            file_path=posix_path,
            module_name=module_name,
            language=self.language,
            file_hash=file_hash,
            line_count=line_count,
            is_package=is_package,
            has_main_guard=has_main_guard,
            symbols=tuple(symbols),
            imports=tuple(imports),
        )

    def parse_file(self, file_path: Path, relative_path: str) -> ParsedFile:
        """Read and parse a Python file from disk."""
        posix_path = relative_path.replace("\\", "/")
        module_name, is_package = derive_python_module_name(posix_path)
        try:
            raw_bytes = file_path.read_bytes()
        except OSError as exc:
            return ParsedFile(
                file_path=posix_path,
                module_name=module_name,
                language=self.language,
                file_hash="",
                line_count=0,
                is_package=is_package,
                parse_error=f"OSError reading file: {exc}",
            )

        file_hash = hashlib.sha256(raw_bytes).hexdigest()
        try:
            source = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            return ParsedFile(
                file_path=posix_path,
                module_name=module_name,
                language=self.language,
                file_hash=file_hash,
                line_count=0,
                is_package=is_package,
                parse_error=f"UnicodeDecodeError: {exc}",
            )

        return self.parse_source(source, relative_path=posix_path)

    def _collect_class(
        self,
        node: ast.ClassDef,
        *,
        posix_path: str,
        module_name: str,
        symbols: list[CodeSymbol],
    ) -> None:
        qualified_name = f"{module_name}.{node.name}" if module_name else node.name
        class_symbol_id = f"{posix_path}::{node.name}"
        symbols.append(
            CodeSymbol(
                symbol_id=class_symbol_id,
                file_path=posix_path,
                module_name=module_name,
                name=node.name,
                qualified_name=qualified_name,
                symbol_type="class",
                start_line=node.lineno,
                end_line=node.end_lineno or node.lineno,
                signature=_format_class_signature(node),
                docstring_summary=_first_docstring_line(node),
                decorators=_format_decorators(node.decorator_list),
                parent_symbol=None,
                calls=_extract_calls(node),
            )
        )

        for child in node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._collect_function(
                    child,
                    posix_path=posix_path,
                    module_name=module_name,
                    parent_class=node.name,
                    symbols=symbols,
                )

    def _collect_function(
        self,
        node: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        posix_path: str,
        module_name: str,
        parent_class: str | None,
        symbols: list[CodeSymbol],
    ) -> None:
        is_async = isinstance(node, ast.AsyncFunctionDef)
        symbol_type: SymbolType
        if parent_class is not None:
            symbol_type = "async_method" if is_async else "method"
            local_name = f"{parent_class}.{node.name}"
            parent_id: str | None = f"{posix_path}::{parent_class}"
        else:
            symbol_type = "async_function" if is_async else "function"
            local_name = node.name
            parent_id = None

        qualified_name = f"{module_name}.{local_name}" if module_name else local_name
        symbols.append(
            CodeSymbol(
                symbol_id=f"{posix_path}::{local_name}",
                file_path=posix_path,
                module_name=module_name,
                name=node.name,
                qualified_name=qualified_name,
                symbol_type=symbol_type,
                start_line=node.lineno,
                end_line=node.end_lineno or node.lineno,
                signature=_format_function_signature(node),
                docstring_summary=_first_docstring_line(node),
                decorators=_format_decorators(node.decorator_list),
                parent_symbol=parent_id,
                calls=_extract_calls(node),
            )
        )
