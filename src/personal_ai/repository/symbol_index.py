"""In-memory structural symbol index built from parsed repository files."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence

from personal_ai.repository.ast_parser import CodeSymbol, ParsedFile, SymbolType


class SymbolIndex:
    """Fast lookup index over classes, functions, and methods in a repository."""

    def __init__(self, parsed_files: Sequence[ParsedFile] = ()) -> None:
        self._by_id: dict[str, CodeSymbol] = {}
        self._by_name: dict[str, list[CodeSymbol]] = defaultdict(list)
        self._by_file: dict[str, list[CodeSymbol]] = defaultdict(list)
        self._by_module: dict[str, list[CodeSymbol]] = defaultdict(list)
        self._by_type: dict[SymbolType, list[CodeSymbol]] = defaultdict(list)

        for parsed in parsed_files:
            self.add_parsed_file(parsed)

    def add_parsed_file(self, parsed_file: ParsedFile) -> None:
        """Index every extracted symbol from ``parsed_file``."""
        for symbol in parsed_file.symbols:
            self._by_id[symbol.symbol_id] = symbol
            self._by_name[symbol.name.lower()].append(symbol)
            self._by_file[symbol.file_path].append(symbol)
            self._by_module[symbol.module_name].append(symbol)
            self._by_type[symbol.symbol_type].append(symbol)

    def get_symbol(self, symbol_id: str) -> CodeSymbol | None:
        """Look up a symbol by its unique ``symbol_id``."""
        return self._by_id.get(symbol_id)

    def find_by_name(self, name: str, *, exact: bool = True) -> list[CodeSymbol]:
        """Search symbols by exact name (case-insensitive) or substring match."""
        needle = name.strip().lower()
        if not needle:
            return []
        if exact:
            return list(self._by_name.get(needle, ()))
        matches = [
            symbol
            for symbol in self._by_id.values()
            if needle in symbol.name.lower() or needle in symbol.qualified_name.lower()
        ]
        return sorted(matches, key=lambda s: (s.file_path, s.start_line))

    def find_by_file(self, file_path: str) -> list[CodeSymbol]:
        """Return all symbols defined in a relative file path."""
        posix = file_path.replace("\\", "/")
        return list(self._by_file.get(posix, ()))

    def find_by_module(self, module_name: str) -> list[CodeSymbol]:
        """Return all symbols defined in a dotted module name."""
        return list(self._by_module.get(module_name, ()))

    def find_by_type(self, symbol_type: SymbolType) -> list[CodeSymbol]:
        """Return all symbols matching ``symbol_type``."""
        return list(self._by_type.get(symbol_type, ()))

    def all_symbols(self) -> list[CodeSymbol]:
        """Return all indexed symbols sorted deterministically by file and line."""
        return sorted(self._by_id.values(), key=lambda s: (s.file_path, s.start_line))

    def summary_counts(self) -> dict[str, int]:
        """Return symbol counts grouped by ``symbol_type`` plus total."""
        counts = Counter(symbol.symbol_type for symbol in self._by_id.values())
        summary: dict[str, int] = {key: counts[key] for key in sorted(counts)}
        summary["total"] = len(self._by_id)
        return summary
