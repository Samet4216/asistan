"""Module-level import dependency graph, impact analysis, and cycle detection."""

from __future__ import annotations

import sys
from collections import defaultdict, deque
from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict

from personal_ai.repository.ast_parser import ImportRecord, ParsedFile


class DependencyEdge(BaseModel):
    """Directed import relationship from one module to another."""

    model_config = ConfigDict(frozen=True)

    source_module: str
    target_module: str
    is_internal: bool
    imported_names: tuple[str, ...] = ()


def _resolve_relative_base(parsed: ParsedFile, level: int) -> str:
    """Resolve the package prefix for a relative import of depth ``level``."""
    parts = [part for part in parsed.module_name.split(".") if part]
    if not parts:
        return ""
    if parsed.is_package:
        drop = level - 1
        base_parts = parts if drop == 0 else parts[:-drop]
    else:
        base_parts = parts[:-level]
    return ".".join(base_parts)


def _match_internal_module(candidate: str, internal_modules: set[str]) -> str | None:
    """Match an imported dotted path against the most specific known internal module."""
    if not candidate:
        return None
    parts = candidate.split(".")
    for idx in range(len(parts), 0, -1):
        prefix = ".".join(parts[:idx])
        if prefix in internal_modules:
            return prefix
    return None


class DependencyGraph:
    """Directed graph of internal and external module import relationships."""

    def __init__(self, parsed_files: Sequence[ParsedFile] = ()) -> None:
        self._internal_modules: set[str] = {
            parsed.module_name for parsed in parsed_files if parsed.module_name
        }
        self._internal_roots: set[str] = {
            module.split(".")[0] for module in self._internal_modules if module
        }
        self._outgoing: dict[str, set[str]] = defaultdict(set)
        self._incoming: dict[str, set[str]] = defaultdict(set)
        self._edges: list[DependencyEdge] = []
        self._external_packages: set[str] = set()

        for module in self._internal_modules:
            self._outgoing.setdefault(module, set())
            self._incoming.setdefault(module, set())

        for parsed in parsed_files:
            if parsed.module_name:
                self._process_file(parsed)

    def _process_file(self, parsed: ParsedFile) -> None:
        source = parsed.module_name
        for record in parsed.imports:
            targets = self._resolve_import_targets(parsed, record)
            for target_module, is_internal in targets:
                if is_internal:
                    if target_module != source:
                        self._outgoing[source].add(target_module)
                        self._incoming[target_module].add(source)
                        self._edges.append(
                            DependencyEdge(
                                source_module=source,
                                target_module=target_module,
                                is_internal=True,
                                imported_names=record.names,
                            )
                        )
                else:
                    top_pkg = target_module.split(".")[0]
                    if top_pkg and top_pkg not in sys.stdlib_module_names:
                        self._external_packages.add(top_pkg)
                        self._edges.append(
                            DependencyEdge(
                                source_module=source,
                                target_module=top_pkg,
                                is_internal=False,
                                imported_names=record.names,
                            )
                        )

    def _resolve_import_targets(
        self,
        parsed: ParsedFile,
        record: ImportRecord,
    ) -> list[tuple[str, bool]]:
        resolved: list[tuple[str, bool]] = []
        seen: set[tuple[str, bool]] = set()

        def _add(target: str, internal: bool) -> None:
            pair = (target, internal)
            if pair not in seen:
                seen.add(pair)
                resolved.append(pair)

        if record.is_relative:
            rel_base = _resolve_relative_base(parsed, record.level)
            base_module = (
                f"{rel_base}.{record.module}"
                if rel_base and record.module
                else (record.module or rel_base)
            )
        else:
            base_module = record.module or ""

        if not base_module:
            return resolved

        # Check whether any imported name itself resolves to a child submodule.
        matched_child = False
        for name in record.names:
            if name == "*":
                continue
            child_candidate = f"{base_module}.{name}"
            internal_child = _match_internal_module(child_candidate, self._internal_modules)
            if internal_child is not None:
                _add(internal_child, True)
                matched_child = True

        internal_base = _match_internal_module(base_module, self._internal_modules)
        if internal_base is not None:
            if not matched_child or internal_base != base_module:
                _add(internal_base, True)
            return resolved

        if not matched_child:
            top_root = base_module.split(".")[0]
            if not record.is_relative and top_root not in self._internal_roots:
                _add(base_module, False)

        return resolved

    def internal_modules(self) -> list[str]:
        """Return sorted list of internal Python modules."""
        return sorted(self._internal_modules)

    def dependencies_of(self, module_name: str) -> list[str]:
        """Return direct internal dependencies imported by ``module_name``."""
        return sorted(self._outgoing.get(module_name, set()))

    def dependents_of(self, module_name: str) -> list[str]:
        """Return direct internal modules that import ``module_name``."""
        return sorted(self._incoming.get(module_name, set()))

    def impact_area(self, module_name: str) -> list[str]:
        """Return transitive internal modules potentially impacted if ``module_name`` changes."""
        if module_name not in self._internal_modules:
            return []

        visited: set[str] = set()
        queue: deque[str] = deque(sorted(self._incoming.get(module_name, set())))
        while queue:
            current = queue.popleft()
            if current in visited or current == module_name:
                continue
            visited.add(current)
            for nxt in sorted(self._incoming.get(current, set())):
                if nxt not in visited:
                    queue.append(nxt)
        return sorted(visited)

    def external_dependencies(self) -> list[str]:
        """Return sorted third-party top-level package imports (excluding Python stdlib)."""
        return sorted(self._external_packages)

    def find_cycles(self) -> list[list[str]]:
        """Detect simple directed import cycles among internal modules."""
        cycles: list[list[str]] = []
        seen_signatures: set[tuple[str, ...]] = set()
        state: dict[str, int] = {}  # 0=unvisited, 1=visiting, 2=done
        stack: list[str] = []

        def _dfs(node: str) -> None:
            state[node] = 1
            stack.append(node)
            for neighbor in sorted(self._outgoing.get(node, set())):
                neighbor_state = state.get(neighbor, 0)
                if neighbor_state == 0:
                    _dfs(neighbor)
                elif neighbor_state == 1:
                    cycle_start = stack.index(neighbor)
                    cycle_nodes = stack[cycle_start:]
                    min_idx = cycle_nodes.index(min(cycle_nodes))
                    canonical = tuple(cycle_nodes[min_idx:] + cycle_nodes[:min_idx])
                    if canonical not in seen_signatures:
                        seen_signatures.add(canonical)
                        cycles.append([*canonical, canonical[0]])
            stack.pop()
            state[node] = 2

        for module in sorted(self._internal_modules):
            if state.get(module, 0) == 0:
                _dfs(module)

        return sorted(cycles)

    def adjacency_dict(self) -> dict[str, list[str]]:
        """Return sorted internal adjacency mapping for serialization."""
        return {
            module: sorted(self._outgoing.get(module, set()))
            for module in sorted(self._internal_modules)
        }

    def edges(self) -> list[DependencyEdge]:
        """Return all recorded dependency edges."""
        return list(self._edges)
