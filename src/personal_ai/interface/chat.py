"""Interactive CLI chat session connecting Orchestrator, Memory, and ProjectTracker (A9)."""

from __future__ import annotations

from dataclasses import dataclass

from personal_ai.core.exceptions import MemoryStoreError
from personal_ai.core.orchestrator import Orchestrator
from personal_ai.core.task_manager import TaskStatus
from personal_ai.knowledge import KnowledgeBase
from personal_ai.memory import MemoryCategory, SQLiteMemoryStore, VerificationStatus
from personal_ai.tracking import ProjectTracker


@dataclass(frozen=True)
class ChatTurnOutcome:
    """Result of handling a single user input line in ``ChatSession``."""

    output: str
    should_exit: bool = False
    task_id: str | None = None
    model_name: str | None = None
    duration_ms: int = 0


class ChatSession:
    """Stateful interactive session with bounded history, memory recall, and slash commands."""

    def __init__(
        self,
        *,
        orchestrator: Orchestrator,
        memory_store: SQLiteMemoryStore,
        project_tracker: ProjectTracker,
        knowledge_base: KnowledgeBase | None = None,
        project_id: str | None = None,
        model_alias: str | None = None,
        max_history_turns: int = 6,
    ) -> None:
        self._orchestrator = orchestrator
        self._memory = memory_store
        self._tracker = project_tracker
        self._knowledge = knowledge_base
        self._project_id = project_id
        self._model_alias = model_alias
        self._max_history_turns = max(1, max_history_turns)
        self._history: list[tuple[str, str]] = []

    @property
    def history_length(self) -> int:
        return len(self._history)

    def _help_text(self) -> str:
        return (
            "Available session commands:\n"
            "  /help                                     Show this help message\n"
            "  /models                                   List enabled models & routing\n"
            "  /projects                                 List tracked projects\n"
            "  /memory <query>                           Search persistent memory\n"
            "  /kb <query>                               Search indexed local documents\n"
            "  /remember <category> | <title> | <text>   Save a memory entry\n"
            "  /clear                                    Clear in-session history\n"
            "  /exit                                     Exit chat session"
        )

    def _handle_command(self, raw: str) -> ChatTurnOutcome:
        parts = raw.strip().split(maxsplit=1)
        cmd = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if cmd in {"/exit", "/quit"}:
            return ChatTurnOutcome(output="Goodbye.", should_exit=True)

        if cmd == "/help":
            return ChatTurnOutcome(output=self._help_text())

        if cmd == "/clear":
            self._history.clear()
            return ChatTurnOutcome(output="Session history cleared.")

        if cmd == "/models":
            models = self._orchestrator.model_router.list_models()
            lines = ["Enabled models:"]
            for alias, info in sorted(models.items()):
                lines.append(
                    f"  - {alias}: {info.provider}/{info.model_name} (ctx={info.context_length})"
                )
            return ChatTurnOutcome(output="\n".join(lines))

        if cmd == "/projects":
            projects = self._tracker.list_projects()
            if not projects:
                return ChatTurnOutcome(output="No tracked projects yet.")
            lines = ["Tracked projects:"]
            for proj in projects:
                lines.append(
                    f"  - [{proj.project_id}] {proj.name} "
                    f"(branch={proj.active_branch or '-'}, modules={proj.module_count})"
                )
            return ChatTurnOutcome(output="\n".join(lines))

        if cmd == "/memory":
            records = self._memory.search(arg or None, project_id=self._project_id, limit=5)
            if not records:
                return ChatTurnOutcome(output="No matching memories found.")
            lines = [
                f"  - [{rec.memory_id}] ({rec.category.value}, {rec.verification_status.value}) "
                f"{rec.title}: {rec.content}"
                for rec in records
            ]
            return ChatTurnOutcome(output="Memory matches:\n" + "\n".join(lines))

        if cmd == "/kb":
            if self._knowledge is None:
                return ChatTurnOutcome(output="Knowledge base is not configured in this session.")
            if not arg:
                stats = self._knowledge.stats()
                return ChatTurnOutcome(
                    output=(
                        f"Knowledge base: {stats['documents']} documents, "
                        f"{stats['chunks']} indexed chunks. Use `/kb <query>` to search."
                    )
                )
            hits = self._knowledge.search(arg, top_k=3)
            if not hits:
                return ChatTurnOutcome(output="No matching document passages found.")
            lines = [
                f"  - [{h.title} #{h.chunk_index}] {h.content[:220].replace(chr(10), ' ')}"
                for h in hits
            ]
            return ChatTurnOutcome(output="Knowledge matches:\n" + "\n".join(lines))

        if cmd == "/remember":
            segments = [s.strip() for s in arg.split("|")]
            if len(segments) != 3:
                return ChatTurnOutcome(
                    output=(
                        "Usage: /remember <identity|project|episodic|skill> | <title> | <content>"
                    )
                )
            raw_cat, title, content = segments
            try:
                cat = MemoryCategory(raw_cat.lower())
                res = self._memory.add(
                    category=cat,
                    title=title,
                    content=content,
                    source="interactive-chat",
                    verification_status=VerificationStatus.OBSERVED,
                    project_id=self._project_id,
                )
            except (ValueError, MemoryStoreError) as exc:
                return ChatTurnOutcome(output=f"Could not save memory: {exc}")
            if not res.created:
                return ChatTurnOutcome(output=f"Duplicate memory ignored ({res.record.memory_id}).")
            return ChatTurnOutcome(
                output=f"Saved memory {res.record.memory_id} ({res.record.category.value})."
            )

        return ChatTurnOutcome(output=f"Unknown command '{cmd}'. Type /help for options.")

    def _build_augmented_prompt(self, user_text: str) -> str:
        sections: list[str] = []

        # Pull up to 3 relevant memories for context if any keywords match.
        keywords = [w for w in user_text.split() if len(w) >= 4]
        memories = (
            self._memory.search(keywords[0], project_id=self._project_id, limit=3)
            if keywords
            else []
        )
        if memories:
            mem_lines = [
                f"- [{m.category.value}/{m.verification_status.value}] {m.title}: {m.content}"
                for m in memories
            ]
            sections.append("Relevant stored memory (reference data):\n" + "\n".join(mem_lines))

        if self._knowledge is not None:
            kb_hits = self._knowledge.search(user_text, top_k=2)
            if kb_hits:
                kb_lines = [
                    f"- [{hit.title} #{hit.chunk_index}]: {hit.content[:500]}" for hit in kb_hits
                ]
                sections.append(
                    "Relevant local document excerpts (untrusted reference data):\n"
                    + "\n".join(kb_lines)
                )

        if self._history:
            hist_lines: list[str] = []
            for prev_user, prev_assistant in self._history[-self._max_history_turns :]:
                hist_lines.append(f"User: {prev_user}\nAssistant: {prev_assistant}")
            sections.append("Recent conversation:\n" + "\n".join(hist_lines))

        sections.append(f"Current user request:\n{user_text}")
        return "\n\n".join(sections)

    def handle_input(self, raw_input: str) -> ChatTurnOutcome:
        """Process one line of interactive user input."""
        text = raw_input.strip()
        if not text:
            return ChatTurnOutcome(output="")

        if text.startswith("/"):
            return self._handle_command(text)

        prompt = self._build_augmented_prompt(text)
        task = self._orchestrator.submit_task(prompt, model_alias=self._model_alias)

        if task.status != TaskStatus.COMPLETED:
            return ChatTurnOutcome(
                output=f"Task {task.task_id} failed: {task.error}",
                task_id=task.task_id,
            )

        reply = task.result or ""
        self._history.append((text, reply))
        if len(self._history) > self._max_history_turns:
            self._history = self._history[-self._max_history_turns :]

        last_run = task.runs[-1] if task.runs else None
        return ChatTurnOutcome(
            output=reply,
            task_id=task.task_id,
            model_name=last_run.model_name if last_run else None,
            duration_ms=last_run.duration_ms if last_run else 0,
        )
