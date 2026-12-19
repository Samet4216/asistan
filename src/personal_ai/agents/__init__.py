"""Specialist agents, task planner, context builder, and safe editing tools."""

from personal_ai.agents.coding_agent import (
    CODING_PROMPT_VERSION,
    CodingAgent,
    CodingTaskResult,
)
from personal_ai.agents.context_builder import (
    CodingContext,
    ContextBuilder,
    FileContextSlice,
)
from personal_ai.agents.debugging_agent import (
    DEBUGGING_PROMPT_VERSION,
    DebugAttempt,
    DebuggingAgent,
    DebugSessionResult,
)
from personal_ai.agents.file_tools import WorkspaceFileTool
from personal_ai.agents.patch import (
    PatchResult,
    SearchReplaceEdit,
    apply_edits,
    parse_edit_blocks,
    rollback_patch,
)
from personal_ai.agents.planner import PlanStep, TaskPlan, TaskPlanner

__all__ = [
    "CODING_PROMPT_VERSION",
    "DEBUGGING_PROMPT_VERSION",
    "CodingAgent",
    "CodingContext",
    "CodingTaskResult",
    "ContextBuilder",
    "DebugAttempt",
    "DebugSessionResult",
    "DebuggingAgent",
    "FileContextSlice",
    "PatchResult",
    "PlanStep",
    "SearchReplaceEdit",
    "TaskPlan",
    "TaskPlanner",
    "WorkspaceFileTool",
    "apply_edits",
    "parse_edit_blocks",
    "rollback_patch",
]
