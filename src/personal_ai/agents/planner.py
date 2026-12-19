"""Scoped task planner preventing unnecessary file modifications."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from personal_ai.agents.context_builder import CodingContext


class PlanStep(BaseModel):
    """Single executable step inside a coding task plan."""

    model_config = ConfigDict(frozen=True)

    step_number: int = Field(ge=1)
    action: str = Field(min_length=1)
    target_files: tuple[str, ...] = ()
    rationale: str = ""


class TaskPlan(BaseModel):
    """Bounded implementation plan produced before code edits begin."""

    model_config = ConfigDict(frozen=True)

    goal: str
    target_files: tuple[str, ...]
    steps: tuple[PlanStep, ...]
    acceptance_criteria: tuple[str, ...]
    out_of_scope_guard: str


class TaskPlanner:
    """Builds minimal, targeted engineering plans from repository analysis and context."""

    def create_plan(self, *, request: str, context: CodingContext) -> TaskPlan:
        """Create a deterministic, scoped implementation plan for ``request``."""
        targets = tuple(item.file_path for item in context.selected_files)
        steps: list[PlanStep] = [
            PlanStep(
                step_number=1,
                action="Inspect target modules and AST symbols",
                target_files=targets,
                rationale="Verify existing interfaces and conventions before editing.",
            ),
            PlanStep(
                step_number=2,
                action="Apply minimal targeted SEARCH/REPLACE edits",
                target_files=targets,
                rationale="Implement the requested change without unrelated modifications.",
            ),
            PlanStep(
                step_number=3,
                action="Validate Python AST syntax of modified files and inspect diff",
                target_files=targets,
                rationale="Prevent broken syntax from entering the working tree.",
            ),
        ]

        if context.related_test_files:
            steps.append(
                PlanStep(
                    step_number=4,
                    action="Identify related tests for verification",
                    target_files=context.related_test_files,
                    rationale="Ensure regressions in related tests are checked.",
                )
            )

        criteria = (
            "All requested changes apply cleanly without ambiguity.",
            "Every modified Python file parses cleanly via Python ast.parse.",
            "No files outside the workspace or secret files are accessed.",
            "Unified diff is generated for review.",
        )

        return TaskPlan(
            goal=request.strip(),
            target_files=targets,
            steps=tuple(steps),
            acceptance_criteria=criteria,
            out_of_scope_guard=(
                "Modify only the minimal files required for the request; "
                "do not rewrite unrelated modules or touch protected branches."
            ),
        )
