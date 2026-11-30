"""DAG validation and scheduling helpers.

The scheduler treats a step as ready only when every dependency has succeeded.
Human gates are not dependencies: a gated step stays out of the runnable set
until its approval record is approved, while independent read steps continue.
"""

from __future__ import annotations

import re

from agentic_runtime.errors import PlanValidationError
from agentic_runtime.models import (
    TERMINAL_STEP_STATUSES,
    RiskLevel,
    RunState,
    RunStatus,
    StepState,
    StepStatus,
    WorkflowStep,
    is_step_approved,
)

_STEP_ID = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")


def needs_human_gate(step: WorkflowStep) -> bool:
    """Return whether the step must pause before its tool runs."""

    return step.requires_approval or step.risk in {RiskLevel.WRITE, RiskLevel.EXTERNAL}


def validate_dag(steps: list[WorkflowStep], *, external_ok: set[str] | None = None) -> None:
    """Reject duplicate ids, dangling edges, self-edges, and cycles.

    ``external_ok`` lists step ids that already succeeded on the run and may
    be referenced by a replan without being repeated in ``steps``.
    """

    anchors = set(external_ok or set())
    ids = [step.id for step in steps]
    if len(ids) != len(set(ids)):
        raise PlanValidationError("plan contains a duplicate step id")
    if anchors & set(ids):
        overlap = ", ".join(sorted(anchors & set(ids)))
        raise PlanValidationError(f"replan reused an existing step id: {overlap}")

    for step in steps:
        if not _STEP_ID.match(step.id):
            raise PlanValidationError(f"step id '{step.id}' must match {_STEP_ID.pattern}")
        if len(step.depends_on) != len(set(step.depends_on)):
            raise PlanValidationError(f"step '{step.id}' has duplicate dependencies")
        for dependency in step.depends_on:
            if dependency == step.id:
                raise PlanValidationError(f"step '{step.id}' depends on itself")
            if dependency not in ids and dependency not in anchors:
                raise PlanValidationError(f"step '{step.id}' depends on unknown step '{dependency}'")

    graph: dict[str, list[str]] = {step.id: list(step.depends_on) for step in steps}
    for anchor in anchors:
        graph.setdefault(anchor, [])
    _ensure_acyclic(graph)


def _ensure_acyclic(graph: dict[str, list[str]]) -> None:
    indegree = {node: 0 for node in graph}
    children: dict[str, list[str]] = {node: [] for node in graph}
    for node, dependencies in graph.items():
        for dependency in dependencies:
            indegree[node] += 1
            children[dependency].append(node)
    queue = sorted(node for node, degree in indegree.items() if degree == 0)
    seen = 0
    while queue:
        node = queue.pop(0)
        seen += 1
        for child in children[node]:
            indegree[child] -= 1
            if indegree[child] == 0:
                queue.append(child)
        queue.sort()
    if seen != len(graph):
        raise PlanValidationError("plan contains a cycle")


def ready_steps(state: RunState) -> list[StepState]:
    """Pending steps whose dependencies have all succeeded, ordered by id."""

    ready: list[StepState] = []
    for step in state.steps.values():
        if step.status != StepStatus.PENDING:
            continue
        dependencies = [_require_step(state, step.definition.id, dep) for dep in step.definition.depends_on]
        if all(item.status == StepStatus.SUCCEEDED for item in dependencies):
            ready.append(step)
    ready.sort(key=lambda item: item.definition.id)
    return ready


def skip_unsatisfiable(state: RunState) -> list[str]:
    """Skip pending steps that can no longer succeed because a dependency is terminal and unsuccessful."""

    skipped: list[str] = []
    changed = True
    while changed:
        changed = False
        for step in state.steps.values():
            if step.status != StepStatus.PENDING or not step.definition.depends_on:
                continue
            dependencies = [_require_step(state, step.definition.id, dep) for dep in step.definition.depends_on]
            if any(item.status not in TERMINAL_STEP_STATUSES for item in dependencies):
                continue
            if any(item.status != StepStatus.SUCCEEDED for item in dependencies):
                step.status = StepStatus.SKIPPED
                step.error = "blocked by an unsuccessful dependency"
                skipped.append(step.definition.id)
                changed = True
    return skipped


def partition_ready(state: RunState, ready: list[StepState]) -> tuple[list[StepState], list[StepState]]:
    """Split ready steps into runnable work and steps that still need a human."""

    runnable: list[StepState] = []
    gated: list[StepState] = []
    for step in ready:
        if needs_human_gate(step.definition) and not is_step_approved(state, step.definition.id):
            gated.append(step)
        else:
            runnable.append(step)
    return runnable, gated


def terminal_status(state: RunState) -> RunStatus | None:
    """Return a terminal run status, or ``None`` when work is still open."""

    statuses = [step.status for step in state.steps.values()]
    if any(status not in TERMINAL_STEP_STATUSES for status in statuses):
        return None
    if not statuses:
        return RunStatus.FAILED
    if any(status == StepStatus.FAILED for status in statuses):
        return RunStatus.FAILED
    if any(status == StepStatus.REJECTED for status in statuses):
        return RunStatus.REJECTED
    if any(status == StepStatus.SUCCEEDED for status in statuses):
        return RunStatus.SUCCEEDED
    return RunStatus.FAILED


def depends_on_any(step: StepState, roots: set[str], steps: dict[str, StepState]) -> bool:
    """Return whether ``step`` transitively depends on any id in ``roots``."""

    seen: set[str] = set()
    stack = list(step.definition.depends_on)
    while stack:
        dependency = stack.pop()
        if dependency in seen:
            continue
        seen.add(dependency)
        if dependency in roots:
            return True
        parent = steps.get(dependency)
        if parent is not None:
            stack.extend(parent.definition.depends_on)
    return False


def _require_step(state: RunState, owner: str, dependency: str) -> StepState:
    try:
        return state.steps[dependency]
    except KeyError as exc:
        raise PlanValidationError(f"step '{owner}' depends on missing step '{dependency}'") from exc
