"""DAG validation and scheduling, without a model or a database."""

import pytest

from agentic_runtime.dag import (
    needs_human_gate,
    partition_ready,
    ready_steps,
    skip_unsatisfiable,
    terminal_status,
    validate_dag,
)
from agentic_runtime.errors import PlanValidationError
from agentic_runtime.models import (
    RiskLevel,
    RunState,
    RunStatus,
    StepState,
    StepStatus,
    WorkflowStep,
    new_run,
)
from agentic_runtime.refs import resolve_refs


def _step(step_id: str, *, depends_on: list[str] | None = None, risk: RiskLevel = RiskLevel.READ) -> WorkflowStep:
    return WorkflowStep(
        id=step_id,
        name=step_id,
        tool="calculator",
        tool_args={"expression": "1+1"},
        depends_on=depends_on or [],
        risk=risk,
    )


def _state(steps: list[tuple[WorkflowStep, StepStatus]]) -> RunState:
    state = new_run("goal")
    for definition, status in steps:
        state.steps[definition.id] = StepState(definition=definition, status=status)
    return state


def test_validate_dag_rejects_cycles_and_unknown_edges() -> None:
    with pytest.raises(PlanValidationError, match="cycle"):
        validate_dag([_step("a", depends_on=["b"]), _step("b", depends_on=["a"])])
    with pytest.raises(PlanValidationError, match="unknown"):
        validate_dag([_step("a", depends_on=["missing"])])
    with pytest.raises(PlanValidationError, match="duplicate"):
        validate_dag([_step("a"), _step("a")])


def test_ready_steps_wait_for_every_dependency() -> None:
    state = _state(
        [
            (_step("a"), StepStatus.SUCCEEDED),
            (_step("b"), StepStatus.PENDING),
            (_step("c", depends_on=["a", "b"]), StepStatus.PENDING),
        ]
    )
    assert [step.definition.id for step in ready_steps(state)] == ["b"]
    state.steps["b"].status = StepStatus.SUCCEEDED
    assert [step.definition.id for step in ready_steps(state)] == ["c"]


def test_skip_propagates_through_a_rejected_dependency() -> None:
    state = _state(
        [
            (_step("a"), StepStatus.REJECTED),
            (_step("b", depends_on=["a"]), StepStatus.PENDING),
            (_step("c", depends_on=["b"]), StepStatus.PENDING),
        ]
    )
    skipped = skip_unsatisfiable(state)
    assert skipped == ["b", "c"]
    assert terminal_status(state) == RunStatus.REJECTED


def test_write_and_external_steps_are_gated_until_approved() -> None:
    write = _step("write", risk=RiskLevel.WRITE)
    read = _step("read")
    assert needs_human_gate(write)
    assert not needs_human_gate(read)
    state = _state([(write, StepStatus.PENDING), (read, StepStatus.PENDING)])
    runnable, gated = partition_ready(state, ready_steps(state))
    assert [step.definition.id for step in runnable] == ["read"]
    assert [step.definition.id for step in gated] == ["write"]


def test_resolve_refs_reads_upstream_output() -> None:
    scope = {"goal": "g", "steps": {"search": {"output": {"context": "severity: sev2"}}}}
    resolved = resolve_refs(
        {"text": {"$ref": "steps.search.output.context"}, "keep": "literal"},
        scope,
    )
    assert resolved == {"text": "severity: sev2", "keep": "literal"}
