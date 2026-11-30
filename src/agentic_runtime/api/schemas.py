"""HTTP request and response models for the control plane."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agentic_runtime.models import (
    Budget,
    Plan,
    RunState,
    RunStatus,
    Usage,
    pending_approvals,
)
from agentic_runtime.observability.tracing import render_execution_graph, trace_document


class CreateRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    goal: str = Field(min_length=1, max_length=4_000)
    plan: Plan | None = None
    budget: Budget | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class DecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    step_id: str | None = None
    comment: str = Field(default="", max_length=2_000)


class StepView(BaseModel):
    id: str
    name: str
    status: str
    tool: str
    risk: str
    depends_on: list[str]
    requires_approval: bool
    attempts: int
    output: Any = None
    error: str | None = None
    critic_decision: str | None = None
    critic_score: float | None = None


class ApprovalView(BaseModel):
    id: str
    step_id: str
    status: str
    comment: str
    created_at: datetime
    resolved_at: datetime | None = None


class ToolCallView(BaseModel):
    id: str
    step_id: str
    tool_name: str
    arguments: dict[str, Any]
    output: Any = None
    error: str | None = None
    latency_ms: float
    attempt: int
    created_at: datetime


class RunResponse(BaseModel):
    run_id: str
    goal: str
    status: RunStatus
    rationale: str
    error: str | None
    budget: Budget
    usage: Usage
    steps: list[StepView]
    approvals: list[ApprovalView]
    pending_approvals: list[ApprovalView]
    tool_calls: list[ToolCallView]
    trace: dict[str, Any]
    mermaid: str
    metadata: dict[str, Any]
    created_at: datetime
    updated_at: datetime


class RunSummaryResponse(BaseModel):
    run_id: str
    goal: str
    status: RunStatus
    error: str | None
    created_at: datetime
    updated_at: datetime


def _approval_view(record) -> ApprovalView:
    return ApprovalView(
        id=record.id,
        step_id=record.step_id,
        status=record.status.value,
        comment=record.comment,
        created_at=record.created_at,
        resolved_at=record.resolved_at,
    )


def build_run_response(state: RunState) -> RunResponse:
    return RunResponse(
        run_id=state.id,
        goal=state.goal,
        status=state.status,
        rationale=state.rationale,
        error=state.error,
        budget=state.budget,
        usage=state.usage,
        steps=[
            StepView(
                id=step.definition.id,
                name=step.definition.name,
                status=step.status.value,
                tool=step.definition.tool,
                risk=step.definition.risk.value,
                depends_on=list(step.definition.depends_on),
                requires_approval=step.definition.requires_approval,
                attempts=step.attempts,
                output=step.output,
                error=step.error,
                critic_decision=step.critic.decision if step.critic else None,
                critic_score=step.critic.score if step.critic else None,
            )
            for step in state.steps.values()
        ],
        approvals=[_approval_view(record) for record in state.approvals],
        pending_approvals=[_approval_view(record) for record in pending_approvals(state)],
        tool_calls=[
            ToolCallView(
                id=call.id,
                step_id=call.step_id,
                tool_name=call.tool_name,
                arguments=call.arguments,
                output=call.output,
                error=call.error,
                latency_ms=call.latency_ms,
                attempt=call.attempt,
                created_at=call.created_at,
            )
            for call in state.tool_calls
        ],
        trace=trace_document(state),
        mermaid=render_execution_graph(state),
        metadata=state.metadata,
        created_at=state.created_at,
        updated_at=state.updated_at,
    )
