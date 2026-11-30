"""Domain models for plans, runs, approvals, and budgets."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def utcnow() -> datetime:
    """Return a timezone-aware UTC timestamp."""

    return datetime.now(UTC)


def new_run_id() -> str:
    return "run_" + uuid4().hex[:12]


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


class RiskLevel(StrEnum):
    """Side-effect class of a step or tool.

    ``read`` may run unattended. ``write`` and ``external`` always stop at a
    human checkpoint before the tool is invoked.
    """

    READ = "read"
    WRITE = "write"
    EXTERNAL = "external"


_RISK_ORDER = {RiskLevel.READ: 0, RiskLevel.WRITE: 1, RiskLevel.EXTERNAL: 2}


def risk_rank(level: RiskLevel) -> int:
    return _RISK_ORDER[level]


class StepStatus(StrEnum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REJECTED = "rejected"
    SKIPPED = "skipped"
    SUPERSEDED = "superseded"


class RunStatus(StrEnum):
    PLANNING = "planning"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    REJECTED = "rejected"
    ESCALATED = "escalated"


class ApprovalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


TERMINAL_RUN_STATUSES = {
    RunStatus.SUCCEEDED,
    RunStatus.FAILED,
    RunStatus.REJECTED,
    RunStatus.ESCALATED,
}

TERMINAL_STEP_STATUSES = {
    StepStatus.SUCCEEDED,
    StepStatus.FAILED,
    StepStatus.REJECTED,
    StepStatus.SKIPPED,
    StepStatus.SUPERSEDED,
}


class WorkflowStep(BaseModel):
    """One node in a workflow DAG."""

    model_config = ConfigDict(extra="ignore")

    id: str
    name: str
    description: str = ""
    tool: str
    tool_args: dict[str, Any] = Field(default_factory=dict)
    depends_on: list[str] = Field(default_factory=list)
    risk: RiskLevel = RiskLevel.READ
    requires_approval: bool = False
    acceptance_criteria: list[str] = Field(default_factory=list)
    max_retries: int = Field(default=2, ge=0, le=8)


class Plan(BaseModel):
    """A typed DAG produced by the planner or supplied by a caller."""

    model_config = ConfigDict(extra="ignore")

    goal: str = ""
    rationale: str = ""
    steps: list[WorkflowStep] = Field(min_length=1)


class Budget(BaseModel):
    """Hard circuit breakers for a single run."""

    model_config = ConfigDict(extra="ignore")

    max_steps: int = Field(default=25, ge=0)
    max_tokens: int = Field(default=100_000, ge=0)
    max_replans: int = Field(default=2, ge=0)
    max_tool_calls: int = Field(default=100, ge=0)


class Usage(BaseModel):
    """Observed consumption against a :class:`Budget`."""

    model_config = ConfigDict(extra="ignore")

    steps_executed: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    replans: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class CriticVerdict(BaseModel):
    """Structured review of a single step output."""

    model_config = ConfigDict(extra="ignore")

    decision: str
    score: float = Field(ge=0, le=1)
    reasons: list[str] = Field(default_factory=list)
    feedback: str = ""

    def model_post_init(self, _context: Any) -> None:
        if self.decision not in {"approve", "replan", "escalate"}:
            raise ValueError("decision must be approve, replan, or escalate")


class ApprovalRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    step_id: str
    status: ApprovalStatus
    comment: str = ""
    created_at: datetime
    resolved_at: datetime | None = None


class ToolCallRecord(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    step_id: str
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    output: Any = None
    error: str | None = None
    latency_ms: float = 0
    attempt: int = 1
    created_at: datetime


class Span(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    parent_id: str | None = None
    name: str
    kind: str
    status: str = "running"
    start_time: datetime
    end_time: datetime | None = None
    latency_ms: float | None = None
    attributes: dict[str, Any] = Field(default_factory=dict)


class Trace(BaseModel):
    """Ordered span log for one run."""

    model_config = ConfigDict(extra="ignore")

    run_id: str
    spans: list[Span] = Field(default_factory=list)
    next_id: int = 1


class StepState(BaseModel):
    model_config = ConfigDict(extra="ignore")

    definition: WorkflowStep
    status: StepStatus = StepStatus.PENDING
    output: Any = None
    error: str | None = None
    attempts: int = 0
    critic: CriticVerdict | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class RunState(BaseModel):
    """Full checkpoint of a workflow run. This object is the unit of durability."""

    model_config = ConfigDict(extra="ignore")

    id: str
    goal: str
    status: RunStatus
    rationale: str = ""
    steps: dict[str, StepState] = Field(default_factory=dict)
    budget: Budget = Field(default_factory=Budget)
    usage: Usage = Field(default_factory=Usage)
    approvals: list[ApprovalRecord] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    trace: Trace
    error: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class RunSummary(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    goal: str
    status: RunStatus
    error: str | None = None
    created_at: datetime
    updated_at: datetime


def new_run(
    goal: str,
    budget: Budget | None = None,
    *,
    metadata: dict[str, Any] | None = None,
    run_id: str | None = None,
    status: RunStatus = RunStatus.PLANNING,
) -> RunState:
    now = utcnow()
    identifier = run_id or new_run_id()
    return RunState(
        id=identifier,
        goal=goal,
        status=status,
        budget=budget or Budget(),
        usage=Usage(),
        trace=Trace(run_id=identifier),
        metadata=dict(metadata or {}),
        created_at=now,
        updated_at=now,
    )


def pending_approvals(state: RunState) -> list[ApprovalRecord]:
    return [record for record in state.approvals if record.status == ApprovalStatus.PENDING]


def is_step_approved(state: RunState, step_id: str) -> bool:
    for record in reversed(state.approvals):
        if record.step_id == step_id:
            return record.status == ApprovalStatus.APPROVED
    return False


def latest_approval(state: RunState, step_id: str) -> ApprovalRecord | None:
    for record in reversed(state.approvals):
        if record.step_id == step_id:
            return record
    return None
