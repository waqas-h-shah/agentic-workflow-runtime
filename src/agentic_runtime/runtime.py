"""Facade that wires the agent loop to a checkpoint store and tool policy."""

from __future__ import annotations

from typing import Any

from agentic_runtime.agents.critic import Critic
from agentic_runtime.agents.executor import Executor, RetryPolicy
from agentic_runtime.agents.loop import AgentLoop
from agentic_runtime.agents.planner import Planner, normalize_step
from agentic_runtime.config import Settings
from agentic_runtime.dag import validate_dag
from agentic_runtime.errors import InvalidTransitionError
from agentic_runtime.llm import LLMProvider, build_llm_provider
from agentic_runtime.models import (
    TERMINAL_RUN_STATUSES,
    ApprovalStatus,
    Budget,
    Plan,
    RunState,
    RunStatus,
    StepState,
    StepStatus,
    new_run,
    pending_approvals,
    utcnow,
)
from agentic_runtime.observability.tracing import SpanKind, Tracer
from agentic_runtime.state.store import CheckpointStore, SQLiteCheckpointStore
from agentic_runtime.tools.base import ToolRegistry
from agentic_runtime.tools.builtin import build_default_registry
from agentic_runtime.tools.policy import ToolPolicy


class WorkflowRuntime:
    """Start, inspect, and resume durable workflow runs.

    Tool execution is at-least-once. ``recover`` resets steps left in ``running``
    after a crash and continues from the last checkpoint. Approval decisions are
    stored before the resumed steps execute, so a second crash cannot forget a
    human's choice.
    """

    def __init__(
        self,
        *,
        store: CheckpointStore,
        registry: ToolRegistry,
        llm: LLMProvider,
        policy: ToolPolicy | None = None,
        budget: Budget | None = None,
        retry: RetryPolicy | None = None,
        sleeper: Any = None,
        max_parallel: int = 8,
        auto_approve: bool = False,
        rate_limiter: Any = None,
    ):
        self.store = store
        self.registry = registry
        self.llm = llm
        self.policy = policy or ToolPolicy()
        self.default_budget = budget or Budget()
        self.auto_approve = auto_approve
        executor = Executor(
            registry,
            self.policy,
            retry=retry,
            sleeper=sleeper,
            max_parallel=max_parallel,
            rate_limiter=rate_limiter,
        )
        self.loop = AgentLoop(Planner(llm, registry), executor, Critic(llm))

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        llm: LLMProvider | None = None,
        auto_approve: bool = False,
    ) -> WorkflowRuntime:
        settings = settings or Settings()
        registry = build_default_registry(allow_network=settings.http_allow_network)
        provider = llm or build_llm_provider(settings)
        policy = ToolPolicy(allowlist=settings.allowlist())
        return cls(
            store=SQLiteCheckpointStore(settings.database_path),
            registry=registry,
            llm=provider,
            policy=policy,
            budget=Budget(
                max_steps=settings.max_steps,
                max_tokens=settings.max_tokens,
                max_replans=settings.max_replans,
                max_tool_calls=settings.max_tool_calls,
            ),
            retry=RetryPolicy(
                base_delay_s=settings.retry_base_delay_s,
                max_delay_s=settings.retry_max_delay_s,
                jitter=settings.retry_jitter,
            ),
            max_parallel=settings.max_parallel,
            auto_approve=auto_approve,
        )

    async def start_goal(
        self,
        goal: str,
        *,
        budget: Budget | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> RunState:
        state = new_run(goal, budget or self.default_budget, metadata=metadata)
        self.store.save(state)
        state = await self.loop.run(state, persist=self.store.save)
        if self.auto_approve:
            state = await self._drain(state)
        return state

    async def start_plan(
        self,
        plan: Plan,
        *,
        budget: Budget | None = None,
        metadata: dict[str, Any] | None = None,
        goal: str | None = None,
    ) -> RunState:
        steps = [normalize_step(step, self.registry) for step in plan.steps]
        validate_dag(steps)
        state = new_run(
            goal or plan.goal,
            budget or self.default_budget,
            metadata=metadata,
            status=RunStatus.RUNNING,
        )
        state.rationale = plan.rationale
        for step in steps:
            state.steps[step.id] = StepState(definition=step)
        self.store.save(state)
        state = await self.loop.run(state, persist=self.store.save)
        if self.auto_approve:
            state = await self._drain(state)
        return state

    def get(self, run_id: str) -> RunState:
        return self.store.load(run_id)

    def list_runs(self, limit: int = 50):
        return self.store.list_runs(limit)

    async def resume(
        self,
        run_id: str,
        *,
        decision: str,
        step_id: str | None = None,
        comment: str = "",
    ) -> RunState:
        if decision not in {"approve", "reject"}:
            raise InvalidTransitionError(f"unknown decision '{decision}'")
        state = self.store.load(run_id)
        if state.status != RunStatus.WAITING_APPROVAL:
            raise InvalidTransitionError(f"run '{run_id}' is {state.status.value}, not waiting_approval")
        pending = pending_approvals(state)
        if step_id is None:
            if len(pending) != 1:
                raise InvalidTransitionError("step_id is required when multiple approvals are pending")
            step_id = pending[0].step_id
        record = next((item for item in pending if item.step_id == step_id), None)
        if record is None or step_id not in state.steps:
            raise InvalidTransitionError(f"step '{step_id}' is not waiting for approval")

        tracer = Tracer(state.trace)
        span = tracer.start(
            "approval",
            SpanKind.APPROVAL,
            attributes={"step_id": step_id, "decision": decision},
        )
        now = utcnow()
        step = state.steps[step_id]
        if decision == "approve":
            record.status = ApprovalStatus.APPROVED
            record.comment = comment
            record.resolved_at = now
            step.status = StepStatus.PENDING
        else:
            record.status = ApprovalStatus.REJECTED
            record.comment = comment
            record.resolved_at = now
            step.status = StepStatus.REJECTED
            step.error = comment or "rejected by reviewer"
            step.finished_at = now
        tracer.end(span, status=decision, comment=comment)
        state.status = RunStatus.RUNNING
        self.store.save(state)
        return await self.loop.run(state, persist=self.store.save)

    async def recover(self, run_id: str) -> RunState:
        """Continue a run that stopped because the process died.

        Terminal runs are returned unchanged. A run parked at an approval gate
        stays parked unless a step was left ``running`` and must be retried.
        """

        state = self.store.load(run_id)
        if state.status in TERMINAL_RUN_STATUSES:
            return state
        tracer = Tracer(state.trace)
        tracer.close_open()
        restarted = False
        for step in state.steps.values():
            if step.status == StepStatus.RUNNING:
                step.status = StepStatus.PENDING
                restarted = True
        if state.status == RunStatus.WAITING_APPROVAL and not restarted:
            self.store.save(state)
            return state
        state.status = RunStatus.RUNNING if state.steps else RunStatus.PLANNING
        self.store.save(state)
        state = await self.loop.run(state, persist=self.store.save)
        if self.auto_approve:
            state = await self._drain(state)
        return state

    async def _drain(self, state: RunState) -> RunState:
        guard = 0
        while state.status == RunStatus.WAITING_APPROVAL:
            guard += 1
            if guard > 25:
                raise InvalidTransitionError("auto-approve exceeded 25 checkpoints")
            pending = pending_approvals(state)
            if not pending:
                break
            state = await self.resume(
                state.id,
                decision="approve",
                step_id=pending[0].step_id,
                comment="auto-approved",
            )
        return state
