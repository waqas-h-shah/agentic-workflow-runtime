"""Planner, executor, and critic scheduling loop.

The loop persists after every transition. A ``write`` or ``external`` step, or
any step with ``requires_approval``, is marked ``waiting_approval`` as soon as
it is ready. Independent read steps still run. The run returns at
``waiting_approval`` only when every ready step is gated.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from agentic_runtime.agents.critic import Critic
from agentic_runtime.agents.executor import ExecutionOutcome, Executor, StepJob
from agentic_runtime.agents.planner import Planner
from agentic_runtime.budget import UsageMeter
from agentic_runtime.dag import (
    depends_on_any,
    partition_ready,
    ready_steps,
    skip_unsatisfiable,
    terminal_status,
    validate_dag,
)
from agentic_runtime.errors import BudgetExceededError, LLMError, PlanValidationError
from agentic_runtime.models import (
    TERMINAL_RUN_STATUSES,
    ApprovalRecord,
    ApprovalStatus,
    RunState,
    RunStatus,
    StepState,
    StepStatus,
    WorkflowStep,
    new_id,
    pending_approvals,
    utcnow,
)
from agentic_runtime.observability.tracing import SpanKind, Tracer
from agentic_runtime.refs import build_scope

logger = logging.getLogger(__name__)
Persist = Callable[[RunState], None]


class AgentLoop:
    """Drive one run until it completes, pauses for a human, or fails."""

    def __init__(self, planner: Planner, executor: Executor, critic: Critic):
        self.planner = planner
        self.executor = executor
        self.critic = critic

    async def run(self, state: RunState, *, persist: Persist) -> RunState:
        meter = UsageMeter(state.budget, state.usage)
        try:
            if not state.steps and state.status == RunStatus.PLANNING:
                await self._create_plan(state, meter, persist)
            if state.status not in TERMINAL_RUN_STATUSES:
                await self._drive(state, meter, persist)
        except BudgetExceededError as exc:
            _account_plan_tokens(meter, exc)
            _fail_run(state, str(exc))
        except PlanValidationError as exc:
            _account_plan_tokens(meter, exc)
            _fail_run(state, str(exc))
        except LLMError as exc:
            _fail_run(state, str(exc))
        persist(state)
        logger.info("run %s -> %s", state.id, state.status.value)
        return state

    async def _create_plan(self, state: RunState, meter: UsageMeter, persist: Persist) -> None:
        state.status = RunStatus.PLANNING
        persist(state)
        tracer = Tracer(state.trace)
        span = tracer.start("plan", SpanKind.PLAN, attributes={"goal": state.goal})
        try:
            result = await self.planner.create_plan(state.goal)
            meter.add_tokens(result.prompt_tokens, result.completion_tokens)
            _install(state, result.steps, external_ok=set())
            state.rationale = result.rationale
            state.status = RunStatus.RUNNING
            tracer.end(
                span,
                status="ok",
                step_count=len(result.steps),
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
                rationale=result.rationale,
            )
        except Exception:
            tracer.end(span, status="error")
            raise
        persist(state)

    async def _drive(self, state: RunState, meter: UsageMeter, persist: Persist) -> None:
        tracer = Tracer(state.trace)
        span = tracer.start("drive", SpanKind.RUN, attributes={"goal": state.goal})
        try:
            await self._schedule(state, meter, tracer, persist)
            tracer.end(span, status=state.status.value, run_status=state.status.value)
        except Exception:
            tracer.end(span, status="error")
            raise
        persist(state)

    async def _schedule(
        self,
        state: RunState,
        meter: UsageMeter,
        tracer: Tracer,
        persist: Persist,
    ) -> None:
        limit = max(8, (state.budget.max_steps + state.budget.max_replans + 2) * 4)
        for _ in range(limit):
            if state.status in TERMINAL_RUN_STATUSES:
                return
            skip_unsatisfiable(state)
            ready = ready_steps(state)
            runnable, gated = partition_ready(state, ready)
            for step in gated:
                _mark_waiting(state, step)
            if runnable or gated:
                persist(state)
            if runnable:
                deferred = await self._run_batch(state, runnable, meter, tracer, persist)
                if state.status in TERMINAL_RUN_STATUSES:
                    persist(state)
                    return
                if deferred:
                    raise BudgetExceededError(
                        f"step budget exhausted ({state.usage.steps_executed}/{state.budget.max_steps})"
                    )
                continue
            if gated or any(step.status == StepStatus.WAITING_APPROVAL for step in state.steps.values()):
                state.status = RunStatus.WAITING_APPROVAL
                persist(state)
                logger.info(
                    "run %s waiting for approval on %s",
                    state.id,
                    [step.definition.id for step in state.steps.values() if step.status == StepStatus.WAITING_APPROVAL],
                )
                return
            resolved = terminal_status(state)
            if resolved is None:
                _fail_run(state, "scheduler could not make progress")
                return
            state.status = resolved
            _set_terminal_error(state)
            persist(state)
            return
        _fail_run(state, "scheduler iteration limit exceeded")

    async def _run_batch(
        self,
        state: RunState,
        runnable: list[StepState],
        meter: UsageMeter,
        tracer: Tracer,
        persist: Persist,
    ) -> bool:
        admitted: list[StepState] = []
        deferred = False
        for step in runnable:
            try:
                meter.reserve_step()
            except BudgetExceededError:
                deferred = True
                break
            admitted.append(step)
        if not admitted:
            raise BudgetExceededError(f"step budget exhausted ({state.usage.steps_executed}/{state.budget.max_steps})")

        span_ids: dict[str, str] = {}
        for step in admitted:
            step.status = StepStatus.RUNNING
            step.started_at = utcnow()
            step.error = None
            span_ids[step.definition.id] = tracer.start(
                step.definition.id,
                SpanKind.STEP,
                attributes={
                    "tool": step.definition.tool,
                    "risk": step.definition.risk.value,
                    "name": step.definition.name,
                },
            )
        persist(state)

        scope = build_scope(
            state.goal,
            {step_id: {"output": step.output, "status": step.status.value} for step_id, step in state.steps.items()},
        )
        jobs = [
            StepJob(
                step=step.definition,
                run_id=state.id,
                goal=state.goal,
                scope=scope,
                parent_span=span_ids[step.definition.id],
                state=state,
                meter=meter,
                tracer=tracer,
            )
            for step in admitted
        ]
        outcomes = await self.executor.execute_many(jobs)
        replans: list[tuple[StepState, str]] = []
        escalations: list[tuple[StepState, str]] = []
        budget_error: BudgetExceededError | None = None

        for step in admitted:
            outcome = outcomes[step.definition.id]
            span_id = span_ids[step.definition.id]
            if isinstance(outcome, BudgetExceededError):
                budget_error = outcome
                step.status = StepStatus.FAILED
                step.error = str(outcome)
                step.finished_at = utcnow()
                tracer.end(span_id, status="failed", error=str(outcome))
                continue
            if isinstance(outcome, Exception):
                step.status = StepStatus.FAILED
                step.error = str(outcome)
                step.finished_at = utcnow()
                tracer.end(span_id, status="failed", error=str(outcome))
                continue
            assert isinstance(outcome, ExecutionOutcome)
            step.attempts = outcome.attempts
            step.output = outcome.output
            if outcome.failed:
                step.status = StepStatus.FAILED
                step.error = outcome.error
                step.finished_at = utcnow()
                tracer.end(span_id, status="failed", attempts=outcome.attempts, error=outcome.error)
                continue
            verdict = await self._review(state, step, meter, tracer, span_id)
            if verdict is None:
                tracer.end(span_id, status="failed", attempts=step.attempts, error=step.error)
                continue
            step.critic = verdict
            if verdict.decision == "approve":
                step.status = StepStatus.SUCCEEDED
                step.error = None
                step.finished_at = utcnow()
                tracer.end(
                    span_id,
                    status="succeeded",
                    attempts=step.attempts,
                    critic_score=verdict.score,
                    critic_decision=verdict.decision,
                )
            elif verdict.decision == "escalate":
                escalations.append((step, verdict.feedback))
                tracer.end(
                    span_id,
                    status="escalated",
                    attempts=step.attempts,
                    critic_score=verdict.score,
                    critic_decision=verdict.decision,
                )
            else:
                replans.append((step, verdict.feedback))
                tracer.end(
                    span_id,
                    status="replan",
                    attempts=step.attempts,
                    critic_score=verdict.score,
                    critic_decision=verdict.decision,
                )
        persist(state)
        if budget_error is not None:
            raise budget_error
        if escalations:
            _escalate(state, escalations)
            return False
        if replans:
            await self._replan(state, replans, meter, tracer, persist)
        return deferred

    async def _review(self, state: RunState, step: StepState, meter: UsageMeter, tracer: Tracer, parent: str):
        del state
        span = tracer.start(f"critic:{step.definition.id}", SpanKind.CRITIC, parent_id=parent)
        try:
            verdict, response = await self.critic.review(step.definition, step.output)
            meter.add_tokens(response.prompt_tokens, response.completion_tokens)
        except BudgetExceededError:
            tracer.end(span, status="error")
            raise
        except LLMError as exc:
            tracer.end(span, status="error", error=str(exc))
            step.status = StepStatus.FAILED
            step.error = str(exc)
            step.finished_at = utcnow()
            return None
        tracer.end(
            span,
            status=verdict.decision,
            score=verdict.score,
            decision=verdict.decision,
            prompt_tokens=response.prompt_tokens,
            completion_tokens=response.completion_tokens,
        )
        return verdict

    async def _replan(
        self,
        state: RunState,
        replans: list[tuple[StepState, str]],
        meter: UsageMeter,
        tracer: Tracer,
        persist: Persist,
    ) -> None:
        feedback = "\n".join(f"{step.definition.id}: {reason}" for step, reason in replans)
        if state.usage.replans >= state.budget.max_replans:
            _escalate(state, replans, reason="critic requested a replan but the replan budget is exhausted")
            persist(state)
            return
        external_ok = {step_id for step_id, step in state.steps.items() if step.status == StepStatus.SUCCEEDED}
        span = tracer.start("replan", SpanKind.PLAN, attributes={"feedback": feedback})
        try:
            result = await self.planner.revise_plan(state, feedback)
            meter.add_tokens(result.prompt_tokens, result.completion_tokens)
            validate_dag(result.steps, external_ok=external_ok)
            for step in result.steps:
                if step.id in state.steps:
                    raise PlanValidationError(f"replan reused step id '{step.id}'")
        except BudgetExceededError:
            tracer.end(span, status="error")
            raise
        except (PlanValidationError, LLMError) as exc:
            tracer.end(span, status="error", error=str(exc))
            for step, _reason in replans:
                step.error = f"replan failed: {exc}"
            raise
        state.usage.replans += 1
        replaced = {step.definition.id for step, _reason in replans}
        now = utcnow()
        for step, _reason in replans:
            step.status = StepStatus.SUPERSEDED
            step.finished_at = now
        for step in state.steps.values():
            if step.status == StepStatus.PENDING and depends_on_any(step, replaced, state.steps):
                step.status = StepStatus.SUPERSEDED
                step.error = "superseded by replan"
                step.finished_at = now
        _install(state, result.steps, external_ok=external_ok)
        state.rationale = result.rationale or state.rationale
        state.status = RunStatus.RUNNING
        tracer.end(
            span,
            status="ok",
            step_count=len(result.steps),
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
        )
        persist(state)


def _install(state: RunState, steps: list[WorkflowStep], *, external_ok: set[str]) -> None:
    validate_dag(steps, external_ok=external_ok)
    for step in steps:
        if step.id in state.steps and state.steps[step.id].status != StepStatus.SUPERSEDED:
            raise PlanValidationError(f"step id '{step.id}' already exists")
        state.steps[step.id] = StepState(definition=step)


def _mark_waiting(state: RunState, step: StepState) -> None:
    step.status = StepStatus.WAITING_APPROVAL
    if any(
        record.step_id == step.definition.id and record.status == ApprovalStatus.PENDING for record in state.approvals
    ):
        return
    state.approvals.append(
        ApprovalRecord(
            id=new_id("apr"),
            step_id=step.definition.id,
            status=ApprovalStatus.PENDING,
            created_at=utcnow(),
        )
    )


def _escalate(
    state: RunState,
    items: list[tuple[StepState, str]],
    *,
    reason: str | None = None,
) -> None:
    messages = []
    for step, feedback in items:
        step.error = feedback or "critic escalated"
        messages.append(f"{step.definition.id}: {step.error}")
    _fail_run(
        state,
        reason or "; ".join(messages) or "critic escalated",
        status=RunStatus.ESCALATED,
    )


def _fail_run(state: RunState, message: str, *, status: RunStatus = RunStatus.FAILED) -> None:
    now = utcnow()
    for step in state.steps.values():
        if step.status == StepStatus.RUNNING:
            step.status = StepStatus.FAILED
            step.error = step.error or message
            step.finished_at = step.finished_at or now
        elif step.status in {StepStatus.PENDING, StepStatus.WAITING_APPROVAL}:
            step.status = StepStatus.SKIPPED
            step.error = step.error or message
            step.finished_at = step.finished_at or now
    for approval in state.approvals:
        if approval.status == ApprovalStatus.PENDING:
            approval.status = ApprovalStatus.REJECTED
            if not approval.comment:
                approval.comment = "cancelled because the run stopped"
            approval.resolved_at = now
    # Steps that asked for a replan or escalation are still RUNNING until fail_run.
    # Escalated steps should read as failed attempts, which matches the assignments above.
    state.status = status
    state.error = message


def _set_terminal_error(state: RunState) -> None:
    if state.status == RunStatus.FAILED and not state.error:
        failed = [
            f"{step.definition.id}: {step.error or 'failed'}"
            for step in state.steps.values()
            if step.status == StepStatus.FAILED
        ]
        state.error = "; ".join(failed) or "workflow failed"
    elif state.status == RunStatus.REJECTED and not state.error:
        state.error = "workflow rejected at a human checkpoint"
    elif state.status == RunStatus.SUCCEEDED:
        state.error = None


def _account_plan_tokens(meter: UsageMeter, exc: BaseException) -> None:
    prompt = getattr(exc, "prompt_tokens", 0) or 0
    completion = getattr(exc, "completion_tokens", 0) or 0
    if prompt or completion:
        try:
            meter.add_tokens(prompt, completion)
        except BudgetExceededError:
            return


# Imported at runtime by tests that want the approval helper without constructing a loop.
def open_pending_step_ids(state: RunState) -> list[str]:
    return [record.step_id for record in pending_approvals(state)]
