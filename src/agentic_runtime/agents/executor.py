"""Execute ready steps with timeouts, rate limits, and exponential backoff."""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from agentic_runtime.budget import UsageMeter
from agentic_runtime.errors import (
    BudgetExceededError,
    PolicyDeniedError,
    RefResolutionError,
    ToolExecutionError,
    ToolNotFoundError,
)
from agentic_runtime.models import RunState, ToolCallRecord, WorkflowStep, new_id, utcnow
from agentic_runtime.observability.tracing import SpanKind, Tracer
from agentic_runtime.refs import resolve_refs
from agentic_runtime.serialization import to_jsonable
from agentic_runtime.tools.base import ToolContext, ToolRegistry
from agentic_runtime.tools.policy import RateLimiter, ToolPolicy

logger = logging.getLogger(__name__)
Sleeper = Callable[[float], Awaitable[None]]


@dataclass(frozen=True)
class RetryPolicy:
    """Backoff after transient tool failures.

    The delay before retry ``n`` (1-based) is ``min(base * 2^(n-1), max_delay)``.
    ``jitter`` scales that delay by ``1 + U(0, jitter)``. Tests leave jitter at 0.
    """

    base_delay_s: float = 0.2
    max_delay_s: float = 30.0
    jitter: float = 0.0


@dataclass
class ExecutionOutcome:
    output: Any = None
    attempts: int = 0
    error: str | None = None
    failed: bool = False


@dataclass
class StepJob:
    step: WorkflowStep
    run_id: str
    goal: str
    scope: dict[str, Any]
    parent_span: str | None
    state: RunState
    meter: UsageMeter
    tracer: Tracer
    extra: dict[str, Any] = field(default_factory=dict)


class Executor:
    """Run a set of independent steps concurrently.

    The caller only passes steps whose dependencies have succeeded. Transient
    tool errors and timeouts are retried. Policy denials, bad arguments, and
    rate-limit rejections are not.
    """

    def __init__(
        self,
        registry: ToolRegistry,
        policy: ToolPolicy,
        *,
        retry: RetryPolicy | None = None,
        sleeper: Sleeper | None = None,
        max_parallel: int = 8,
        rate_limiter: RateLimiter | None = None,
    ):
        self.registry = registry
        self.policy = policy
        self.retry = retry or RetryPolicy()
        self.sleeper = sleeper or asyncio.sleep
        self.max_parallel = max(1, max_parallel)
        self.rate_limiter = rate_limiter or RateLimiter()
        self._rng = random.Random()

    async def execute_many(
        self,
        jobs: list[StepJob],
    ) -> dict[str, ExecutionOutcome | BaseException]:
        semaphore = asyncio.Semaphore(self.max_parallel)

        async def _one(job: StepJob) -> ExecutionOutcome:
            async with semaphore:
                return await self.execute_step(job)

        results = await asyncio.gather(*(_one(job) for job in jobs), return_exceptions=True)
        return {job.step.id: result for job, result in zip(jobs, results, strict=True)}

    async def execute_step(self, job: StepJob) -> ExecutionOutcome:
        step = job.step
        try:
            tool = self.registry.get(step.tool)
        except ToolNotFoundError as exc:
            self._record(job, step.tool, step.tool_args, error=str(exc), attempt=0, latency_ms=0)
            return ExecutionOutcome(failed=True, error=str(exc), attempts=0)

        try:
            arguments = resolve_refs(step.tool_args, job.scope)
        except RefResolutionError as exc:
            self._record(job, tool.name, step.tool_args, error=str(exc), attempt=1, latency_ms=0)
            return ExecutionOutcome(failed=True, error=str(exc), attempts=1)

        if not isinstance(arguments, dict):
            message = "tool arguments resolved to a non-object"
            self._record(job, tool.name, {"value": arguments}, error=message, attempt=1, latency_ms=0)
            return ExecutionOutcome(failed=True, error=message, attempts=1)

        try:
            self.policy.authorize(tool)
        except PolicyDeniedError as exc:
            self._record(job, tool.name, arguments, error=str(exc), attempt=1, latency_ms=0)
            return ExecutionOutcome(failed=True, error=str(exc), attempts=1)

        context = ToolContext(run_id=job.run_id, step_id=step.id, goal=job.goal)
        max_attempts = step.max_retries + 1
        attempts = 0
        while True:
            attempts += 1
            job.meter.reserve_tool_call()
            span_id = job.tracer.start(
                tool.name,
                SpanKind.TOOL,
                parent_id=job.parent_span,
                attributes={"attempt": attempts, "tool": tool.name},
            )
            started = time.perf_counter()
            try:
                self.rate_limiter.acquire(tool.name, tool.rate_limit_per_minute)
                output = await asyncio.wait_for(
                    tool(arguments, context),
                    timeout=tool.timeout_s,
                )
            except TimeoutError:
                error: Exception = ToolExecutionError(
                    f"{tool.name} timed out after {tool.timeout_s}s",
                    transient=True,
                )
            except ToolExecutionError as exc:
                error = exc
            except ValidationError as exc:
                error = ToolExecutionError(f"invalid tool arguments: {exc}")
            except BudgetExceededError:
                job.tracer.end(span_id, status="error", error="budget exceeded")
                raise
            except Exception as exc:
                logger.exception("tool %s failed unexpectedly", tool.name)
                error = ToolExecutionError(f"unexpected tool error: {exc}")
            else:
                latency_ms = (time.perf_counter() - started) * 1000
                jsonable = to_jsonable(output)
                self._record(
                    job,
                    tool.name,
                    arguments,
                    output=jsonable,
                    attempt=attempts,
                    latency_ms=latency_ms,
                )
                job.tracer.end(
                    span_id,
                    status="ok",
                    latency_ms=latency_ms,
                    input=to_jsonable(arguments),
                    output=jsonable,
                )
                return ExecutionOutcome(output=jsonable, attempts=attempts)

            latency_ms = (time.perf_counter() - started) * 1000
            message = str(error)
            transient = isinstance(error, ToolExecutionError) and error.transient
            self._record(
                job,
                tool.name,
                arguments,
                error=message,
                attempt=attempts,
                latency_ms=latency_ms,
            )
            job.tracer.end(span_id, status="error", error=message, attempt=attempts)
            if not transient or attempts >= max_attempts:
                return ExecutionOutcome(failed=True, error=message, attempts=attempts)
            delay = self._delay(attempts)
            logger.info(
                "retrying %s attempt %s in %.3fs (%s)",
                tool.name,
                attempts + 1,
                delay,
                message,
            )
            await self.sleeper(delay)

    def _delay(self, failed_attempts: int) -> float:
        growth = self.retry.base_delay_s * (2 ** (failed_attempts - 1))
        delay = min(growth, self.retry.max_delay_s)
        if self.retry.jitter > 0:
            delay *= 1 + self._rng.uniform(0, self.retry.jitter)
        return delay

    def _record(
        self,
        job: StepJob,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        output: Any = None,
        error: str | None = None,
        attempt: int,
        latency_ms: float,
    ) -> None:
        job.state.tool_calls.append(
            ToolCallRecord(
                id=new_id("call"),
                step_id=job.step.id,
                tool_name=tool_name,
                arguments=to_jsonable(arguments) if isinstance(arguments, dict) else {"value": arguments},
                output=output,
                error=error,
                latency_ms=latency_ms,
                attempt=attempt,
                created_at=utcnow(),
            )
        )
