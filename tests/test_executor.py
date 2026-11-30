"""Retry backoff and parallel scheduling."""

import asyncio
import time

import pytest
from pydantic import BaseModel, ConfigDict

from agentic_runtime.agents.executor import ExecutionOutcome, Executor, RetryPolicy, StepJob
from agentic_runtime.budget import UsageMeter
from agentic_runtime.errors import ToolExecutionError
from agentic_runtime.models import WorkflowStep, new_run
from agentic_runtime.observability.tracing import Tracer
from agentic_runtime.runtime import WorkflowRuntime
from agentic_runtime.tools.base import Tool, ToolContext, ToolRegistry
from agentic_runtime.tools.policy import ToolPolicy


class _Empty(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Named(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str


class _Flaky(Tool):
    name = "flaky"
    description = "Fails with a transient error a fixed number of times."
    input_model = _Empty
    timeout_s = 1
    rate_limit_per_minute = 30

    def __init__(self, *, failures: int, transient: bool = True):
        self.failures = failures
        self.transient = transient
        self.calls = 0

    async def execute(self, arguments: BaseModel, context: ToolContext):
        del arguments, context
        self.calls += 1
        if self.calls <= self.failures:
            raise ToolExecutionError("temporary outage", transient=self.transient)
        return {"ok": True}


class _Gate:
    def __init__(self, expected: int):
        self.expected = expected
        self.arrived = 0
        self.release = asyncio.Event()

    async def wait(self) -> None:
        self.arrived += 1
        if self.arrived >= self.expected:
            self.release.set()
        await asyncio.wait_for(self.release.wait(), timeout=1)


class _Barrier(Tool):
    name = "barrier"
    description = "Returns only after every concurrent caller has entered."
    input_model = _Named
    timeout_s = 1.5
    rate_limit_per_minute = 10

    def __init__(self, gate: _Gate):
        self.gate = gate

    async def execute(self, arguments: BaseModel, context: ToolContext):
        del context
        assert isinstance(arguments, _Named)
        await self.gate.wait()
        return {"ok": True, "name": arguments.name}


class _RecordingSleeper:
    def __init__(self) -> None:
        self.delays: list[float] = []

    async def __call__(self, delay: float) -> None:
        self.delays.append(delay)


def _job(tool_name: str, *, max_retries: int = 2, tool_args: dict | None = None) -> StepJob:
    state = new_run("retry")
    return StepJob(
        step=WorkflowStep(
            id="work",
            name="Work",
            tool=tool_name,
            tool_args=tool_args or {},
            max_retries=max_retries,
            acceptance_criteria=["contains:ok"],
        ),
        run_id=state.id,
        goal=state.goal,
        scope={"goal": state.goal, "steps": {}},
        parent_span=None,
        state=state,
        meter=UsageMeter(state.budget, state.usage),
        tracer=Tracer(state.trace),
    )


@pytest.mark.asyncio
async def test_transient_failures_use_exponential_backoff_then_succeed() -> None:
    tool = _Flaky(failures=2)
    registry = ToolRegistry()
    registry.register(tool)
    sleeper = _RecordingSleeper()
    executor = Executor(
        registry,
        ToolPolicy(),
        retry=RetryPolicy(base_delay_s=0.05, max_delay_s=1, jitter=0),
        sleeper=sleeper,
    )
    outcome = await executor.execute_step(_job("flaky", max_retries=2))
    assert isinstance(outcome, ExecutionOutcome)
    assert outcome.failed is False
    assert outcome.output == {"ok": True}
    assert outcome.attempts == 3
    assert tool.calls == 3
    assert sleeper.delays == [0.05, 0.1]


@pytest.mark.asyncio
async def test_backoff_stops_when_retries_are_exhausted() -> None:
    tool = _Flaky(failures=5)
    registry = ToolRegistry()
    registry.register(tool)
    sleeper = _RecordingSleeper()
    executor = Executor(
        registry,
        ToolPolicy(),
        retry=RetryPolicy(base_delay_s=0.01, max_delay_s=1, jitter=0),
        sleeper=sleeper,
    )
    outcome = await executor.execute_step(_job("flaky", max_retries=1))
    assert outcome.failed is True
    assert outcome.attempts == 2
    assert sleeper.delays == [0.01]
    assert "temporary" in (outcome.error or "")


@pytest.mark.asyncio
async def test_non_transient_errors_are_not_retried() -> None:
    tool = _Flaky(failures=1, transient=False)
    registry = ToolRegistry()
    registry.register(tool)
    sleeper = _RecordingSleeper()
    executor = Executor(
        registry,
        ToolPolicy(),
        retry=RetryPolicy(base_delay_s=0.2, jitter=0),
        sleeper=sleeper,
    )
    outcome = await executor.execute_step(_job("flaky", max_retries=3))
    assert outcome.failed is True
    assert outcome.attempts == 1
    assert sleeper.delays == []


@pytest.mark.asyncio
async def test_independent_steps_run_concurrently() -> None:
    gate = _Gate(2)
    registry = ToolRegistry()
    registry.register(_Barrier(gate))
    runtime = WorkflowRuntime(
        store=_memory_store(),
        registry=registry,
        llm=_mock(),
        max_parallel=4,
    )
    from agentic_runtime.models import Plan

    state = await runtime.start_plan(
        Plan(
            goal="run two branches",
            rationale="Prove the executor overlaps independent steps.",
            steps=[
                WorkflowStep(
                    id="alpha",
                    name="Alpha",
                    tool="barrier",
                    tool_args={"name": "alpha"},
                    acceptance_criteria=["contains:ok"],
                ),
                WorkflowStep(
                    id="beta",
                    name="Beta",
                    tool="barrier",
                    tool_args={"name": "beta"},
                    acceptance_criteria=["contains:ok"],
                ),
            ],
        )
    )
    assert state.status.value == "succeeded"
    assert gate.arrived == 2
    assert state.steps["alpha"].output["name"] == "alpha"
    assert state.steps["beta"].output["name"] == "beta"


@pytest.mark.asyncio
async def test_timeout_fails_a_slow_tool_without_extra_retries() -> None:
    class _Slow(Tool):
        name = "slow"
        description = "Sleeps longer than its timeout."
        input_model = _Empty
        timeout_s = 0.05
        rate_limit_per_minute = 10

        async def execute(self, arguments: BaseModel, context: ToolContext):
            del arguments, context
            await asyncio.sleep(2)
            return {"ok": True}

    registry = ToolRegistry()
    registry.register(_Slow())
    executor = Executor(registry, ToolPolicy(), retry=RetryPolicy(base_delay_s=0.01, jitter=0))
    started = time.perf_counter()
    outcome = await executor.execute_step(_job("slow", max_retries=0))
    elapsed = time.perf_counter() - started
    assert outcome.failed is True
    assert "timed out" in (outcome.error or "")
    assert elapsed < 1


def _memory_store():
    from agentic_runtime.state.store import InMemoryCheckpointStore

    return InMemoryCheckpointStore()


def _mock():
    from agentic_runtime.llm.mock import DeterministicMockLLM

    return DeterministicMockLLM()
