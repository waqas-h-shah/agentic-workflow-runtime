"""Step, token, and tool-call budgets fail the run before more work starts."""

import json

import pytest

from agentic_runtime.llm.base import LLMResponse
from agentic_runtime.llm.mock import DeterministicMockLLM, ScriptedLLMProvider
from agentic_runtime.models import Budget, Plan, RunStatus, WorkflowStep
from agentic_runtime.runtime import WorkflowRuntime
from agentic_runtime.state.store import InMemoryCheckpointStore
from agentic_runtime.tools.builtin import build_default_registry


def _calc(step_id: str, *, depends_on: list[str] | None = None, expression: str = "1+1") -> WorkflowStep:
    return WorkflowStep(
        id=step_id,
        name=step_id,
        tool="calculator",
        tool_args={"expression": expression},
        depends_on=depends_on or [],
        acceptance_criteria=["contains:result"],
        max_retries=0,
    )


def _runtime(budget: Budget, llm=None) -> WorkflowRuntime:
    return WorkflowRuntime(
        store=InMemoryCheckpointStore(),
        registry=build_default_registry(),
        llm=llm or DeterministicMockLLM(),
        budget=budget,
    )


@pytest.mark.asyncio
async def test_step_budget_stops_a_chain_before_the_extra_step() -> None:
    runtime = _runtime(Budget(max_steps=2, max_tokens=10_000, max_tool_calls=10, max_replans=0))
    state = await runtime.start_plan(
        Plan(
            goal="three calculations",
            steps=[
                _calc("first", expression="1+1"),
                _calc("second", depends_on=["first"], expression="2+2"),
                _calc("third", depends_on=["second"], expression="3+3"),
            ],
        )
    )
    assert state.status == RunStatus.FAILED
    assert state.steps["first"].status.value == "succeeded"
    assert state.steps["second"].status.value == "succeeded"
    assert state.steps["third"].status.value == "skipped"
    assert state.usage.steps_executed == 2
    assert "step budget" in (state.error or "")


@pytest.mark.asyncio
async def test_token_budget_fails_during_planning() -> None:
    plan = {
        "rationale": "one addition",
        "steps": [
            {
                "id": "calculate",
                "name": "Calculate",
                "tool": "calculator",
                "tool_args": {"expression": "1+1"},
                "depends_on": [],
                "risk": "read",
                "acceptance_criteria": ["contains:result"],
            }
        ],
    }
    runtime = _runtime(
        Budget(max_steps=5, max_tokens=10, max_tool_calls=10, max_replans=0),
        ScriptedLLMProvider([LLMResponse(content=json.dumps(plan), prompt_tokens=40, completion_tokens=40)]),
    )
    state = await runtime.start_goal("calculate something")
    assert state.status == RunStatus.FAILED
    assert state.steps == {}
    assert state.usage.total_tokens == 80
    assert "token budget" in (state.error or "")


@pytest.mark.asyncio
async def test_tool_call_budget_is_reserved_before_invocation() -> None:
    runtime = _runtime(Budget(max_steps=5, max_tokens=10_000, max_tool_calls=0, max_replans=0))
    state = await runtime.start_plan(Plan(goal="one calculation", steps=[_calc("only")]))
    assert state.status == RunStatus.FAILED
    assert state.usage.tool_calls == 0
    assert state.steps["only"].status.value == "failed"
    assert "tool-call budget" in (state.error or "")
