"""Critic replans replace the failed tail. An exhausted replan budget escalates."""

import pytest
from pydantic import BaseModel, ConfigDict

from agentic_runtime.llm.mock import ScriptedLLMProvider
from agentic_runtime.models import Budget, Plan, RunStatus, StepStatus, WorkflowStep
from agentic_runtime.runtime import WorkflowRuntime
from agentic_runtime.state.store import InMemoryCheckpointStore
from agentic_runtime.tools.base import Tool, ToolContext, ToolRegistry
from agentic_runtime.tools.builtin import CalculatorTool
from agentic_runtime.tools.policy import ToolPolicy


class _EchoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    force_replan: bool = False


class _Echo(Tool):
    name = "echo"
    description = "Return the supplied flag so a scripted critic can reject it."
    input_model = _EchoInput
    timeout_s = 1
    rate_limit_per_minute = 20

    async def execute(self, arguments: BaseModel, context: ToolContext):
        del context
        assert isinstance(arguments, _EchoInput)
        return {"force_replan": arguments.force_replan, "note": "insufficient"}


def _registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(_Echo())
    registry.register(CalculatorTool())
    return registry


def _runtime(responses: list, *, max_replans: int) -> WorkflowRuntime:
    return WorkflowRuntime(
        store=InMemoryCheckpointStore(),
        registry=_registry(),
        llm=ScriptedLLMProvider(responses),
        policy=ToolPolicy(),
        budget=Budget(max_steps=10, max_tokens=10_000, max_tool_calls=10, max_replans=max_replans),
    )


def _initial_plan() -> Plan:
    return Plan(
        goal="Assess and follow up",
        rationale="The first pass is expected to fail review.",
        steps=[
            WorkflowStep(
                id="assess",
                name="Assess",
                tool="echo",
                tool_args={"force_replan": True},
                max_retries=0,
            ),
            WorkflowStep(
                id="follow",
                name="Follow",
                tool="calculator",
                tool_args={"expression": "1+1"},
                depends_on=["assess"],
            ),
        ],
    )


@pytest.mark.asyncio
async def test_critic_replan_replaces_the_tail_and_then_approves() -> None:
    runtime = _runtime(
        [
            {
                "decision": "replan",
                "score": 0.2,
                "reasons": ["acceptance criteria missed"],
                "feedback": "The assessment was not usable. Compute a replacement value.",
            },
            {
                "rationale": "Replace the rejected assessment with a calculation.",
                "steps": [
                    {
                        "id": "compute_fix",
                        "name": "Compute fix",
                        "description": "Known value after replan.",
                        "tool": "calculator",
                        "tool_args": {"expression": "2+2"},
                        "depends_on": [],
                        "risk": "read",
                        "acceptance_criteria": ["contains:result"],
                        "max_retries": 0,
                    }
                ],
            },
            {
                "decision": "approve",
                "score": 0.95,
                "reasons": ["result present"],
                "feedback": "accepted",
            },
        ],
        max_replans=2,
    )
    state = await runtime.start_plan(_initial_plan())
    assert state.status == RunStatus.SUCCEEDED
    assert state.usage.replans == 1
    assert state.steps["assess"].status == StepStatus.SUPERSEDED
    assert state.steps["assess"].critic is not None
    assert state.steps["assess"].critic.decision == "replan"
    assert state.steps["follow"].status == StepStatus.SUPERSEDED
    assert state.steps["compute_fix"].status == StepStatus.SUCCEEDED
    assert state.steps["compute_fix"].output["result"] == 4
    decisions = [span.attributes.get("decision") for span in state.trace.spans if span.kind == "critic"]
    assert decisions == ["replan", "approve"]


@pytest.mark.asyncio
async def test_replan_budget_escalates_without_another_plan() -> None:
    llm = ScriptedLLMProvider(
        [
            {
                "decision": "replan",
                "score": 0.1,
                "reasons": ["still wrong"],
                "feedback": "try again",
            }
        ]
    )
    runtime = _runtime(llm._responses, max_replans=0)
    # The constructor copied the list. Share the provider so we can count calls.
    runtime.llm = llm
    runtime.loop.planner.llm = llm
    runtime.loop.critic.llm = llm
    state = await runtime.start_plan(_initial_plan())
    assert state.status == RunStatus.ESCALATED
    assert state.usage.replans == 0
    assert len(llm.calls) == 1
    assert "replan budget" in (state.error or "")
    assert state.steps["assess"].status == StepStatus.FAILED
    assert state.steps["follow"].status == StepStatus.SKIPPED


@pytest.mark.asyncio
async def test_explicit_escalate_stops_the_run() -> None:
    runtime = _runtime(
        [
            {
                "decision": "escalate",
                "score": 0.0,
                "reasons": ["unsafe to continue"],
                "feedback": "a person needs to take over",
            }
        ],
        max_replans=2,
    )
    state = await runtime.start_plan(_initial_plan())
    assert state.status == RunStatus.ESCALATED
    assert "take over" in (state.error or "")
    assert state.steps["follow"].status == StepStatus.SKIPPED
