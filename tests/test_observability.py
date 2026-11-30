"""Trace JSON and the Mermaid execution graph."""

import pytest

from agentic_runtime.models import Plan, WorkflowStep
from agentic_runtime.observability.tracing import render_execution_graph


@pytest.mark.asyncio
async def test_trace_records_tool_and_critic_spans(runtime) -> None:
    state = await runtime.start_plan(
        Plan(
            goal="add",
            steps=[
                WorkflowStep(
                    id="calc",
                    name="Add",
                    tool="calculator",
                    tool_args={"expression": "2+2"},
                    acceptance_criteria=["contains:result"],
                )
            ],
        )
    )
    assert state.status.value == "succeeded"
    kinds = {span.kind for span in state.trace.spans}
    assert {"run", "step", "tool", "critic"} <= kinds
    tool_span = next(span for span in state.trace.spans if span.kind == "tool")
    assert tool_span.attributes["tool"] == "calculator"
    assert tool_span.attributes["output"]["result"] == 4
    assert tool_span.latency_ms is not None
    critic = next(span for span in state.trace.spans if span.kind == "critic")
    assert critic.attributes["score"] == pytest.approx(0.92)
    graph = render_execution_graph(state)
    assert 'calc["Add (succeeded)"]' in graph
    assert "class calc succeeded;" in graph
