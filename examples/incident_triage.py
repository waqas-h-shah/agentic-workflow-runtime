"""Run the incident-triage workflow and walk its human approval gates.

The status fetch and the ticket draft both pause. This script approves them
in-process so the example finishes offline. Use the CLI or the HTTP API when a
person should make the decision.

    python examples/incident_triage.py
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from agentic_runtime.catalog import FETCH_STATUS, incident_triage_plan
from agentic_runtime.models import RunStatus, pending_approvals
from agentic_runtime.observability.tracing import render_execution_graph
from agentic_runtime.runtime import WorkflowRuntime
from agentic_runtime.state.store import SQLiteCheckpointStore
from agentic_runtime.tools.builtin import build_default_registry


async def main() -> None:
    database = Path(__file__).resolve().parent / ".runtime" / "incident.db"
    store = SQLiteCheckpointStore(database)
    runtime = WorkflowRuntime(
        store=store,
        registry=build_default_registry(),
        llm=_mock_llm(),
    )
    state = await runtime.start_plan(incident_triage_plan())
    print(f"started {state.id} -> {state.status.value}")
    while state.status == RunStatus.WAITING_APPROVAL:
        step_id = pending_approvals(state)[0].step_id
        print(f"approval required: {step_id}")
        state = await runtime.resume(
            state.id,
            decision="approve",
            step_id=step_id,
            comment="approved in the incident-triage example",
        )
        print(f"resumed -> {state.status.value}")
    print(f"final: {state.status.value}")
    ticket = state.steps["draft_ticket"].output
    print(f"ticket: {ticket['ticket_id']} ({ticket['status']})")
    print(render_execution_graph(state))
    if state.status != RunStatus.SUCCEEDED:
        raise SystemExit(f"workflow ended {state.status.value}: {state.error}")
    if FETCH_STATUS not in state.steps:
        raise SystemExit("status fetch step missing")
    store.close()


def _mock_llm():
    from agentic_runtime.llm.mock import DeterministicMockLLM

    return DeterministicMockLLM()


if __name__ == "__main__":
    asyncio.run(main())
