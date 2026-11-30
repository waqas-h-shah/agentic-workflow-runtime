"""Research the local corpus and pause before the brief is drafted.

python examples/research_and_draft.py
"""

from __future__ import annotations

import asyncio
from pathlib import Path

from agentic_runtime.catalog import research_and_draft_plan
from agentic_runtime.llm.mock import DeterministicMockLLM
from agentic_runtime.models import RunStatus, pending_approvals
from agentic_runtime.observability.tracing import render_execution_graph
from agentic_runtime.runtime import WorkflowRuntime
from agentic_runtime.state.store import SQLiteCheckpointStore
from agentic_runtime.tools.builtin import build_default_registry


async def main() -> None:
    database = Path(__file__).resolve().parent / ".runtime" / "research.db"
    store = SQLiteCheckpointStore(database)
    runtime = WorkflowRuntime(
        store=store,
        registry=build_default_registry(),
        llm=DeterministicMockLLM(),
    )
    state = await runtime.start_plan(research_and_draft_plan())
    print(f"started {state.id} -> {state.status.value}")
    while state.status == RunStatus.WAITING_APPROVAL:
        step_id = pending_approvals(state)[0].step_id
        print(f"approval required before write: {step_id}")
        state = await runtime.resume(
            state.id,
            decision="approve",
            step_id=step_id,
            comment="approved in the research-and-draft example",
        )
    brief = state.steps["draft_brief"].output
    print(f"final: {state.status.value}")
    print(f"brief: {brief['ticket_id']}")
    print(brief["summary"])
    print(render_execution_graph(state))
    if state.status != RunStatus.SUCCEEDED:
        raise SystemExit(f"workflow ended {state.status.value}: {state.error}")
    store.close()


if __name__ == "__main__":
    asyncio.run(main())
