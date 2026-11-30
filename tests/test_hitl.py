"""Human gates pause a run and survive a new store connection."""

import pytest

from agentic_runtime.llm.mock import DeterministicMockLLM
from agentic_runtime.models import (
    Plan,
    RiskLevel,
    RunStatus,
    StepState,
    StepStatus,
    WorkflowStep,
    new_run,
)
from agentic_runtime.observability.tracing import Tracer
from agentic_runtime.runtime import WorkflowRuntime
from agentic_runtime.state.store import SQLiteCheckpointStore
from agentic_runtime.tools.builtin import build_default_registry


def _plan() -> Plan:
    return Plan(
        goal="Calculate, then ask before drafting a ticket",
        rationale="The write step is the human gate.",
        steps=[
            WorkflowStep(
                id="calc",
                name="Calculate",
                tool="calculator",
                tool_args={"expression": "1+1"},
                acceptance_criteria=["contains:result"],
            ),
            WorkflowStep(
                id="file_ticket",
                name="Draft ticket",
                tool="ticket_draft",
                tool_args={
                    "title": "Example",
                    "severity": "sev3",
                    "summary": "Ready to file after review.",
                },
                depends_on=["calc"],
                risk=RiskLevel.WRITE,
                requires_approval=True,
                acceptance_criteria=["contains:draft"],
            ),
            WorkflowStep(
                id="after",
                name="After ticket",
                tool="calculator",
                tool_args={"expression": "3+3"},
                depends_on=["file_ticket"],
                acceptance_criteria=["contains:result"],
            ),
        ],
    )


def _runtime(path) -> tuple[SQLiteCheckpointStore, WorkflowRuntime]:
    store = SQLiteCheckpointStore(path)
    runtime = WorkflowRuntime(
        store=store,
        registry=build_default_registry(),
        llm=DeterministicMockLLM(),
    )
    return store, runtime


@pytest.mark.asyncio
async def test_approval_resumes_across_a_reopened_store(tmp_path) -> None:
    path = tmp_path / "hitl.db"
    store, runtime = _runtime(path)
    paused = await runtime.start_plan(_plan())
    assert paused.status == RunStatus.WAITING_APPROVAL
    assert paused.steps["calc"].status == StepStatus.SUCCEEDED
    assert paused.steps["calc"].output["result"] == 2
    assert paused.steps["file_ticket"].status == StepStatus.WAITING_APPROVAL
    assert paused.steps["after"].status == StepStatus.PENDING
    store.close()

    reopened, restarted = _runtime(path)
    loaded = restarted.get(paused.id)
    assert loaded.status == RunStatus.WAITING_APPROVAL
    assert loaded.steps["file_ticket"].status == StepStatus.WAITING_APPROVAL
    resumed = await restarted.resume(
        paused.id,
        decision="approve",
        comment="ship the draft",
    )
    assert resumed.status == RunStatus.SUCCEEDED
    assert resumed.steps["file_ticket"].output["status"] == "draft"
    assert resumed.steps["after"].output["result"] == 6
    approved = next(record for record in resumed.approvals if record.step_id == "file_ticket")
    assert approved.status.value == "approved"
    assert approved.comment == "ship the draft"
    reopened.close()


@pytest.mark.asyncio
async def test_rejection_skips_dependents(tmp_path) -> None:
    store, runtime = _runtime(tmp_path / "reject.db")
    paused = await runtime.start_plan(_plan())
    rejected = await runtime.resume(paused.id, decision="reject", comment="do not file")
    assert rejected.status == RunStatus.REJECTED
    assert rejected.steps["file_ticket"].status == StepStatus.REJECTED
    assert rejected.steps["after"].status == StepStatus.SKIPPED
    assert rejected.steps["calc"].status == StepStatus.SUCCEEDED
    store.close()


@pytest.mark.asyncio
async def test_recover_retries_a_step_left_running(tmp_path) -> None:
    store, runtime = _runtime(tmp_path / "recover.db")
    state = new_run("recover the product", status=RunStatus.RUNNING)
    state.steps["calc"] = StepState(
        definition=WorkflowStep(
            id="calc",
            name="Calculate",
            tool="calculator",
            tool_args={"expression": "6*7"},
            acceptance_criteria=["contains:result"],
        ),
        status=StepStatus.RUNNING,
    )
    Tracer(state.trace).start("orphan", "step")
    store.save(state)

    recovered = await runtime.recover(state.id)
    assert recovered.status == RunStatus.SUCCEEDED
    assert recovered.steps["calc"].output["result"] == 42
    orphan = next(span for span in recovered.trace.spans if span.name == "orphan")
    assert orphan.status == "interrupted"
    assert orphan.end_time is not None
    store.close()
