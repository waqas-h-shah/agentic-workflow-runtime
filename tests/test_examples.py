"""The packaged example workflows complete offline, including their approval gates."""

import pytest

from agentic_runtime.catalog import incident_triage_plan, research_and_draft_plan
from agentic_runtime.models import RunStatus


@pytest.mark.asyncio
async def test_incident_triage_example(runtime) -> None:
    runtime.auto_approve = True
    state = await runtime.start_plan(incident_triage_plan())
    assert state.status == RunStatus.SUCCEEDED
    assert state.steps["impact_calc"].output["result"] == pytest.approx(30_000)
    assert state.steps["fetch_status"].output["body"]["service"] == "checkout-api"
    ticket = state.steps["draft_ticket"].output
    assert ticket["status"] == "draft"
    assert ticket["severity"] == "sev2"
    assert "Roll back" in ticket["summary"]
    assert len(state.approvals) == 2


@pytest.mark.asyncio
async def test_research_and_draft_example(runtime) -> None:
    runtime.auto_approve = True
    state = await runtime.start_plan(research_and_draft_plan())
    assert state.status == RunStatus.SUCCEEDED
    brief = state.steps["draft_brief"].output
    assert brief["status"] == "draft"
    assert "roll back" in brief["summary"]
    assert state.approvals[0].comment == "auto-approved"
