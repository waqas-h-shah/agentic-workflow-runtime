"""FastAPI control plane, exercised in-process with the offline mock."""

import pytest
from fastapi.testclient import TestClient

from agentic_runtime.api.app import create_app
from agentic_runtime.catalog import DRAFT_TICKET, EXTRACT_SEVERITY, FETCH_STATUS, IMPACT_CALC, SEARCH_RUNBOOKS
from agentic_runtime.models import Plan, RiskLevel, WorkflowStep


@pytest.fixture
def client(runtime) -> TestClient:
    return TestClient(create_app(runtime))


def test_health_and_tool_catalog(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    tools = client.get("/tools")
    assert tools.status_code == 200
    names = {item["name"] for item in tools.json()["tools"]}
    assert "calculator" in names
    calculator = next(item for item in tools.json()["tools"] if item["name"] == "calculator")
    assert "expression" in calculator["input_schema"]["properties"]


def test_incident_run_pauses_and_approves_through_both_gates(client: TestClient) -> None:
    created = client.post("/runs", json={"goal": "Triage the checkout API incident and draft a ticket"})
    assert created.status_code == 201
    body = created.json()
    assert body["status"] == "waiting_approval"
    by_id = {step["id"]: step for step in body["steps"]}
    assert by_id[SEARCH_RUNBOOKS]["status"] == "succeeded"
    assert by_id[EXTRACT_SEVERITY]["status"] == "succeeded"
    assert by_id[IMPACT_CALC]["status"] == "succeeded"
    assert by_id[IMPACT_CALC]["output"]["result"] == pytest.approx(30_000)
    assert by_id[FETCH_STATUS]["status"] == "waiting_approval"
    assert by_id[DRAFT_TICKET]["status"] == "pending"
    assert body["pending_approvals"][0]["step_id"] == FETCH_STATUS
    assert "fetch_status -->" in body["mermaid"] or "fetch_status" in body["mermaid"]
    assert body["trace"]["spans"]

    run_id = body["run_id"]
    fetched = client.get(f"/runs/{run_id}")
    assert fetched.status_code == 200
    assert fetched.json()["status"] == "waiting_approval"

    approved_fetch = client.post(f"/runs/{run_id}/approve", json={"comment": "status page is fine"})
    assert approved_fetch.status_code == 200
    after_fetch = approved_fetch.json()
    assert after_fetch["status"] == "waiting_approval"
    draft = next(step for step in after_fetch["steps"] if step["id"] == DRAFT_TICKET)
    assert draft["status"] == "waiting_approval"
    status_step = next(step for step in after_fetch["steps"] if step["id"] == FETCH_STATUS)
    assert status_step["output"]["body"]["status"] == "degraded"

    approved_draft = client.post(
        f"/runs/{run_id}/approve",
        json={"step_id": DRAFT_TICKET, "comment": "file the draft"},
    )
    assert approved_draft.status_code == 200
    finished = approved_draft.json()
    assert finished["status"] == "succeeded"
    ticket = next(step for step in finished["steps"] if step["id"] == DRAFT_TICKET)
    assert ticket["output"]["status"] == "draft"
    assert ticket["output"]["severity"] == "sev2"
    assert finished["pending_approvals"] == []
    comments = {item["step_id"]: item["comment"] for item in finished["approvals"]}
    assert comments[FETCH_STATUS] == "status page is fine"
    assert comments[DRAFT_TICKET] == "file the draft"

    listed = client.get("/runs")
    assert listed.status_code == 200
    assert listed.json()[0]["run_id"] == run_id


def test_reject_and_missing_run(client: TestClient) -> None:
    created = client.post(
        "/runs",
        json={
            "goal": "Draft only",
            "plan": {
                "goal": "Draft only",
                "rationale": "Single write gate.",
                "steps": [
                    {
                        "id": "draft",
                        "name": "Draft",
                        "tool": "ticket_draft",
                        "tool_args": {
                            "title": "Example",
                            "severity": "sev4",
                            "summary": "Needs a human.",
                        },
                        "depends_on": [],
                        "risk": "write",
                        "requires_approval": True,
                        "acceptance_criteria": ["contains:draft"],
                    }
                ],
            },
        },
    )
    assert created.status_code == 201
    run_id = created.json()["run_id"]
    assert created.json()["status"] == "waiting_approval"
    rejected = client.post(f"/runs/{run_id}/reject", json={"comment": "not now"})
    assert rejected.status_code == 200
    assert rejected.json()["status"] == "rejected"

    missing = client.get("/runs/run_missing")
    assert missing.status_code == 404
    conflict = client.post(f"/runs/{run_id}/approve", json={})
    assert conflict.status_code == 409


def test_invalid_plan_is_rejected_before_a_run_is_stored(client: TestClient) -> None:
    response = client.post(
        "/runs",
        json={
            "goal": "cycle",
            "plan": Plan(
                goal="cycle",
                steps=[
                    WorkflowStep(
                        id="a",
                        name="A",
                        tool="calculator",
                        tool_args={"expression": "1+1"},
                        depends_on=["b"],
                    ),
                    WorkflowStep(
                        id="b",
                        name="B",
                        tool="calculator",
                        tool_args={"expression": "1+1"},
                        depends_on=["a"],
                        risk=RiskLevel.READ,
                    ),
                ],
            ).model_dump(mode="json"),
        },
    )
    assert response.status_code == 400
    assert "cycle" in response.json()["detail"]
    assert client.get("/runs").json() == []
