"""Prebuilt workflows that demonstrate planning, parallelism, and approval gates."""

from __future__ import annotations

from agentic_runtime.models import Plan, RiskLevel, WorkflowStep

SEARCH_RUNBOOKS = "search_runbooks"
FETCH_STATUS = "fetch_status"
EXTRACT_SEVERITY = "extract_severity"
IMPACT_CALC = "impact_calc"
DRAFT_TICKET = "draft_ticket"

SEARCH_SOURCES = "search_sources"
EXTRACT_FINDINGS = "extract_findings"
DRAFT_BRIEF = "draft_brief"


def incident_triage_plan(goal: str | None = None) -> Plan:
    """Triage a checkout-api latency incident and stop before filing the ticket.

    ``search_runbooks`` and the gated ``fetch_status`` step share no dependency,
    so the scheduler can run the search while the status fetch waits for a human.
    The ticket draft is a second write gate and consumes both branches.
    """

    return Plan(
        goal=goal or "Triage the checkout API latency incident and draft a ticket",
        rationale=(
            "Search the runbook, confirm the status page, extract severity, "
            "estimate impact, and draft a ticket for approval."
        ),
        steps=[
            WorkflowStep(
                id=SEARCH_RUNBOOKS,
                name="Search runbooks",
                description="Find the checkout latency runbook in the local corpus.",
                tool="document_search",
                tool_args={"query": "checkout latency runbook", "top_k": 2},
                risk=RiskLevel.READ,
                acceptance_criteria=["contains:documents"],
            ),
            WorkflowStep(
                id=FETCH_STATUS,
                name="Fetch status page",
                description="Read the public status stub for the checkout API.",
                tool="http_fetch",
                tool_args={"url": "https://status.example.com/api/incidents", "method": "GET"},
                risk=RiskLevel.EXTERNAL,
                requires_approval=True,
                acceptance_criteria=["contains:status_code"],
            ),
            WorkflowStep(
                id=EXTRACT_SEVERITY,
                name="Extract severity",
                description="Pull service, severity, and impact inputs from the runbook.",
                tool="structured_extract",
                tool_args={
                    "text": {"$ref": "steps.search_runbooks.output.context"},
                    "fields": [
                        "service",
                        "severity",
                        "error_rate",
                        "requests_per_sec",
                        "mitigation",
                    ],
                },
                depends_on=[SEARCH_RUNBOOKS],
                risk=RiskLevel.READ,
                acceptance_criteria=["contains:values"],
            ),
            WorkflowStep(
                id=IMPACT_CALC,
                name="Estimate user impact",
                description="Estimate affected requests over a five-minute window.",
                tool="calculator",
                tool_args={
                    "expression": "requests_per_sec * error_rate * window_sec",
                    "variables": {
                        "requests_per_sec": {"$ref": "steps.extract_severity.output.values.requests_per_sec"},
                        "error_rate": {"$ref": "steps.extract_severity.output.values.error_rate"},
                        "window_sec": 300,
                    },
                },
                depends_on=[EXTRACT_SEVERITY],
                risk=RiskLevel.READ,
                acceptance_criteria=["contains:result"],
            ),
            WorkflowStep(
                id=DRAFT_TICKET,
                name="Draft incident ticket",
                description="Render a ticket draft for a human to approve before it could be filed.",
                tool="ticket_draft",
                tool_args={
                    "title": "checkout-api elevated latency",
                    "severity": {"$ref": "steps.extract_severity.output.values.severity"},
                    "summary": {"$ref": "steps.extract_severity.output.values.mitigation"},
                    "evidence": [
                        {"$ref": "steps.search_runbooks.output.context"},
                        {"$ref": "steps.fetch_status.output.body"},
                        {"$ref": "steps.impact_calc.output.result"},
                    ],
                },
                depends_on=[EXTRACT_SEVERITY, FETCH_STATUS, IMPACT_CALC],
                risk=RiskLevel.WRITE,
                requires_approval=True,
                acceptance_criteria=["contains:draft"],
            ),
        ],
    )


def research_and_draft_plan(goal: str | None = None) -> Plan:
    """Research the local corpus and pause on the write that drafts the brief."""

    return Plan(
        goal=goal or "Research checkout latency and draft an executive brief",
        rationale="Search notes, extract the recommendation, and draft a brief for approval.",
        steps=[
            WorkflowStep(
                id=SEARCH_SOURCES,
                name="Search research notes",
                description="Find local research notes about checkout latency.",
                tool="document_search",
                tool_args={"query": "checkout latency research recommendation", "top_k": 2},
                risk=RiskLevel.READ,
                acceptance_criteria=["contains:documents"],
            ),
            WorkflowStep(
                id=EXTRACT_FINDINGS,
                name="Extract findings",
                description="Pull the finding and recommendation out of the notes.",
                tool="structured_extract",
                tool_args={
                    "text": {"$ref": "steps.search_sources.output.context"},
                    "fields": ["finding", "recommendation", "confidence", "audience"],
                },
                depends_on=[SEARCH_SOURCES],
                risk=RiskLevel.READ,
                acceptance_criteria=["contains:values"],
            ),
            WorkflowStep(
                id=DRAFT_BRIEF,
                name="Draft executive brief",
                description="Draft a follow-up ticket that summarizes the research. Do not send it.",
                tool="ticket_draft",
                tool_args={
                    "title": "Checkout latency executive brief",
                    "severity": "sev3",
                    "summary": {"$ref": "steps.extract_findings.output.values.recommendation"},
                    "evidence": [
                        {"$ref": "steps.extract_findings.output.values.finding"},
                    ],
                },
                depends_on=[EXTRACT_FINDINGS],
                risk=RiskLevel.WRITE,
                requires_approval=True,
                acceptance_criteria=["contains:draft"],
            ),
        ],
    )


def generic_plan(goal: str) -> Plan:
    """Fallback DAG for goals that do not match a built-in workflow."""

    return Plan(
        goal=goal,
        rationale="Search the local corpus and extract a summary field.",
        steps=[
            WorkflowStep(
                id="search_docs",
                name="Search documents",
                description="Search the local corpus for the user goal.",
                tool="document_search",
                tool_args={"query": goal[:200], "top_k": 3},
                risk=RiskLevel.READ,
                acceptance_criteria=["contains:documents"],
            ),
            WorkflowStep(
                id="extract_fields",
                name="Extract fields",
                description="Extract a summary field from the search context.",
                tool="structured_extract",
                tool_args={
                    "text": {"$ref": "steps.search_docs.output.context"},
                    "fields": ["summary"],
                },
                depends_on=["search_docs"],
                risk=RiskLevel.READ,
                acceptance_criteria=["contains:values"],
            ),
        ],
    )


WORKFLOWS = {
    "incident-triage": incident_triage_plan,
    "research-and-draft": research_and_draft_plan,
}
