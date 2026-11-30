"""Built-in tools, policy, rate limits, and JSON Schema."""

import pytest

from agentic_runtime.errors import PolicyDeniedError, RateLimitExceededError, ToolExecutionError
from agentic_runtime.models import RiskLevel
from agentic_runtime.tools.base import ToolContext
from agentic_runtime.tools.builtin import (
    SAMPLE_DOCUMENTS,
    CalculatorTool,
    DocumentSearchTool,
    HTTPFetchTool,
    StructuredExtractTool,
    TicketDraftTool,
    build_default_registry,
)
from agentic_runtime.tools.policy import RateLimiter, ToolPolicy

CONTEXT = ToolContext(run_id="run_test", step_id="step", goal="goal")


@pytest.mark.asyncio
async def test_calculator_evaluates_arithmetic_and_rejects_calls() -> None:
    tool = CalculatorTool()
    result = await tool.execute(
        tool.input_model.model_validate(
            {"expression": "requests * rate + 2", "variables": {"requests": 10, "rate": 0.5}}
        ),
        CONTEXT,
    )
    assert result["result"] == 7
    schema = tool.input_schema()
    assert "expression" in schema["properties"]
    for expression in ("__import__('os')", "value.attr", "2**100", "1/0"):
        with pytest.raises(ToolExecutionError):
            await tool.execute(tool.input_model.model_validate({"expression": expression}), CONTEXT)


@pytest.mark.asyncio
async def test_document_search_ranks_the_runbook_first() -> None:
    tool = DocumentSearchTool(SAMPLE_DOCUMENTS)
    result = await tool.execute(
        tool.input_model.model_validate({"query": "checkout latency runbook", "top_k": 2}),
        CONTEXT,
    )
    assert result["documents"][0]["doc_id"] == "rb-checkout-latency"
    assert "billing" not in result["context"].lower() or result["documents"][0]["doc_id"] != "billing-faq"
    extracted = await StructuredExtractTool().execute(
        StructuredExtractTool.input_model.model_validate(
            {
                "text": result["context"],
                "fields": ["severity", "error_rate", "requests_per_sec", "mitigation"],
            }
        ),
        CONTEXT,
    )
    assert extracted["values"]["severity"] == "sev2"
    assert extracted["values"]["error_rate"] == 0.08
    assert extracted["values"]["requests_per_sec"] == 1250
    assert extracted["missing"] == []


@pytest.mark.asyncio
async def test_http_fetch_is_stubbed_and_host_allowlisted() -> None:
    tool = HTTPFetchTool(allow_network=False)
    stub = await tool.execute(
        tool.input_model.model_validate({"url": "https://status.example.com/api/incidents"}),
        CONTEXT,
    )
    assert stub["stub"] is True
    assert stub["body"]["status"] == "degraded"
    missing = await tool.execute(
        tool.input_model.model_validate({"url": "https://status.example.com/missing"}),
        CONTEXT,
    )
    assert missing["status_code"] == 404
    assert missing["stub"] is True
    # Host checks happen before any socket is opened, including when network is enabled.
    networked = HTTPFetchTool(allow_network=True)
    with pytest.raises(PolicyDeniedError, match="not allowlisted"):
        await networked.execute(
            networked.input_model.model_validate({"url": "https://denied.invalid/secret"}),
            CONTEXT,
        )
    with pytest.raises(ToolExecutionError, match="GET"):
        await tool.execute(
            tool.input_model.model_validate({"url": "https://status.example.com/api/incidents", "method": "POST"}),
            CONTEXT,
        )


@pytest.mark.asyncio
async def test_ticket_draft_is_deterministic_and_unsent() -> None:
    tool = TicketDraftTool()
    payload = {
        "title": "checkout-api elevated latency",
        "severity": "sev2",
        "summary": "Roll back the payments deploy.",
        "evidence": [{"status": "degraded"}, 30000],
    }
    first = await tool.execute(tool.input_model.model_validate(payload), CONTEXT)
    second = await tool.execute(tool.input_model.model_validate(payload), CONTEXT)
    assert first["ticket_id"] == second["ticket_id"]
    assert first["ticket_id"].startswith("DRAFT-")
    assert first["status"] == "draft"
    assert "degraded" in first["body"]


def test_policy_allowlist_denylist_and_risk_ceiling() -> None:
    registry = build_default_registry()
    calculator = registry.get("calculator")
    http_tool = registry.get("http_fetch")
    ToolPolicy(allowlist={"calculator"}).authorize(calculator)
    with pytest.raises(PolicyDeniedError, match="allowlist"):
        ToolPolicy(allowlist={"calculator"}).authorize(http_tool)
    with pytest.raises(PolicyDeniedError, match="denied"):
        ToolPolicy(denylist={"calculator"}).authorize(calculator)
    with pytest.raises(PolicyDeniedError, match="ceiling"):
        ToolPolicy(max_risk=RiskLevel.READ).authorize(http_tool)


def test_rate_limiter_sliding_window() -> None:
    now = {"value": 0.0}
    limiter = RateLimiter(clock=lambda: now["value"], window_s=60)
    limiter.acquire("calculator", 1)
    with pytest.raises(RateLimitExceededError):
        limiter.acquire("calculator", 1)
    now["value"] = 60.0
    limiter.acquire("calculator", 1)


def test_registry_descriptors_include_json_schema() -> None:
    descriptors = {item["name"]: item for item in build_default_registry().descriptors()}
    assert set(descriptors) == {
        "calculator",
        "document_search",
        "structured_extract",
        "http_fetch",
        "ticket_draft",
    }
    assert descriptors["http_fetch"]["risk"] == "external"
    assert descriptors["ticket_draft"]["requires_approval"] is True
    assert "query" in descriptors["document_search"]["input_schema"]["properties"]
