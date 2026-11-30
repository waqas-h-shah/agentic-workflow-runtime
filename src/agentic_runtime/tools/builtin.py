"""Safe built-in tools used by the example workflows.

None of these tools mutate an external system. ``http_fetch`` returns stub
payloads unless network access is explicitly enabled, and even then it refuses
hosts outside its allowlist. ``ticket_draft`` only renders a draft document.
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
import re
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel, ConfigDict, Field

from agentic_runtime.errors import PolicyDeniedError, ToolExecutionError
from agentic_runtime.models import RiskLevel
from agentic_runtime.tools.base import Tool, ToolContext, ToolRegistry

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_LINE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_ \-]{0,40})\s*[:=]\s*(.+?)\s*$")
_SEVERITIES = {"sev1", "sev2", "sev3", "sev4"}


class CalculatorInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expression: str = Field(min_length=1, max_length=200)
    variables: dict[str, float] = Field(default_factory=dict)


class Document(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str
    title: str
    text: str
    tags: list[str] = Field(default_factory=list)


class DocumentSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)


class StructuredExtractInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    fields: list[str] = Field(min_length=1, max_length=20)


class HTTPFetchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=8, max_length=500)
    method: str = "GET"


class TicketDraftInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=200)
    severity: str = Field(min_length=3, max_length=16)
    summary: str = Field(min_length=1, max_length=4000)
    evidence: list[Any] = Field(default_factory=list)
    requester: str = Field(default="workflow-runtime", max_length=120)


SAMPLE_DOCUMENTS: list[Document] = [
    Document(
        doc_id="rb-checkout-latency",
        title="Checkout API latency runbook",
        text=(
            "service: checkout-api\n"
            "severity: sev2\n"
            "error_rate: 0.08\n"
            "requests_per_sec: 1250\n"
            "mitigation: Roll back the payments deploy and scale checkout-api from 6 to 12 replicas.\n"
            "symptom: p95 latency above 800ms and elevated error rate on checkout-api.\n"
        ),
        tags=["incident", "latency", "checkout"],
    ),
    Document(
        doc_id="brief-checkout",
        title="Checkout latency research notes",
        text=(
            "audience: engineering leadership\n"
            "finding: checkout-api p95 regression started after the payments deploy.\n"
            "recommendation: roll back the payments deploy before the next peak window.\n"
            "confidence: high\n"
        ),
        tags=["research", "checkout", "latency"],
    ),
    Document(
        doc_id="billing-faq",
        title="Billing FAQ",
        text="Invoices are generated monthly. Contact finance for disputes.",
        tags=["billing"],
    ),
]

DEFAULT_HTTP_HOSTS = frozenset({"status.example.com", "docs.example.com"})
DEFAULT_STUBS: dict[str, Any] = {
    "https://status.example.com/api/incidents": {
        "service": "checkout-api",
        "status": "degraded",
        "region": "us-east-1",
        "error_rate": 0.08,
    },
    "https://docs.example.com/runbooks/checkout-latency": {
        "title": "Checkout API latency runbook",
        "owner": "payments-oncall",
    },
}


class CalculatorTool(Tool):
    """Evaluate arithmetic with an AST walker. Names, calls, and attributes are rejected."""

    name = "calculator"
    description = "Evaluate a numeric expression with optional variables. No functions or attributes."
    input_model = CalculatorInput
    risk = RiskLevel.READ
    timeout_s = 1.0
    rate_limit_per_minute = 120

    async def execute(self, arguments: BaseModel, context: ToolContext) -> Any:
        del context
        assert isinstance(arguments, CalculatorInput)
        try:
            tree = ast.parse(arguments.expression, mode="eval")
        except SyntaxError as exc:
            raise ToolExecutionError(f"invalid expression: {exc.msg}") from exc
        result = _eval_expr(tree, arguments.variables)
        if isinstance(result, float) and not math.isfinite(result):
            raise ToolExecutionError("result is not finite")
        if abs(result) > 10**12:
            raise ToolExecutionError("result exceeds allowed magnitude")
        return {"expression": arguments.expression, "result": result}


class DocumentSearchTool(Tool):
    """Keyword search over an in-memory corpus. The default corpus ships with the examples."""

    name = "document_search"
    description = "Search the local document corpus by keyword overlap and return the top matches."
    input_model = DocumentSearchInput
    risk = RiskLevel.READ
    timeout_s = 2.0
    rate_limit_per_minute = 60

    def __init__(self, documents: list[Document] | None = None):
        self.documents = list(documents if documents is not None else SAMPLE_DOCUMENTS)

    async def execute(self, arguments: BaseModel, context: ToolContext) -> Any:
        del context
        assert isinstance(arguments, DocumentSearchInput)
        terms = [term for term in re.findall(r"[a-z0-9]+", arguments.query.lower()) if len(term) >= 3]
        ranked: list[tuple[int, Document]] = []
        for document in self.documents:
            haystack = f"{document.title} {document.text} {' '.join(document.tags)}".lower()
            score = sum(haystack.count(term) for term in terms)
            if score > 0:
                ranked.append((score, document))
        ranked.sort(key=lambda item: (-item[0], item[1].doc_id))
        chosen = ranked[: arguments.top_k]
        documents = [
            {
                "doc_id": document.doc_id,
                "title": document.title,
                "text": document.text,
                "tags": document.tags,
                "score": score,
            }
            for score, document in chosen
        ]
        context_text = "\n\n".join(f"# {document.title}\n{document.text}" for _, document in chosen)
        if not context_text:
            context_text = "No matching documents."
        return {"query": arguments.query, "documents": documents, "context": context_text}


class StructuredExtractTool(Tool):
    """Pull requested fields from ``key: value`` lines or a JSON object. Missing fields are null."""

    name = "structured_extract"
    description = "Extract named fields from text using JSON or key/value lines."
    input_model = StructuredExtractInput
    risk = RiskLevel.READ
    timeout_s = 2.0
    rate_limit_per_minute = 60

    async def execute(self, arguments: BaseModel, context: ToolContext) -> Any:
        del context
        assert isinstance(arguments, StructuredExtractInput)
        found = _extract_fields(arguments.text)
        values: dict[str, Any] = {}
        missing: list[str] = []
        for field in arguments.fields:
            key = _normalize_key(field)
            if key in found:
                values[field] = found[key]
            else:
                values[field] = None
                missing.append(field)
        return {"values": values, "missing": missing}


class HTTPFetchTool(Tool):
    """Fetch a URL from the stub table, or from the network when that is explicitly enabled.

    Hosts outside ``allowed_hosts`` are denied before any I/O. Methods other than
    GET are rejected so this tool cannot post writes by accident.
    """

    name = "http_fetch"
    description = "Fetch JSON from an allowlisted host. Defaults to built-in stubs and does not use the network."
    input_model = HTTPFetchInput
    risk = RiskLevel.EXTERNAL
    timeout_s = 5.0
    rate_limit_per_minute = 30
    requires_approval = True

    def __init__(
        self,
        *,
        stubs: dict[str, Any] | None = None,
        allowed_hosts: set[str] | frozenset[str] | None = None,
        allow_network: bool = False,
    ):
        self.stubs = dict(DEFAULT_STUBS if stubs is None else stubs)
        self.allowed_hosts = set(DEFAULT_HTTP_HOSTS if allowed_hosts is None else allowed_hosts)
        self.allow_network = allow_network

    async def execute(self, arguments: BaseModel, context: ToolContext) -> Any:
        del context
        assert isinstance(arguments, HTTPFetchInput)
        method = arguments.method.upper()
        if method != "GET":
            raise ToolExecutionError("http_fetch only allows GET")
        parsed = urlparse(arguments.url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ToolExecutionError("URL must be absolute http(s)")
        if parsed.hostname not in self.allowed_hosts:
            raise PolicyDeniedError(f"host '{parsed.hostname}' is not allowlisted for http_fetch")
        if arguments.url in self.stubs:
            return {
                "url": arguments.url,
                "method": method,
                "status_code": 200,
                "body": self.stubs[arguments.url],
                "stub": True,
            }
        if not self.allow_network:
            return {
                "url": arguments.url,
                "method": method,
                "status_code": 404,
                "body": None,
                "stub": True,
            }
        return await self._network(arguments.url, method)

    async def _network(self, url: str, method: str) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=self.timeout_s) as client:
                response = await client.request(method, url)
        except httpx.HTTPError as exc:
            raise ToolExecutionError(f"http_fetch failed: {exc}", transient=True) from exc
        body: Any
        try:
            body = response.json()
        except ValueError:
            body = response.text[:10_000]
        return {
            "url": url,
            "method": method,
            "status_code": response.status_code,
            "body": body,
            "stub": False,
        }


class TicketDraftTool(Tool):
    """Render a deterministic draft ticket. Nothing is filed or sent."""

    name = "ticket_draft"
    description = "Render a structured incident or follow-up ticket draft without submitting it."
    input_model = TicketDraftInput
    risk = RiskLevel.WRITE
    timeout_s = 2.0
    rate_limit_per_minute = 30
    requires_approval = True

    async def execute(self, arguments: BaseModel, context: ToolContext) -> Any:
        assert isinstance(arguments, TicketDraftInput)
        severity = arguments.severity.lower()
        if severity not in _SEVERITIES:
            raise ToolExecutionError("severity must be one of sev1, sev2, sev3, sev4")
        evidence = [_stringify(item) for item in arguments.evidence]
        digest = hashlib.sha256(f"{arguments.title}|{severity}|{arguments.summary}".encode()).hexdigest()[:12]
        body = "\n".join(
            [
                f"# {arguments.title}",
                "",
                f"Severity: {severity}",
                f"Requester: {arguments.requester}",
                f"Run: {context.run_id}",
                "",
                arguments.summary,
                "",
                "## Evidence",
                *(f"- {line}" for line in evidence),
            ]
        )
        return {
            "ticket_id": f"DRAFT-{digest}",
            "title": arguments.title,
            "severity": severity,
            "summary": arguments.summary,
            "body": body,
            "status": "draft",
            "requester": arguments.requester,
        }


def build_default_registry(*, allow_network: bool = False) -> ToolRegistry:
    """Register the five built-in tools."""

    registry = ToolRegistry()
    registry.register(CalculatorTool())
    registry.register(DocumentSearchTool(SAMPLE_DOCUMENTS))
    registry.register(StructuredExtractTool())
    registry.register(HTTPFetchTool(allow_network=allow_network))
    registry.register(TicketDraftTool())
    return registry


def _eval_expr(node: ast.AST, variables: dict[str, float]) -> float | int:
    if isinstance(node, ast.Expression):
        return _eval_expr(node.body, variables)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ToolExecutionError("only numeric constants are allowed")
        if isinstance(node.value, int) and abs(node.value) > 10**12:
            raise ToolExecutionError("integer constant is too large")
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_expr(node.operand, variables)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.Name):
        if node.id not in variables:
            raise ToolExecutionError(f"unknown variable '{node.id}'")
        return variables[node.id]
    if isinstance(node, ast.BinOp):
        op = _BIN_OPS.get(type(node.op))
        if op is None:
            raise ToolExecutionError("operator is not allowed")
        if isinstance(node.op, ast.Pow):
            exponent = _eval_expr(node.right, variables)
            if abs(exponent) > 32:
                raise ToolExecutionError("exponent is too large")
            base = _eval_expr(node.left, variables)
            try:
                result = op(base, exponent)
            except ZeroDivisionError as exc:
                raise ToolExecutionError("division by zero") from exc
        else:
            left = _eval_expr(node.left, variables)
            right = _eval_expr(node.right, variables)
            try:
                result = op(left, right)
            except ZeroDivisionError as exc:
                raise ToolExecutionError("division by zero") from exc
        if isinstance(result, float) and not math.isfinite(result):
            raise ToolExecutionError("result is not finite")
        if isinstance(result, (int, float)) and abs(result) > 10**12:
            raise ToolExecutionError("result exceeds allowed magnitude")
        return result
    raise ToolExecutionError("expression contains unsupported syntax")


def _normalize_key(value: str) -> str:
    return re.sub(r"[\s\-]+", "_", value.strip().lower())


def _coerce_scalar(raw: str) -> Any:
    text = raw.strip().strip('"').strip("'")
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    if re.fullmatch(r"-?\d+\.\d+", text):
        return float(text)
    return text


def _extract_fields(text: str) -> dict[str, Any]:
    found: dict[str, Any] = {}
    stripped = text.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            payload = None
        if isinstance(payload, dict):
            for key, value in payload.items():
                found[_normalize_key(str(key))] = value
    for line in text.splitlines():
        match = _LINE.match(line)
        if match is None:
            continue
        found[_normalize_key(match.group(1))] = _coerce_scalar(match.group(2))
    return found


def _stringify(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, default=str)
