"""Run and step spans, plus a Mermaid rendering of the execution graph."""

from __future__ import annotations

import time
from typing import Any

from agentic_runtime.models import RunState, Span, Trace, utcnow
from agentic_runtime.serialization import to_jsonable


class SpanKind:
    RUN = "run"
    PLAN = "plan"
    STEP = "step"
    TOOL = "tool"
    CRITIC = "critic"
    APPROVAL = "approval"


class Tracer:
    """Append-only span writer over a run's :class:`Trace`.

    Latency uses ``perf_counter`` and is stored on the span when it ends.
    Spans that are still open after a crash are closed by :meth:`close_open`.
    """

    def __init__(self, trace: Trace):
        self.trace = trace
        self._started: dict[str, float] = {}

    def start(
        self,
        name: str,
        kind: str,
        *,
        parent_id: str | None = None,
        attributes: dict[str, Any] | None = None,
    ) -> str:
        span_id = f"span_{self.trace.next_id}"
        self.trace.next_id += 1
        self.trace.spans.append(
            Span(
                id=span_id,
                parent_id=parent_id,
                name=name,
                kind=kind,
                status="running",
                start_time=utcnow(),
                attributes=to_jsonable(attributes or {}),
            )
        )
        self._started[span_id] = time.perf_counter()
        return span_id

    def end(self, span_id: str, *, status: str = "ok", **attributes: Any) -> None:
        span = self._find(span_id)
        started = self._started.pop(span_id, None)
        span.end_time = utcnow()
        span.status = status
        if started is None:
            span.latency_ms = 0
            span.attributes["interrupted"] = True
        else:
            span.latency_ms = (time.perf_counter() - started) * 1000
        if attributes:
            span.attributes.update(to_jsonable(attributes))

    def close_open(self, *, status: str = "interrupted") -> None:
        for span in self.trace.spans:
            if span.end_time is None:
                self.end(span.id, status=status)

    def _find(self, span_id: str) -> Span:
        for span in self.trace.spans:
            if span.id == span_id:
                return span
        raise KeyError(span_id)


def render_execution_graph(state: RunState) -> str:
    """Render the step DAG and each step's status as a Mermaid flowchart."""

    lines = ["flowchart TD"]
    for step in state.steps.values():
        label = _escape(f"{step.definition.name} ({step.status.value})")
        lines.append(f'  {step.definition.id}["{label}"]')
    for step in state.steps.values():
        for dependency in step.definition.depends_on:
            lines.append(f"  {dependency} --> {step.definition.id}")
    lines.extend(
        [
            "  classDef succeeded fill:#d1fae5,stroke:#065f46,color:#064e3b;",
            "  classDef failed fill:#fee2e2,stroke:#991b1b,color:#7f1d1d;",
            "  classDef waiting_approval fill:#fef3c7,stroke:#92400e,color:#78350f;",
            "  classDef running fill:#dbeafe,stroke:#1e40af,color:#1e3a8a;",
            "  classDef pending fill:#f3f4f6,stroke:#374151,color:#111827;",
            "  classDef rejected fill:#ffe4e6,stroke:#9f1239,color:#881337;",
            "  classDef skipped fill:#e5e7eb,stroke:#6b7280,color:#374151;",
            "  classDef superseded fill:#ede9fe,stroke:#5b21b6,color:#4c1d95;",
        ]
    )
    for step in state.steps.values():
        lines.append(f"  class {step.definition.id} {step.status.value};")
    return "\n".join(lines)


def trace_document(state: RunState) -> dict[str, Any]:
    """JSON-ready trace, including latency, token attributes, and critic scores."""

    return state.trace.model_dump(mode="json")


def _escape(text: str) -> str:
    return text.replace('"', "'").replace("[", "(").replace("]", ")")
