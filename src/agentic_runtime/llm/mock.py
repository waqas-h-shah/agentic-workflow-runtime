"""Deterministic language-model providers for offline runs and tests."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from agentic_runtime.catalog import generic_plan, incident_triage_plan, research_and_draft_plan
from agentic_runtime.errors import LLMError
from agentic_runtime.llm.base import LLMMessage, LLMResponse
from agentic_runtime.models import Plan

Payload = str | dict[str, Any] | LLMResponse
Handler = Callable[[list[LLMMessage]], Payload]


class ScriptedLLMProvider:
    """Replay queued responses, or dispatch each call to ``handler``.

    Queue items are consumed in call order. Use a handler when several calls
    can run concurrently; a queue is only deterministic for a serial schedule.
    """

    def __init__(
        self,
        responses: list[Payload] | None = None,
        handler: Handler | None = None,
    ):
        self._responses = list(responses or [])
        self._handler = handler
        self.calls: list[list[LLMMessage]] = []

    async def complete(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.0,
    ) -> LLMResponse:
        del temperature
        self.calls.append(list(messages))
        if self._handler is not None:
            payload = self._handler(messages)
        else:
            if not self._responses:
                raise LLMError("scripted LLM provider has no responses left")
            payload = self._responses.pop(0)
        return _coerce(payload)


class DeterministicMockLLM:
    """Offline planner and critic with stable JSON and no network.

    Planning is keyword-routed to the built-in workflows. The critic approves
    outputs that satisfy ``contains:`` acceptance criteria and requests a
    replan when the output is empty or sets ``force_replan`` to true.
    """

    def __init__(self) -> None:
        self.calls: list[list[LLMMessage]] = []

    async def complete(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.0,
    ) -> LLMResponse:
        del temperature
        self.calls.append(list(messages))
        user = _last_user(messages)
        if "TASK: critic" in user:
            content = json.dumps(_critic_payload(user))
        elif "TASK: plan" in user:
            content = json.dumps(_plan_payload(user))
        else:
            raise LLMError("deterministic mock could not classify the prompt")
        return LLMResponse(content=content, prompt_tokens=16, completion_tokens=32)


def _coerce(payload: Payload) -> LLMResponse:
    if isinstance(payload, LLMResponse):
        return payload
    if not isinstance(payload, str):
        payload = json.dumps(payload)
    return LLMResponse(
        content=payload,
        prompt_tokens=12,
        completion_tokens=max(1, len(payload) // 8),
    )


def _last_user(messages: list[LLMMessage]) -> str:
    for message in reversed(messages):
        if message.role == "user":
            return message.content
    return "\n".join(message.content for message in messages)


def _block(text: str, start: str, end: str | None) -> str:
    begin = text.find(start)
    if begin < 0:
        return ""
    begin += len(start)
    if end is None:
        return text[begin:].strip()
    finish = text.find(end, begin)
    if finish < 0:
        return text[begin:].strip()
    return text[begin:finish].strip()


def _plan_payload(user: str) -> dict[str, Any]:
    mode = _block(user, "MODE:", "GOAL:").lower()
    goal = _block(user, "GOAL:", "FEEDBACK:")
    if mode.startswith("revise"):
        plan = Plan.model_validate(
            {
                "goal": goal,
                "rationale": "The previous step failed review. Replace it with a deterministic calculation.",
                "steps": [
                    {
                        "id": "replan_compute",
                        "name": "Compute replacement value",
                        "description": "Produce a known numeric result after a critic replan.",
                        "tool": "calculator",
                        "tool_args": {"expression": "2+2"},
                        "depends_on": [],
                        "risk": "read",
                        "requires_approval": False,
                        "acceptance_criteria": ["contains:result"],
                        "max_retries": 0,
                    }
                ],
            }
        )
        return plan.model_dump(mode="json")
    lowered = goal.lower()
    if any(token in lowered for token in ("incident", "triage", "outage")):
        plan = incident_triage_plan(goal)
    elif any(token in lowered for token in ("calculate", "compute")):
        plan = Plan.model_validate(
            {
                "goal": goal,
                "rationale": "The goal asks for a calculation and nothing else.",
                "steps": [
                    {
                        "id": "calculate",
                        "name": "Calculate",
                        "description": goal,
                        "tool": "calculator",
                        "tool_args": {"expression": "2+2"},
                        "depends_on": [],
                        "risk": "read",
                        "acceptance_criteria": ["contains:result"],
                    }
                ],
            }
        )
    elif any(token in lowered for token in ("research", "draft", "brief")):
        plan = research_and_draft_plan(goal)
    else:
        plan = generic_plan(goal)
    return plan.model_dump(mode="json")


def _critic_payload(user: str) -> dict[str, Any]:
    head, _, output = user.partition("OUTPUT_JSON:")
    required = re.findall(r"contains:([A-Za-z0-9_\-]+)", head)
    blob = output.lower()
    missing = [token for token in required if token.lower() not in blob]
    if '"force_replan"' in blob and "true" in blob:
        missing.append("force_replan")
    if output.strip() in {"", "null", "{}"}:
        missing.append("empty output")
    if missing:
        return {
            "decision": "replan",
            "score": 0.25,
            "reasons": [f"missing {token}" for token in missing],
            "feedback": "Output did not satisfy acceptance criteria: " + ", ".join(missing),
        }
    return {
        "decision": "approve",
        "score": 0.92,
        "reasons": ["acceptance criteria satisfied"],
        "feedback": "approved",
    }
