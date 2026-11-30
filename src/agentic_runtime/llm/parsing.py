"""Extract a single JSON object from a model response."""

from __future__ import annotations

import json
from typing import Any

from agentic_runtime.errors import LLMError
from agentic_runtime.llm.base import LLMMessage, LLMProvider, LLMResponse


def extract_json(text: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating Markdown fences and a short preamble."""

    raw = text.strip()
    if raw.startswith("```"):
        lines = raw.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]
        raw = "\n".join(lines).strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("response did not contain a JSON object") from None
        try:
            value = json.loads(raw[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError("response did not contain a JSON object") from exc
    if not isinstance(value, dict):
        raise ValueError("JSON response must be an object")
    return value


async def complete_json(
    llm: LLMProvider,
    messages: list[LLMMessage],
    *,
    temperature: float = 0.0,
) -> tuple[dict[str, Any], LLMResponse]:
    """Call the provider and parse JSON, retrying once when the body is not an object."""

    conversation = list(messages)
    last_error: Exception | None = None
    response: LLMResponse | None = None
    for _ in range(2):
        response = await llm.complete(conversation, temperature=temperature)
        try:
            return extract_json(response.content), response
        except ValueError as exc:
            last_error = exc
            conversation = [
                *conversation,
                LLMMessage(role="assistant", content=response.content),
                LLMMessage(
                    role="user",
                    content="Respond with a single JSON object and no markdown.",
                ),
            ]
    raise LLMError(f"model did not return JSON: {last_error}") from last_error
