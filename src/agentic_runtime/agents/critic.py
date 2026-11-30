"""Review a step output against its acceptance criteria."""

from __future__ import annotations

import json

from pydantic import ValidationError

from agentic_runtime.errors import LLMError
from agentic_runtime.llm.base import LLMMessage, LLMProvider, LLMResponse
from agentic_runtime.llm.parsing import complete_json
from agentic_runtime.models import CriticVerdict, WorkflowStep
from agentic_runtime.serialization import to_jsonable

_SYSTEM = """You are the critic in a multi-agent workflow runtime.
Return a single JSON object with keys decision, score, reasons, and feedback.
decision is one of approve, replan, escalate.
score is a number from 0 to 1.
approve when the output satisfies the step acceptance criteria.
replan when the output is empty, off-target, or missing a required token.
escalate when the output is unsafe or a replan would not help.
Do not wrap the JSON in markdown.
"""


class Critic:
    """Score one step. The runtime decides whether a replan is still inside budget."""

    def __init__(self, llm: LLMProvider):
        self.llm = llm

    async def review(self, step: WorkflowStep, output: object) -> tuple[CriticVerdict, LLMResponse]:
        messages = [
            LLMMessage(role="system", content=_SYSTEM),
            LLMMessage(
                role="user",
                content=(
                    "TASK: critic\n"
                    f"STEP:\n{step.model_dump_json()}\n\n"
                    f"OUTPUT_JSON:\n{json.dumps(to_jsonable(output))}\n"
                ),
            ),
        ]
        try:
            payload, response = await complete_json(self.llm, messages)
            verdict = CriticVerdict.model_validate(payload)
        except (LLMError, ValidationError, ValueError) as exc:
            raise LLMError(f"critic response was invalid: {exc}") from exc
        return verdict, response
