"""Turn a goal into a typed workflow DAG.

The planner asks the configured LLM for JSON, validates the DAG, and raises the
risk of any step that understates the risk of its tool. A model cannot label
``http_fetch`` as ``read`` and skip the approval gate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

from pydantic import ValidationError

from agentic_runtime.dag import validate_dag
from agentic_runtime.errors import PlanValidationError, ToolNotFoundError
from agentic_runtime.llm.base import LLMMessage, LLMProvider
from agentic_runtime.llm.parsing import complete_json
from agentic_runtime.models import Plan, RiskLevel, RunState, WorkflowStep, risk_rank
from agentic_runtime.serialization import to_jsonable
from agentic_runtime.tools.base import ToolRegistry

_SYSTEM = """You are the planner in a multi-agent workflow runtime.
Return a single JSON object with keys "rationale" and "steps".
Each step has id, name, description, tool, tool_args, depends_on, risk,
requires_approval, acceptance_criteria, and max_retries.
Rules:
- ids match [A-Za-z][A-Za-z0-9_]* and are unique
- depends_on lists step ids, and the graph is acyclic
- tool is one of the provided tools
- risk is read, write, or external and is at least the tool's risk
- write and external steps set requires_approval to true
- tool_args match the tool input schema
- to pass an upstream output, use an object {"$ref": "steps.<id>.output.<field>"} as the argument value
- acceptance_criteria is a list of short checks; prefix a token with "contains:" when the output JSON must include it
- in revise mode, return only new steps, never repeat a succeeded step, and depend only on succeeded ids or new ids
Do not wrap the JSON in markdown.
"""


@dataclass
class PlanResult:
    rationale: str
    steps: list[WorkflowStep]
    prompt_tokens: int
    completion_tokens: int


class Planner:
    """Decompose a goal, or revise the unfinished tail after critic feedback."""

    def __init__(self, llm: LLMProvider, registry: ToolRegistry):
        self.llm = llm
        self.registry = registry

    async def create_plan(self, goal: str) -> PlanResult:
        return await self._complete(goal, mode="create", feedback="", succeeded=[])

    async def revise_plan(self, state: RunState, feedback: str) -> PlanResult:
        succeeded = [
            {
                "id": step_id,
                "tool": step.definition.tool,
                "output": to_jsonable(step.output),
            }
            for step_id, step in state.steps.items()
            if step.status.value == "succeeded"
        ]
        return await self._complete(
            state.goal,
            mode="revise",
            feedback=feedback,
            succeeded=succeeded,
        )

    async def _complete(
        self,
        goal: str,
        *,
        mode: str,
        feedback: str,
        succeeded: list[dict],
    ) -> PlanResult:
        messages = [
            LLMMessage(role="system", content=_SYSTEM),
            LLMMessage(
                role="user",
                content=(
                    f"TASK: plan\nMODE: {mode}\nGOAL:\n{goal}\n\n"
                    f"FEEDBACK:\n{feedback or '(none)'}\n\n"
                    f"SUCCEEDED_STEPS:\n{json.dumps(succeeded)}\n\n"
                    f"TOOLS:\n{json.dumps(self.registry.catalog_for_prompt())}\n"
                ),
            ),
        ]
        payload, response = await complete_json(self.llm, messages)
        tokens = (response.prompt_tokens, response.completion_tokens)
        try:
            plan = Plan.model_validate(payload)
        except ValidationError as exc:
            raise PlanValidationError(
                f"plan did not match the schema: {exc}",
                prompt_tokens=tokens[0],
                completion_tokens=tokens[1],
            ) from exc
        external_ok = {item["id"] for item in succeeded}
        try:
            steps = [normalize_step(step, self.registry) for step in plan.steps]
            validate_dag(steps, external_ok=external_ok)
        except (PlanValidationError, ToolNotFoundError) as exc:
            raise PlanValidationError(
                str(exc),
                prompt_tokens=tokens[0],
                completion_tokens=tokens[1],
            ) from exc
        if mode == "revise" and not steps:
            raise PlanValidationError(
                "replan did not contain any steps",
                prompt_tokens=tokens[0],
                completion_tokens=tokens[1],
            )
        return PlanResult(
            rationale=plan.rationale,
            steps=steps,
            prompt_tokens=tokens[0],
            completion_tokens=tokens[1],
        )


def normalize_step(step: WorkflowStep, registry: ToolRegistry) -> WorkflowStep:
    try:
        tool = registry.get(step.tool)
    except ToolNotFoundError as exc:
        raise PlanValidationError(str(exc)) from exc
    risk = step.risk
    if risk_rank(risk) < risk_rank(tool.risk):
        risk = tool.risk
    requires_approval = (
        step.requires_approval
        or tool.requires_approval
        or risk
        in {
            RiskLevel.WRITE,
            RiskLevel.EXTERNAL,
        }
    )
    return step.model_copy(
        update={
            "risk": risk,
            "requires_approval": requires_approval,
            "max_retries": min(step.max_retries, 8),
        }
    )
