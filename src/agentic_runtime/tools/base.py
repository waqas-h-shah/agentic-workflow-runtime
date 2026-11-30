"""Typed tool definitions and the in-process registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from agentic_runtime.errors import ToolNotFoundError
from agentic_runtime.models import RiskLevel


class ToolContext(BaseModel):
    """Identity of the run and step that invoked a tool. Tools must not mutate it."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    step_id: str
    goal: str


class Tool(ABC):
    """A sandboxed capability the executor may call.

    Subclasses declare a Pydantic input model. The registry publishes that
    model's JSON Schema, and the executor validates arguments before ``execute``.
    """

    name: str
    description: str
    input_model: type[BaseModel]
    risk: RiskLevel = RiskLevel.READ
    timeout_s: float = 10.0
    rate_limit_per_minute: int = 60
    requires_approval: bool = False

    async def __call__(self, arguments: dict[str, Any], context: ToolContext) -> Any:
        parsed = self.input_model.model_validate(arguments)
        return await self.execute(parsed, context)

    @abstractmethod
    async def execute(self, arguments: BaseModel, context: ToolContext) -> Any:
        """Run the tool. Raise :class:`ToolExecutionError` on a handled failure."""

    def input_schema(self) -> dict[str, Any]:
        return self.input_model.model_json_schema()

    def descriptor(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "risk": self.risk.value,
            "timeout_s": self.timeout_s,
            "rate_limit_per_minute": self.rate_limit_per_minute,
            "requires_approval": self.requires_approval,
            "input_schema": self.input_schema(),
        }


class ToolRegistry:
    """Name-addressable collection of tools available to a runtime."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool, *, replace: bool = False) -> None:
        if tool.name in self._tools and not replace:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError as exc:
            raise ToolNotFoundError(name) from exc

    def names(self) -> list[str]:
        return sorted(self._tools)

    def descriptors(self) -> list[dict[str, Any]]:
        return [self._tools[name].descriptor() for name in self.names()]

    def catalog_for_prompt(self) -> list[dict[str, Any]]:
        catalog = []
        for name in self.names():
            tool = self._tools[name]
            catalog.append(
                {
                    "name": tool.name,
                    "description": tool.description,
                    "risk": tool.risk.value,
                    "requires_approval": tool.requires_approval,
                    "input_schema": tool.input_schema(),
                }
            )
        return catalog


class EmptyInput(BaseModel):
    """Placeholder input model for tools that take no arguments."""

    model_config = ConfigDict(extra="forbid")
    note: str = Field(default="", max_length=200)
