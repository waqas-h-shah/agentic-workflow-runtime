"""Language-model provider contract."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class LLMMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: str
    content: str


class LLMResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMProvider(Protocol):
    """Async chat completion. Implementations must be safe to call concurrently."""

    async def complete(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.0,
    ) -> LLMResponse:
        """Return the assistant message for ``messages``."""


class PlanResult(BaseModel):
    """Planner output plus the token cost of producing it."""

    model_config = ConfigDict(extra="ignore")

    rationale: str = ""
    steps: list = Field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
