"""Thread-safe reservation of step, token, and tool-call budgets."""

from __future__ import annotations

import threading

from agentic_runtime.errors import BudgetExceededError
from agentic_runtime.models import Budget, Usage


class UsageMeter:
    """Mutates a run's :class:`Usage` while enforcing its :class:`Budget`.

    Reservations happen synchronously before a step or tool call starts so
    parallel branches cannot both slip past the same limit.
    """

    def __init__(self, budget: Budget, usage: Usage):
        self.budget = budget
        self.usage = usage
        self._lock = threading.Lock()

    def reserve_step(self) -> None:
        with self._lock:
            if self.usage.steps_executed >= self.budget.max_steps:
                raise BudgetExceededError(
                    f"step budget exhausted ({self.usage.steps_executed}/{self.budget.max_steps})"
                )
            self.usage.steps_executed += 1

    def reserve_tool_call(self) -> None:
        with self._lock:
            if self.usage.tool_calls >= self.budget.max_tool_calls:
                raise BudgetExceededError(
                    f"tool-call budget exhausted ({self.usage.tool_calls}/{self.budget.max_tool_calls})"
                )
            self.usage.tool_calls += 1

    def add_tokens(self, prompt_tokens: int, completion_tokens: int) -> None:
        with self._lock:
            self.usage.prompt_tokens += max(0, prompt_tokens)
            self.usage.completion_tokens += max(0, completion_tokens)
            total = self.usage.total_tokens
            if total > self.budget.max_tokens:
                raise BudgetExceededError(f"token budget exhausted ({total}/{self.budget.max_tokens})")
