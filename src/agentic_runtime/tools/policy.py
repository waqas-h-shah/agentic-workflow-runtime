"""Allowlists, risk ceilings, and per-tool rate limits."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable

from agentic_runtime.errors import PolicyDeniedError, RateLimitExceededError
from agentic_runtime.models import RiskLevel, risk_rank
from agentic_runtime.tools.base import Tool


class ToolPolicy:
    """Decide whether a registered tool may run at all.

    This is an in-process guardrail, not a virtual-machine sandbox. Pair it
    with timeouts, approval gates, and tools that refuse unsafe inputs.
    """

    def __init__(
        self,
        *,
        allowlist: set[str] | None = None,
        denylist: set[str] | None = None,
        max_risk: RiskLevel = RiskLevel.EXTERNAL,
    ):
        self.allowlist = allowlist
        self.denylist = denylist or set()
        self.max_risk = max_risk

    def authorize(self, tool: Tool) -> None:
        if tool.name in self.denylist:
            raise PolicyDeniedError(f"tool '{tool.name}' is denied by policy")
        if self.allowlist is not None and tool.name not in self.allowlist:
            raise PolicyDeniedError(f"tool '{tool.name}' is not on the allowlist")
        if risk_rank(tool.risk) > risk_rank(self.max_risk):
            raise PolicyDeniedError(
                f"tool '{tool.name}' risk {tool.risk.value} exceeds policy ceiling {self.max_risk.value}"
            )


class RateLimiter:
    """Process-local sliding window. A limit of ``N`` allows ``N`` calls per minute."""

    def __init__(self, *, clock: Callable[[], float] | None = None, window_s: float = 60.0):
        self._clock = clock or time.monotonic
        self._window_s = window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def acquire(self, tool_name: str, limit: int) -> None:
        if limit <= 0:
            raise RateLimitExceededError(tool_name, limit)
        now = self._clock()
        with self._lock:
            hits = self._hits[tool_name]
            while hits and now - hits[0] >= self._window_s:
                hits.popleft()
            if len(hits) >= limit:
                raise RateLimitExceededError(tool_name, limit)
            hits.append(now)
