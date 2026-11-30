"""Error types raised by the workflow runtime."""


class AgenticRuntimeError(Exception):
    """Base error for predictable runtime failures."""


class PlanValidationError(AgenticRuntimeError):
    """A planner produced a DAG that violates runtime invariants."""

    def __init__(
        self,
        message: str,
        *,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
    ):
        super().__init__(message)
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class BudgetExceededError(AgenticRuntimeError):
    """A step, token, tool-call, or replan budget was exhausted."""


class LLMError(AgenticRuntimeError):
    """The language-model provider failed."""

    def __init__(self, message: str, *, transient: bool = False, status_code: int | None = None):
        super().__init__(message)
        self.transient = transient
        self.status_code = status_code


class ToolExecutionError(AgenticRuntimeError):
    """A tool failed while handling a validated invocation."""

    def __init__(self, message: str, *, transient: bool = False):
        super().__init__(message)
        self.transient = transient


class ToolNotFoundError(AgenticRuntimeError):
    """The plan referenced a tool that is not registered."""

    def __init__(self, name: str):
        super().__init__(f"unknown tool '{name}'")
        self.name = name


class RefResolutionError(ToolExecutionError):
    """A ``$ref`` path did not resolve against the current run scope."""

    def __init__(self, path: str):
        super().__init__(f"unresolved reference '{path}'", transient=False)
        self.path = path


class PolicyDeniedError(ToolExecutionError):
    """The policy engine rejected a tool invocation before it ran."""

    def __init__(self, message: str):
        super().__init__(message, transient=False)


class RateLimitExceededError(ToolExecutionError):
    """A tool exceeded its configured sliding-window rate limit."""

    def __init__(self, tool_name: str, limit: int):
        super().__init__(
            f"rate limit exceeded for tool '{tool_name}' ({limit}/min)",
            transient=False,
        )
        self.tool_name = tool_name
        self.limit = limit


class RunNotFoundError(AgenticRuntimeError):
    """No checkpoint exists for the requested run id."""

    def __init__(self, run_id: str):
        super().__init__(f"run '{run_id}' was not found")
        self.run_id = run_id


class InvalidTransitionError(AgenticRuntimeError):
    """An approval or recovery request does not match the checkpoint state."""
