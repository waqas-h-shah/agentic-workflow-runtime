"""Resolve ``{"$ref": "steps.<id>.output..."}`` arguments against a run scope."""

from __future__ import annotations

from typing import Any

from agentic_runtime.errors import RefResolutionError


def build_scope(goal: str, outputs: dict[str, Any]) -> dict[str, Any]:
    return {"goal": goal, "steps": outputs}


def resolve_refs(value: Any, scope: dict[str, Any]) -> Any:
    """Substitute reference objects. A reference is a dict whose only key is ``$ref``."""

    if isinstance(value, dict):
        if list(value.keys()) == ["$ref"] and isinstance(value["$ref"], str):
            return _lookup(scope, value["$ref"])
        return {key: resolve_refs(item, scope) for key, item in value.items()}
    if isinstance(value, list):
        return [resolve_refs(item, scope) for item in value]
    return value


def _lookup(scope: dict[str, Any], path: str) -> Any:
    current: Any = scope
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
            continue
        raise RefResolutionError(path)
    return current
