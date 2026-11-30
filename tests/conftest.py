"""Shared fixtures for offline runtime tests."""

from __future__ import annotations

import pytest

from agentic_runtime.llm.mock import DeterministicMockLLM
from agentic_runtime.runtime import WorkflowRuntime
from agentic_runtime.state.store import SQLiteCheckpointStore
from agentic_runtime.tools.builtin import build_default_registry


@pytest.fixture
def store(tmp_path):
    checkpoint = SQLiteCheckpointStore(tmp_path / "runtime.db")
    yield checkpoint
    checkpoint.close()


@pytest.fixture
def runtime(store) -> WorkflowRuntime:
    return WorkflowRuntime(
        store=store,
        registry=build_default_registry(),
        llm=DeterministicMockLLM(),
    )
