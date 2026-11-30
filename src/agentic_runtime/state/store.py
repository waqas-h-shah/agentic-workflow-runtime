"""Checkpoint stores.

``CheckpointStore`` is the durability boundary. ``SQLiteCheckpointStore`` is the
production implementation: one connection, a writer lock, and a transaction per
save so a crash cannot leave a run half-updated. ``InMemoryCheckpointStore``
keeps the same contract for tests that do not need restart behavior.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from agentic_runtime.errors import RunNotFoundError
from agentic_runtime.models import (
    ApprovalRecord,
    RunState,
    RunSummary,
    Span,
    StepState,
    ToolCallRecord,
    Trace,
    utcnow,
)
from agentic_runtime.serialization import to_jsonable

_SCHEMA = """
CREATE TABLE IF NOT EXISTS schema_meta (
    version INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    goal TEXT NOT NULL,
    status TEXT NOT NULL,
    rationale TEXT NOT NULL DEFAULT '',
    budget_json TEXT NOT NULL,
    usage_json TEXT NOT NULL,
    error TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    trace_next_id INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS steps (
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    step_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    status TEXT NOT NULL,
    definition_json TEXT NOT NULL,
    output_json TEXT,
    error TEXT,
    attempts INTEGER NOT NULL DEFAULT 0,
    critic_json TEXT,
    started_at TEXT,
    finished_at TEXT,
    PRIMARY KEY (run_id, step_id)
);

CREATE TABLE IF NOT EXISTS tool_calls (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    step_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    args_json TEXT NOT NULL,
    output_json TEXT,
    error TEXT,
    latency_ms REAL NOT NULL DEFAULT 0,
    attempt INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS approvals (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    step_id TEXT NOT NULL,
    status TEXT NOT NULL,
    comment TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    resolved_at TEXT
);

CREATE TABLE IF NOT EXISTS spans (
    id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,
    parent_id TEXT,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT,
    latency_ms REAL,
    attributes_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_steps_run ON steps(run_id, position);
CREATE INDEX IF NOT EXISTS idx_tool_calls_run ON tool_calls(run_id, position);
CREATE INDEX IF NOT EXISTS idx_approvals_run ON approvals(run_id, position);
CREATE INDEX IF NOT EXISTS idx_spans_run ON spans(run_id, position);
"""

SCHEMA_VERSION = 1


class CheckpointStore(Protocol):
    """Persistence contract used by the runtime. Implementations must be crash-safe."""

    def save(self, state: RunState) -> None:
        """Upsert the full checkpoint."""

    def load(self, run_id: str) -> RunState:
        """Load a checkpoint or raise :class:`RunNotFoundError`."""

    def list_runs(self, limit: int = 50) -> list[RunSummary]:
        """Return recent runs, newest first."""


class InMemoryCheckpointStore:
    """Deep-copy store for tests. Each ``load`` returns an isolated snapshot."""

    def __init__(self) -> None:
        self._runs: dict[str, RunState] = {}

    def save(self, state: RunState) -> None:
        state.updated_at = utcnow()
        self._runs[state.id] = state.model_copy(deep=True)

    def load(self, run_id: str) -> RunState:
        try:
            return self._runs[run_id].model_copy(deep=True)
        except KeyError as exc:
            raise RunNotFoundError(run_id) from exc

    def list_runs(self, limit: int = 50) -> list[RunSummary]:
        summaries = [
            RunSummary(
                id=state.id,
                goal=state.goal,
                status=state.status,
                error=state.error,
                created_at=state.created_at,
                updated_at=state.updated_at,
            )
            for state in self._runs.values()
        ]
        summaries.sort(key=lambda item: item.created_at, reverse=True)
        return summaries[:limit]

    def close(self) -> None:
        return None


class SQLiteCheckpointStore:
    """SQLite checkpoint store.

    The connection uses ``check_same_thread=False`` and a re-entrant lock.
    ``save`` rewrites the child rows of one run inside a single transaction.
    """

    def __init__(self, path: str | Path):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._lock:
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(_SCHEMA)
            row = self._conn.execute("SELECT version FROM schema_meta LIMIT 1").fetchone()
            if row is None:
                self._conn.execute("INSERT INTO schema_meta (version) VALUES (?)", (SCHEMA_VERSION,))
            elif int(row["version"]) != SCHEMA_VERSION:
                raise RuntimeError(f"unsupported checkpoint schema version {row['version']}; expected {SCHEMA_VERSION}")

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> SQLiteCheckpointStore:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def save(self, state: RunState) -> None:
        state.updated_at = utcnow()
        with self._lock, self._transaction():
            self._upsert_run(state)
            self._conn.execute("DELETE FROM steps WHERE run_id = ?", (state.id,))
            self._conn.execute("DELETE FROM tool_calls WHERE run_id = ?", (state.id,))
            self._conn.execute("DELETE FROM approvals WHERE run_id = ?", (state.id,))
            self._conn.execute("DELETE FROM spans WHERE run_id = ?", (state.id,))
            for position, (step_id, step) in enumerate(state.steps.items()):
                self._insert_step(state.id, position, step_id, step)
            for position, call in enumerate(state.tool_calls):
                self._insert_tool_call(state.id, position, call)
            for position, approval in enumerate(state.approvals):
                self._insert_approval(state.id, position, approval)
            for position, span in enumerate(state.trace.spans):
                self._insert_span(state.id, position, span)

    def load(self, run_id: str) -> RunState:
        with self._lock:
            row = self._conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                raise RunNotFoundError(run_id)
            steps = {
                item["step_id"]: _step_from_row(item)
                for item in self._conn.execute(
                    "SELECT * FROM steps WHERE run_id = ? ORDER BY position",
                    (run_id,),
                )
            }
            tool_calls = [
                ToolCallRecord.model_validate(
                    {
                        "id": item["id"],
                        "step_id": item["step_id"],
                        "tool_name": item["tool_name"],
                        "arguments": json.loads(item["args_json"]),
                        "output": _loads_optional(item["output_json"]),
                        "error": item["error"],
                        "latency_ms": item["latency_ms"],
                        "attempt": item["attempt"],
                        "created_at": item["created_at"],
                    }
                )
                for item in self._conn.execute(
                    "SELECT * FROM tool_calls WHERE run_id = ? ORDER BY position",
                    (run_id,),
                )
            ]
            approvals = [
                ApprovalRecord.model_validate(
                    {
                        "id": item["id"],
                        "step_id": item["step_id"],
                        "status": item["status"],
                        "comment": item["comment"],
                        "created_at": item["created_at"],
                        "resolved_at": item["resolved_at"],
                    }
                )
                for item in self._conn.execute(
                    "SELECT * FROM approvals WHERE run_id = ? ORDER BY position",
                    (run_id,),
                )
            ]
            spans = [
                Span.model_validate(
                    {
                        "id": item["id"],
                        "parent_id": item["parent_id"],
                        "name": item["name"],
                        "kind": item["kind"],
                        "status": item["status"],
                        "start_time": item["start_time"],
                        "end_time": item["end_time"],
                        "latency_ms": item["latency_ms"],
                        "attributes": json.loads(item["attributes_json"]),
                    }
                )
                for item in self._conn.execute(
                    "SELECT * FROM spans WHERE run_id = ? ORDER BY position",
                    (run_id,),
                )
            ]
        return RunState.model_validate(
            {
                "id": row["id"],
                "goal": row["goal"],
                "status": row["status"],
                "rationale": row["rationale"],
                "steps": steps,
                "budget": json.loads(row["budget_json"]),
                "usage": json.loads(row["usage_json"]),
                "approvals": approvals,
                "tool_calls": tool_calls,
                "trace": Trace(run_id=row["id"], spans=spans, next_id=row["trace_next_id"]),
                "error": row["error"],
                "metadata": json.loads(row["metadata_json"]),
                "created_at": row["created_at"],
                "updated_at": row["updated_at"],
            }
        )

    def list_runs(self, limit: int = 50) -> list[RunSummary]:
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT id, goal, status, error, created_at, updated_at
                FROM runs
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            RunSummary(
                id=row["id"],
                goal=row["goal"],
                status=row["status"],
                error=row["error"],
                created_at=_parse_dt(row["created_at"]),
                updated_at=_parse_dt(row["updated_at"]),
            )
            for row in rows
        ]

    @contextmanager
    def _transaction(self) -> Iterator[None]:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        else:
            self._conn.execute("COMMIT")

    def _upsert_run(self, state: RunState) -> None:
        self._conn.execute(
            """
            INSERT INTO runs (
                id, goal, status, rationale, budget_json, usage_json, error,
                metadata_json, trace_next_id, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                goal = excluded.goal,
                status = excluded.status,
                rationale = excluded.rationale,
                budget_json = excluded.budget_json,
                usage_json = excluded.usage_json,
                error = excluded.error,
                metadata_json = excluded.metadata_json,
                trace_next_id = excluded.trace_next_id,
                updated_at = excluded.updated_at
            """,
            (
                state.id,
                state.goal,
                state.status.value,
                state.rationale,
                _dump(state.budget),
                _dump(state.usage),
                state.error,
                json.dumps(to_jsonable(state.metadata)),
                state.trace.next_id,
                state.created_at.isoformat(),
                state.updated_at.isoformat(),
            ),
        )

    def _insert_step(self, run_id: str, position: int, step_id: str, step: StepState) -> None:
        self._conn.execute(
            """
            INSERT INTO steps (
                run_id, step_id, position, status, definition_json, output_json,
                error, attempts, critic_json, started_at, finished_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                step_id,
                position,
                step.status.value,
                _dump(step.definition),
                json.dumps(to_jsonable(step.output)),
                step.error,
                step.attempts,
                _dump(step.critic) if step.critic is not None else None,
                _iso(step.started_at),
                _iso(step.finished_at),
            ),
        )

    def _insert_tool_call(self, run_id: str, position: int, call: ToolCallRecord) -> None:
        self._conn.execute(
            """
            INSERT INTO tool_calls (
                id, run_id, position, step_id, tool_name, args_json, output_json,
                error, latency_ms, attempt, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                call.id,
                run_id,
                position,
                call.step_id,
                call.tool_name,
                json.dumps(to_jsonable(call.arguments)),
                json.dumps(to_jsonable(call.output)),
                call.error,
                call.latency_ms,
                call.attempt,
                call.created_at.isoformat(),
            ),
        )

    def _insert_approval(self, run_id: str, position: int, approval: ApprovalRecord) -> None:
        self._conn.execute(
            """
            INSERT INTO approvals (
                id, run_id, position, step_id, status, comment, created_at, resolved_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                approval.id,
                run_id,
                position,
                approval.step_id,
                approval.status.value,
                approval.comment,
                approval.created_at.isoformat(),
                _iso(approval.resolved_at),
            ),
        )

    def _insert_span(self, run_id: str, position: int, span: Span) -> None:
        self._conn.execute(
            """
            INSERT INTO spans (
                id, run_id, position, parent_id, name, kind, status, start_time,
                end_time, latency_ms, attributes_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                span.id,
                run_id,
                position,
                span.parent_id,
                span.name,
                span.kind,
                span.status,
                span.start_time.isoformat(),
                _iso(span.end_time),
                span.latency_ms,
                json.dumps(to_jsonable(span.attributes)),
            ),
        )


def _dump(model: Any) -> str:
    return json.dumps(model.model_dump(mode="json"))


def _iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    return value.isoformat()


def _loads_optional(raw: str | None) -> Any:
    if raw is None:
        return None
    return json.loads(raw)


def _parse_dt(value: str) -> datetime:
    return datetime.fromisoformat(value)


def _step_from_row(item: sqlite3.Row) -> StepState:
    return StepState.model_validate(
        {
            "definition": json.loads(item["definition_json"]),
            "status": item["status"],
            "output": json.loads(item["output_json"]) if item["output_json"] is not None else None,
            "error": item["error"],
            "attempts": item["attempts"],
            "critic": json.loads(item["critic_json"]) if item["critic_json"] else None,
            "started_at": item["started_at"],
            "finished_at": item["finished_at"],
        }
    )
