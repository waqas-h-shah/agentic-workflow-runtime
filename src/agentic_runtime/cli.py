"""Command-line control plane for local runs and operator actions."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from agentic_runtime.api.app import create_app
from agentic_runtime.api.schemas import build_run_response
from agentic_runtime.catalog import WORKFLOWS
from agentic_runtime.config import Settings
from agentic_runtime.errors import AgenticRuntimeError
from agentic_runtime.llm.mock import DeterministicMockLLM
from agentic_runtime.models import RunState, RunStatus
from agentic_runtime.observability.tracing import render_execution_graph
from agentic_runtime.runtime import WorkflowRuntime


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.log_level)
    try:
        if args.command == "serve":
            return _serve(args)
        return asyncio.run(_dispatch(args))
    except AgenticRuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agentic-runtime",
        description="Run multi-agent workflows with durable human approval gates.",
    )
    parser.add_argument("--log-level", default=None)
    parser.add_argument("--database", help="SQLite checkpoint path. Overrides DATABASE_PATH.")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Start the FastAPI control plane.")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)

    run = sub.add_parser("run", help="Start a workflow and print its checkpoint.")
    target = run.add_mutually_exclusive_group(required=True)
    target.add_argument("--goal")
    target.add_argument("--workflow", choices=sorted(WORKFLOWS))
    run.add_argument("--provider", choices=("auto", "mock", "openai"), default="auto")
    run.add_argument("--auto-approve", action="store_true")
    run.add_argument("--max-steps", type=int)
    run.add_argument("--json", action="store_true", dest="as_json")

    for name, help_text in (
        ("status", "Print a checkpoint."),
        ("recover", "Resume a run left in progress by a crash."),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("run_id")
        command.add_argument("--json", action="store_true", dest="as_json")

    for name, help_text in (
        ("approve", "Approve a waiting step and continue."),
        ("reject", "Reject a waiting step and continue."),
    ):
        command = sub.add_parser(name, help=help_text)
        command.add_argument("run_id")
        command.add_argument("--step")
        command.add_argument("--comment", default="")
        command.add_argument("--json", action="store_true", dest="as_json")

    sub.add_parser("tools", help="List registered tools and their JSON schemas.")
    sub.add_parser("runs", help="List recent checkpoints.")
    return parser


async def _dispatch(args: argparse.Namespace) -> int:
    settings = _settings(args)
    if args.command == "tools":
        runtime = _runtime(settings, args, auto_approve=False)
        print(json.dumps({"tools": runtime.registry.descriptors()}, indent=2))
        return 0
    if args.command == "runs":
        runtime = _runtime(settings, args, auto_approve=False)
        payload = [
            {
                "run_id": item.id,
                "goal": item.goal,
                "status": item.status.value,
                "error": item.error,
            }
            for item in runtime.list_runs()
        ]
        print(json.dumps(payload, indent=2))
        return 0
    runtime = _runtime(settings, args, auto_approve=bool(getattr(args, "auto_approve", False)))
    if args.command == "run":
        if args.max_steps is not None:
            runtime.default_budget = runtime.default_budget.model_copy(update={"max_steps": args.max_steps})
        if args.workflow:
            plan = WORKFLOWS[args.workflow]()
            state = await runtime.start_plan(plan)
        else:
            state = await runtime.start_goal(args.goal)
        return _emit(state, as_json=args.as_json)
    if args.command == "status":
        return _emit(runtime.get(args.run_id), as_json=args.as_json)
    if args.command == "recover":
        return _emit(await runtime.recover(args.run_id), as_json=args.as_json)
    if args.command in {"approve", "reject"}:
        state = await runtime.resume(
            args.run_id,
            decision=args.command if args.command == "approve" else "reject",
            step_id=args.step,
            comment=args.comment,
        )
        return _emit(state, as_json=args.as_json)
    raise AgenticRuntimeError(f"unknown command '{args.command}'")


def _serve(args: argparse.Namespace) -> int:
    import uvicorn

    settings = _settings(args)
    runtime = _runtime(settings, args, auto_approve=False)
    uvicorn.run(create_app(runtime), host=args.host, port=args.port)
    return 0


def _settings(args: argparse.Namespace) -> Settings:
    settings = Settings()
    updates: dict[str, object] = {}
    if args.database:
        updates["database_path"] = args.database
    if args.log_level:
        updates["log_level"] = args.log_level
    if updates:
        settings = settings.model_copy(update=updates)
    return settings


def _runtime(settings: Settings, args: argparse.Namespace, *, auto_approve: bool) -> WorkflowRuntime:
    provider = getattr(args, "provider", "auto")
    llm = None
    if provider == "mock":
        llm = DeterministicMockLLM()
    elif provider == "openai" and not settings.openai_api_key:
        raise AgenticRuntimeError("OPENAI_API_KEY is not set")
    return WorkflowRuntime.from_settings(settings, llm=llm, auto_approve=auto_approve)


def _emit(state: RunState, *, as_json: bool) -> int:
    if as_json:
        print(build_run_response(state).model_dump_json(indent=2))
    else:
        _print_human(state)
    if state.status == RunStatus.SUCCEEDED:
        return 0
    if state.status == RunStatus.WAITING_APPROVAL:
        return 2
    return 1


def _print_human(state: RunState) -> None:
    pending = [step.definition.id for step in state.steps.values() if step.status.value == "waiting_approval"]
    print(f"run_id: {state.id}")
    print(f"status: {state.status.value}")
    print(f"goal: {state.goal}")
    if state.error:
        print(f"error: {state.error}")
    if pending:
        print(f"pending: {', '.join(pending)}")
    print("steps:")
    for step in state.steps.values():
        print(f"  {step.definition.id:<20} {step.status.value}")
    print("execution graph:")
    print("```mermaid")
    print(render_execution_graph(state))
    print("```")


def _configure_logging(level: str | None) -> None:
    if level is None:
        return
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


if __name__ == "__main__":
    raise SystemExit(main())
